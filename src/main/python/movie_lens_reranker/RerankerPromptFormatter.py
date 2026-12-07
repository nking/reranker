import hashlib
import re
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, Union, cast
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from accelerate import PartialState
from datasets import (
    Dataset,
    DatasetDict,
    IterableDataset,
    IterableDatasetDict,
    load_dataset,
)
from jinja2 import Template

from movie_lens_reranker.Movies import Movies
from movie_lens_reranker.UserHistory import UserHistory
from movie_lens_reranker.reranker_metrics import lookup_movie_tiers
from movie_lens_reranker.util import read_movie_tiers

#this is the py03 wheel in ./wheels/
import reranker_prompt

class RerankerPromptFormatter:
    """
    Applies the Jinja2 YAML prompt templates identically to:
      1. Parquet-backed training/evaluation datasets (with DDP cache synchronization)
      2. Inline in-memory inference batches
    """
    
    def __init__(
            self,
            user_history: UserHistory,
            movies_path : str,
            movie_tiers_path : str,
            query_yaml_path : str,
            passages_yaml_path : str,
            emb_placeholder_token: str,
            max_history: int = 10,
            num_candidates: int = 20,
    ):
        """

        :param user_history: this is all of the users history, not just the positive
        :param movies_path:
        :param movie_tiers_path:
        :param query_yaml_path:
        :param passages_yaml_path:
        :param emb_placeholder_token:
        :param max_history:
        :param num_candidates:  this is equal to the ranker_top_k
        :param movie_offset:
        """
        self.user_history = user_history
        self.movies = Movies(movies_uri=movies_path)
        
        self.num_candidates = num_candidates
        self.max_history = max_history
        self.emb_placeholder_token = emb_placeholder_token
        
        movie_tiers, movie_offset, self.num_catalog_movies = read_movie_tiers(movie_tiers_path)

        self.movie_tiers = np.asarray(movie_tiers, dtype=np.int32)
        
        self.movie_offset = int(movie_offset)
        
        self.pad_value = user_history.pad_value
        self.ts_pad_value = user_history.ts_pad_value
        
        self._TITLE_PATTERN = re.compile(r"^(.*),\s*(The|A|An)\s*(\(\d{4}\))$")
        
        # Hash YAML template contents so changing prompt templates (e.g. v2.0.0 -> v2.1.0)
        # automatically invalidates HuggingFace Arrow map caches.
        yaml_hasher = hashlib.md5()
        for yp in (query_yaml_path, passages_yaml_path):
            with open(yp, "rb") as yf:
                yaml_hasher.update(yf.read())
        self._yaml_sig = yaml_hasher.hexdigest()[:10]

        self.pyo3prompt_formatter = reranker_prompt.RerankerPromptFormatter(
            movies_path=movies_path,
            movie_tiers_path=movie_tiers_path,
            query_yaml_path=query_yaml_path,
            passages_yaml_path=passages_yaml_path,
            emb_placeholder_token=emb_placeholder_token,
            max_history=max_history,
            top_k=num_candidates,
        )
    
    @staticmethod
    def candidate_labels(num_candidates: int) -> List[str]:
        """Returns ['A',..'Z' for idx < 26, and 'C26', 'C27'], ... for larger pools before num_candidates subsampling."""
        return [chr(ord("A") + idx) if idx < 26 else f"C{idx}" for idx in
            range(num_candidates)]

    @staticmethod
    def _compute_natural_hit_mask(
            movie_ids: np.ndarray,
            candidate_ids: np.ndarray,
            candidate_scores: np.ndarray,
    ) -> np.ndarray:
        """
        Identifies natural Stage-2 top-M hits (`s2_rank <= M - 1`, e.g., `s2_rank <= 19` for M=20).
        Excludes rows where the upstream Parquet builder forcibly injected a Stage-2 top-20 miss
        into column 0 with a score strictly below all 19 hard negatives (`s2_rank == M`), preventing
        the reranker from learning an out-of-manifold outlier shortcut during training.
        """
        mids = np.asarray(movie_ids, dtype=np.int32)
        cids = np.asarray(candidate_ids, dtype=np.int32)
        cscores = np.asarray(candidate_scores, dtype=np.float32)
        if cids.ndim != 2 or cids.shape[0] == 0 or cids.shape[1] <= 1:
            return np.ones(len(mids), dtype=bool)

        n_cands = cids.shape[1]
        matches = cids == mids[:, None]
        in_pool = matches.any(axis=1)
        pos_col = np.where(in_pool, matches.argmax(axis=1), 0)
        pos_scores = cscores[np.arange(len(mids)), pos_col]
        s2_rank = (cscores > pos_scores[:, None]).sum(axis=1) + 1
        return in_pool & (s2_rank <= (n_cands - 1))
    
    def _select_stratified_indices(
            self,
            total_rows: int,
            max_samples: int,
            movie_ids: Optional[np.ndarray] = None,
            seed: int = 42,
    ) -> np.ndarray:
        """Selects sorted global row indices stratified by `pos_tier` when `movie_ids` are provided."""
        if max_samples <= 0 or total_rows <= max_samples:
            return np.arange(total_rows, dtype=np.int64)
        
        rng = np.random.default_rng(seed)
        if movie_ids is None:
            return np.sort(
                rng.choice(total_rows, size=max_samples, replace=False))
        
        if self.movie_tiers is not None:
            tiers = lookup_movie_tiers(movie_ids, self.movie_tiers, self.movie_offset)
        else:
            tiers = np.mod(movie_ids, 3).astype(np.int64)
        
        chosen_parts: List[np.ndarray] = []
        for tier_id in (0, 1, 2):
            tier_indices = np.where(tiers == tier_id)[0]
            if len(tier_indices) == 0:
                continue
            n_take = max(1,
                int(round(max_samples * (len(tier_indices) / total_rows))))
            n_take = min(n_take, len(tier_indices))
            chosen_parts.append(
                rng.choice(tier_indices, size=n_take, replace=False))
        
        if not chosen_parts:
            return np.sort(
                rng.choice(total_rows, size=max_samples, replace=False))
        
        chosen_indices = np.sort(np.concatenate(chosen_parts))
        if len(chosen_indices) > max_samples:
            chosen_indices = np.sort(
                rng.choice(chosen_indices, size=max_samples, replace=False)
            )
        return chosen_indices.astype(np.int64)
    
    def _read_parquet_subset_as_dataset(
            self,
            files: List[str],
            max_samples: Optional[int],
            seed: int = 42,
            filter_natural_hits: bool = False,
    ) -> Tuple[Dataset, str]:
        """
        Reads lightweight metadata columns first (`movie_id`, plus `candidate_ids`/`candidate_scores`
        when `filter_natural_hits=True`) to compute stratified sample indices, then reads only the
        touched Parquet row groups before materializing a Dataset.
        """
        pq_files = [pq.ParquetFile(f) for f in files]
        row_group_spans: List[Tuple[int, int, int, int]] = []
        total_rows = 0
        for file_idx, pf in enumerate(pq_files):
            meta = pf.metadata
            for rg_idx in range(meta.num_row_groups):
                rg_rows = meta.row_group(rg_idx).num_rows
                row_group_spans.append(
                    (total_rows, total_rows + rg_rows, file_idx, rg_idx)
                )
                total_rows += rg_rows

        if not filter_natural_hits and (max_samples is None or max_samples <= 0 or total_rows <= max_samples):
            ds_full = load_dataset("parquet", data_files=files, split="train")
            assert isinstance(ds_full, Dataset)
            return ds_full, "all_nat0"

        movie_id_chunks: List[np.ndarray] = []
        natural_chunks: List[np.ndarray] = []
        cols_to_read = (
            ["movie_id", "candidate_ids", "candidate_scores"]
            if filter_natural_hits
            else ["movie_id"]
        )
        for pf in pq_files:
            tbl = pf.read(columns=cols_to_read)
            mids = tbl.column("movie_id").to_numpy().astype(np.int32, copy=False)
            movie_id_chunks.append(mids)
            if filter_natural_hits:
                cids = np.asarray(tbl.column("candidate_ids").to_pylist(), dtype=np.int32)
                cscores = np.asarray(tbl.column("candidate_scores").to_pylist(), dtype=np.float32)
                natural_chunks.append(
                    self._compute_natural_hit_mask(mids, cids, cscores)
                )

        all_movie_ids = (
            np.concatenate(movie_id_chunks)
            if movie_id_chunks
            else np.empty(0, dtype=np.int32)
        )

        if filter_natural_hits and natural_chunks:
            natural_mask = np.concatenate(natural_chunks)
            eligible_indices = np.where(natural_mask)[0].astype(np.int64)
            if len(eligible_indices) == 0:
                eligible_indices = np.arange(total_rows, dtype=np.int64)
            else:
                kept_pct = 100.0 * len(eligible_indices) / max(1, total_rows)
                print(
                    f"[RerankerPromptFormatter] Natural top-(M-1) hit filter kept "
                    f"{len(eligible_indices):,}/{total_rows:,} rows ({kept_pct:.1f}%)",
                    flush=True,
                )
        else:
            eligible_indices = np.arange(total_rows, dtype=np.int64)

        if max_samples is not None and max_samples > 0 and len(eligible_indices) > max_samples:
            eligible_movie_ids = (
                all_movie_ids[eligible_indices]
                if len(all_movie_ids) == total_rows
                else None
            )
            local_chosen = self._select_stratified_indices(
                total_rows=len(eligible_indices),
                max_samples=max_samples,
                movie_ids=eligible_movie_ids,
                seed=seed,
            )
            chosen_indices = eligible_indices[local_chosen]
        else:
            chosen_indices = eligible_indices

        # Map global chosen row indices -> (file_idx, rg_idx) -> local row offsets
        rg_starts = np.asarray([s[0] for s in row_group_spans], dtype=np.int64)
        span_positions = np.searchsorted(rg_starts, chosen_indices, side="right") - 1

        grouped_offsets: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for global_idx, span_pos in zip(
            chosen_indices.tolist(), span_positions.tolist()
        ):
            start_row, _, file_idx, rg_idx = row_group_spans[span_pos]
            grouped_offsets[(file_idx, rg_idx)].append(global_idx - start_row)

        sub_tables: List[pa.Table] = []
        for (file_idx, rg_idx), local_offsets in sorted(grouped_offsets.items()):
            rg_table = pq_files[file_idx].read_row_group(rg_idx)
            sub_tables.append(
                rg_table.take(pa.array(local_offsets, type=pa.int64()))
            )

        combined_table = pa.concat_tables(sub_tables)
        files_sig = hashlib.md5("|".join(files).encode("utf-8")).hexdigest()[:12]
        subset_tag = (
            f"pqsub_{files_sig}_n{len(chosen_indices)}_s{seed}_nat{int(filter_natural_hits)}"
        )
        return Dataset(combined_table), subset_tag
    
    def load_and_format_parquet_dataset_subset(
            self,
            parquet_files: str | List[str],
            max_samples: Optional[int] = None,
            seed: int = 42,
            training: bool = True,
            filter_natural_hits: bool = False,
    ) -> Tuple[Dataset, Dict[str, Dict[str, int]], int]:
        """
        Loads Parquet files, reading only touched Parquet row groups when `max_samples` or
        `filter_natural_hits` is set, so heavy embedding columns and prompt rendering are
        processed only for the kept subset.
        """
        files = [parquet_files] if isinstance(parquet_files, str) else list(parquet_files)
        state = PartialState()

        with state.main_process_first():
            if (max_samples is not None and max_samples > 0) or filter_natural_hits:
                ds, subset_tag = self._read_parquet_subset_as_dataset(
                    files=files,
                    max_samples=max_samples,
                    seed=seed,
                    filter_natural_hits=filter_natural_hits,
                )
            else:
                loaded: DatasetDict | Dataset | IterableDatasetDict | IterableDataset = (
                    load_dataset("parquet", data_files=files, split=None)
                )
                ds = loaded["train"] if isinstance(loaded, DatasetDict) else loaded
                assert isinstance(ds, Dataset), f"Expected Dataset, got {type(ds)}"
                subset_tag = "all_nat0"
            # columns: ['user_id', 'movie_id', 'rating', 'timestamp', 'candidate_ids', 'candidate_scores', 'user_embedding', 'candidate_embeddings']
            arrow_schema = ds.data.schema
            num_candidates: int = arrow_schema.field(
                "candidate_ids").type.list_size

            cand_emb_type = arrow_schema.field("candidate_embeddings").type
            if isinstance(cand_emb_type.value_type, pa.FixedSizeListType):
                ranker_out_features: int = cand_emb_type.value_type.list_size
            else:
                ranker_out_features = cand_emb_type.list_size // num_candidates

            return self.load_and_format_dataset(
                dataset=ds,
                ranker_out_features=ranker_out_features,
                num_candidates=num_candidates,
                seed=seed,
                training=training,
                extra_fp_tag=subset_tag,
                filter_natural_hits=False,  # Already applied in _read_parquet_subset_as_dataset
                preserve_positive=not filter_natural_hits,
            )

    def load_and_format_parquet_dataset(
            self,
            parquet_files: str | List[str],
            seed: int = 42,
            training: bool = True,
            filter_natural_hits: bool = False,
    ) -> Tuple[Dataset, Dict[str, Dict[str, int]], int]:
        """
        Loads preprocessed training/eval Parquet files, optionally filters to natural Stage-2 hits,
        renders `"prompt"` and `"completion"`, and builds `qrels_dict`.
        """
        return self.load_and_format_parquet_dataset_subset(
            parquet_files=parquet_files,
            max_samples=None,
            seed=seed,
            training=training,
            filter_natural_hits=filter_natural_hits,
        )

    def load_and_format_dataset(
            self,
            dataset: Dataset,
            ranker_out_features: int,
            num_candidates: int,
            seed: int = 42,
            training: bool = True,
            extra_fp_tag: str = "",
            filter_natural_hits: bool = False,
            preserve_positive: bool = True,
    ) -> Tuple[Dataset, Dict[str, Dict[str, int]], int]:
        expected_columns = [
            "user_id",
            "movie_id",
            "rating",
            "timestamp",
            "candidate_ids",
            "candidate_scores",
            "user_embedding",
            "candidate_embeddings",
        ]
        ds_col_names = set(dataset.column_names)
        for col in expected_columns:
            if col not in ds_col_names:
                raise ValueError(f"dataset must have column '{col}'")
        
        if filter_natural_hits and len(dataset) > 0:
            nat_mask = self._compute_natural_hit_mask(
                np.asarray(dataset["movie_id"], dtype=np.int32),
                np.asarray(dataset["candidate_ids"], dtype=np.int32),
                np.asarray(dataset["candidate_scores"], dtype=np.float32),
            )
            kept_idx = np.where(nat_mask)[0].tolist()
            if kept_idx:
                dataset = dataset.select(kept_idx)

        batch_size = min(256, max(1, len(dataset)))
        cand_labels = RerankerPromptFormatter.candidate_labels(self.num_candidates)
        
        def _format_batch(
                batch: Dict[str, List[Any]], indices: List[int]
        ) -> Dict[str, List[Any]]:
            user_ids = batch["user_id"]
            movie_ids = batch["movie_id"]
            ratings = batch["rating"]
            timestamps = batch["timestamp"]
            candidate_ids_batch = batch["candidate_ids"] #shape (batch_size, ranker_top_k)
            candidate_scores_batch = batch["candidate_scores"]
            user_embeddings_batch = batch["user_embedding"]
            candidate_embeddings_batch = batch["candidate_embeddings"]
            
            _user_ids = np.ascontiguousarray(user_ids, dtype=np.int32)
            _movie_ids = np.ascontiguousarray(movie_ids, dtype=np.int32)
            _timestamps = np.ascontiguousarray(timestamps, dtype=np.int64)

            # 2D C-contiguous arrays for Rust PyO3 (titles/genres are looked up natively in Rust)
            history_items: Dict[str, np.ndarray] = self._get_user_history(
                _user_ids, _timestamps
            )
            row_indices = [int(i) for i in indices]

            out_dict = self.pyo3prompt_formatter.format_batch(
                _user_ids,
                _movie_ids,
                _timestamps,
                np.ascontiguousarray(history_items["movie_id"], dtype=np.int32),
                np.ascontiguousarray(history_items["rating"], dtype=np.float32),
                np.ascontiguousarray(history_items["timestamp"], dtype=np.int64),
                int(self.user_history.pad_value),
                np.ascontiguousarray(candidate_ids_batch, dtype=np.int32),
                np.ascontiguousarray(candidate_scores_batch, dtype=np.float32),
                np.ascontiguousarray(user_embeddings_batch, dtype=np.float32),
                np.ascontiguousarray(candidate_embeddings_batch, dtype=np.float32),
                row_indices,
                int(seed),
                bool(training),
                bool(preserve_positive),
            )
                
            """
              "prompt" : shape (kept_len * some number of characters < MAX_SEQ_TOKEN_LENGTH) not padded
              "completion" : shape (kept_len * num_candidates * characters in the completions)
              "labels_list" : shape (kept_len * num_candidates * characters in the labels)
              "ranker_embs" : shape (kept_len * num_candidates * ranker_emb_len)
              "candidate_scores" : shape (kept_len * num_candidates)
              "movie_id" :  shape (kept_len) the input positive movie ids
              "pos_tier" :  shape (kept_len) the movie_tier of the input positive movie ids
                           where movie_tier = 0 for head, 1 for torso and 2 for tail of the
                           train positives frequency distribution partitioned into top 10%, middle 80% and bottom 10%.
              "kept_indices" :   shape (kept_len) Original batch row indices retained (empty-history rows are skipped)
              "label_rels_list" : if training, this is shape (kept_len * num_candidates)
            """
            
            return out_dict
        
        # Deterministic fingerprint so DDP worker ranks always hit rank 0's Arrow cache
        ds_fp = getattr(dataset, "_fingerprint", "in_mem")
        tiers_tag = "with_tiers" if self.movie_tiers is not None else "no_tiers"
        fp_raw = (
            f"{ds_fp}_y{self._yaml_sig}_s{seed}_k{self.num_candidates}_h{self.max_history}_"
            f"f{ranker_out_features}_t{training}_pp{int(preserve_positive)}_{tiers_tag}_{extra_fp_tag}"
        )
        map_fingerprint = hashlib.md5(fp_raw.encode("utf-8")).hexdigest()
        
        state = PartialState()
        with state.main_process_first():
            formatted_ds = dataset.map(
                function=_format_batch,
                with_indices=True,
                batched=True,
                batch_size=batch_size,
                remove_columns=dataset.column_names,
                new_fingerprint=map_fingerprint,
                desc="Formatting Parquet rows into Reranker Prompts",
            )
        
        qrels_dict: Dict[str, Dict[str, int]] = {}
        
        if training and "label_rels_list" in formatted_ds.column_names:
            all_labels = formatted_ds["labels_list"]
            all_rels = formatted_ds["label_rels_list"]
            for idx, row_labels in enumerate(all_labels):
                row_rels = all_rels[idx]
                qrels_dict[f"q_{idx}"] = {
                    row_labels[c_idx]: int(row_rels[c_idx])
                    for c_idx in range(self.num_candidates)
                }
        
        formatted_ds = formatted_ds.remove_columns(["labels_list"])
        return formatted_ds, qrels_dict, ranker_out_features
    
    def _get_user_history(
            self, user_ids: np.ndarray, timestamps: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """
        given used_ids and time_stamps, gets the max_history most recent watchd history
        and returns it.
        :param user_ids:
        :param timestamps:
        :return: dictionary of history items with the folowing keys and values being
                  2D array of shape(batch_size, max_history)
            "movie_id":
            "title" :
            "genres" :
            "rating" :
            "timestamp"
        """
        hist_movie_ids, hist_ratings, hist_timestamps = (
            self.user_history.get_history_with_timestamps_before_timestamp(
                user_id=user_ids,
                timestamp=timestamps,
                max_hist=self.max_history,
                most_recent_first=True,
            )
        )
        return {
            "movie_id": np.ascontiguousarray(hist_movie_ids, dtype=np.int32),
            "rating": np.ascontiguousarray(hist_ratings, dtype=np.float32),
            "timestamp": np.ascontiguousarray(hist_timestamps, dtype=np.int64),
        }

    def _get_candidate_details(
            self,
            candidate_movie_ids: Union[np.ndarray, List[List[int]]],
    ) -> Dict[str, np.ndarray]:
        """
        given a batch of candidate_movie_ids of shape (batch_size*num_candidates) returns a
        dictionary of their formatted titles and genres.
        :param candidate_movie_ids: flat array of shape (batch_size * num_candidates)
        :return: dictionary of the following keys and 2D values of shape (batch_size, num_candidates)
            "movie_id",
            "title",
            "genres",
        """
        
        batch_size = len(candidate_movie_ids)
        
        batch_dict = {
            "movie_id" : [],
            "title" : [],
            "genres" : [],
        }
        
        items: List[Dict[str, Any]] = []
        for b_idx in range(batch_size):
            candidate_batch = candidate_movie_ids[b_idx]
            cand_titles, cand_genres = self.movies.get_titles_and_genres(
                candidate_batch
            )
            batch_dict["movie_id"].append(candidate_batch)
            batch_dict["title"].append(cand_titles)
            batch_dict["genres"].append(cand_genres)

        out_dict = {k : np.array(v) for k, v in batch_dict.items()}
        
        return out_dict