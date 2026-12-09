import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from ranx import Qrels, Run, evaluate

TIER_NAMES: Dict[int, str] = {
    0: "head",
    1: "torso",
    2: "tail",
}

_HIST_RECENCY_RE = re.compile(r"\b\d+(?:m|h|d|mo|y)\s+ago\b", re.IGNORECASE)
_HIST_RATING_RE = re.compile(r"(?:\b[1-5](?:\.0)?\s*/\s*5\b|[★⭐])")


def lookup_movie_tiers(
    movie_ids: Union[np.ndarray, Sequence[int]],
    movie_tiers: np.ndarray,
    movie_offset: int = 0,
) -> np.ndarray:
    """
    Maps movie_ids to popularity frequency tiers {0: head, 1: torso, 2: tail}.
    Indices in `movie_tiers` are `movie_id - movie_offset`, with row 0 reserved
    for OOV `movie_id = 0`.
    """
    ids = np.asarray(movie_ids, dtype=np.int64)
    tiers_arr = np.asarray(movie_tiers, dtype=np.int64).reshape(-1)
    if tiers_arr.size == 0:
        return np.zeros(ids.shape, dtype=np.int64)

    indices = ids - int(movie_offset)
    # Row 0 is reserved for OOV movie_id <= 0 or out-of-range IDs
    invalid_mask = (ids <= 0) | (indices < 0) | (indices >= tiers_arr.size)
    safe_indices = np.where(invalid_mask, 0, indices)
    return tiers_arr[safe_indices]


def build_movie_tiers_from_counts(
    movie_counts: np.ndarray,
    head_quantile: float = 0.80,
    torso_quantile: float = 0.50,
) -> np.ndarray:
    """
    Fallback utility to construct a `movie_tiers` array (0=head, 1=torso, 2=tail,
    row 0 = OOV) from item interaction counts when not loaded from disk.
    """
    counts = np.asarray(movie_counts, dtype=np.float64).reshape(-1)
    tiers = np.full(counts.shape, 2, dtype=np.int64)
    if counts.size <= 1:
        return tiers

    pos_counts = counts[1:][counts[1:] > 0]
    if pos_counts.size == 0:
        tiers[0] = 2
        return tiers

    head_thresh = float(np.quantile(pos_counts, head_quantile))
    torso_thresh = float(np.quantile(pos_counts, torso_quantile))

    tiers[counts >= torso_thresh] = 1
    tiers[counts >= head_thresh] = 0
    tiers[0] = 2  # OOV movie_id=0 defaults to tail tier
    return tiers


def parse_prompt_candidates(
    prompt: str,
    candidate_labels: Sequence[str],
    emb_placeholder_token: str = "<|vision_pad|>",
) -> Optional[Dict[str, Any]]:
    """
    Locates the `K = len(candidate_labels)` rendered candidate lines inside a prompt,
    verifies consistent slot-label framing across all `K` lines, and extracts canonical
    item strings (with slot label and embedding placeholder stripped) for permutation
    testing and catalog-coverage diagnostics.
    """
    k = len(candidate_labels)
    if k == 0 or not prompt:
        return None

    lines = prompt.splitlines(keepends=True)
    emb_line_indices = [
        idx for idx, ln in enumerate(lines) if emb_placeholder_token in ln
    ]
    if len(emb_line_indices) >= k:
        cand_line_indices = emb_line_indices[-k:]
    else:
        # Fallback when emb_placeholder_token is omitted (text-only prompts)
        cand_line_indices = []
        scan_start = 0
        for lbl in candidate_labels:
            pat = re.compile(rf"(^|[\s\[\(\-])({re.escape(lbl)})(?=[\]\)\.\:\s])")
            found_idx = None
            for idx in range(scan_start, len(lines)):
                if pat.search(lines[idx]):
                    found_idx = idx
                    scan_start = idx + 1
                    break
            if found_idx is None:
                return None
            cand_line_indices.append(found_idx)

    label_spans: List[Tuple[int, int]] = []
    canonical_items: List[str] = []
    prefixes: List[str] = []
    right_delims: List[str] = []

    for lbl, line_idx in zip(candidate_labels, cand_line_indices):
        ln = lines[line_idx]
        m = re.search(rf"(^|[\s\[\(\-])({re.escape(lbl)})(?=[\]\)\.\:\s])", ln)
        if m is None:
            return None
        s, e = m.start(2), m.end(2)
        label_spans.append((s, e))
        prefixes.append(ln[:s])
        right_delims.append(ln[e : e + 1])

        body = (ln[:s] + ln[e:]).replace(emb_placeholder_token, " ")
        body = re.sub(r"^\s*[\[\(\-\.\:\)\]]+\s*", "", body)
        canonical_items.append(" ".join(body.split()))

    if len(set(prefixes)) != 1 or len(set(right_delims)) != 1:
        return None

    return {
        "lines": lines,
        "cand_line_indices": cand_line_indices,
        "label_spans": label_spans,
        "canonical_items": canonical_items,
    }


def permute_prompt_candidates(
    prompt: str,
    candidate_labels: Sequence[str],
    perm: Sequence[int],
    emb_placeholder_token: str = "<|vision_pad|>",
) -> Tuple[str, bool]:
    """
    Reorders the `K` candidate lines inside `prompt` according to `perm`
    (where new slot `new_i` displays old candidate `old_i = perm[new_i]` with
    reassigned label `candidate_labels[new_i]`).
    Returns `(permuted_prompt, True)` on success or `(prompt, False)` if parsing fails.
    """
    parsed = parse_prompt_candidates(
        prompt, candidate_labels, emb_placeholder_token=emb_placeholder_token
    )
    if parsed is None or len(perm) != len(candidate_labels):
        return prompt, False

    lines = list(parsed["lines"])
    cand_line_indices = parsed["cand_line_indices"]
    label_spans = parsed["label_spans"]

    orig_cand_lines = [lines[idx] for idx in cand_line_indices]
    for new_i, old_i in enumerate(perm):
        old_line = orig_cand_lines[int(old_i)]
        s_old, e_old = label_spans[int(old_i)]
        # Preserve original line ending of target slot position
        target_line = orig_cand_lines[new_i]
        target_eol = "\n" if target_line.endswith("\n") else ""
        relabelled = (
            old_line[:s_old] + str(candidate_labels[new_i]) + old_line[e_old:]
        ).rstrip("\r\n")
        lines[cand_line_indices[new_i]] = relabelled + target_eol

    return "".join(lines), True


def extract_history_length_from_prompt(
    prompt: str,
    candidate_labels: Optional[Sequence[str]] = None,
    emb_placeholder_token: str = "<|vision_pad|>",
    max_history: int = 10,
) -> int:
    """
    Counts the number of rendered watch-history lines before the candidate block in `prompt`.
    Matches `write_relative_delta` timestamps (`"20m ago"`, `"10d ago"`, `"3mo ago"`) first,
    with a rating-pattern fallback if relative timestamps are absent.
    """
    if not prompt:
        return 0
    lines = prompt.splitlines()
    cutoff = len(lines)
    if candidate_labels:
        parsed = parse_prompt_candidates(
            prompt, candidate_labels, emb_placeholder_token=emb_placeholder_token
        )
        if parsed is not None:
            cutoff = parsed["cand_line_indices"][0]
    if cutoff == len(lines):
        emb_idxs = [i for i, ln in enumerate(lines) if emb_placeholder_token in ln]
        if len(emb_idxs) >= 2:
            cutoff = emb_idxs[1]

    pre_lines = lines[:cutoff]
    cnt = sum(1 for ln in pre_lines if _HIST_RECENCY_RE.search(ln))
    if cnt == 0:
        cnt = sum(1 for ln in pre_lines if _HIST_RATING_RE.search(ln))
    return int(min(max_history, cnt))


def _rowwise_spearman_rho(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorized per-row Spearman rank correlation between 2D arrays `a` and `b` `[N, M]`.
    Average rank correlation across the 20 slots (1.0 = identical)"""
    n, m = a.shape
    if m <= 1:
        return np.zeros(n, dtype=np.float64)
    ra = np.argsort(np.argsort(a, axis=-1), axis=-1).astype(np.float64)
    rb = np.argsort(np.argsort(b, axis=-1), axis=-1).astype(np.float64)
    ra_c = ra - ra.mean(axis=-1, keepdims=True)
    rb_c = rb - rb.mean(axis=-1, keepdims=True)
    denom = np.sqrt(np.sum(ra_c * ra_c, axis=-1) * np.sum(rb_c * rb_c, axis=-1))
    return np.where(denom > 1e-12, np.sum(ra_c * rb_c, axis=-1) / denom, 0.0)


def _rowwise_kendall_tau_b(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact vectorized per-row Kendall's tau-b between 2D arrays `a` and `b` `[N, M]`.
    
    Average pairwise rank agreement across all BinaryComb(20, 2) =190 movie pairs
    where movie pairs are the ordering from prompt order of candidates then
    ordering after shuffled and permuting results back to comparable order.
    (1.0 = identical full ordering, 0.0 = unrelated).
    positional bias would make the pairs very different.
    """
    n, m = a.shape
    if m <= 1:
        return np.zeros(n, dtype=np.float64)
    idx_i, idx_j = np.triu_indices(m, k=1)
    s1 = np.sign(a[:, idx_i] - a[:, idx_j])
    s2 = np.sign(b[:, idx_i] - b[:, idx_j])
    prod = s1 * s2
    concordant = np.sum(prod > 0, axis=-1).astype(np.float64)
    discordant = np.sum(prod < 0, axis=-1).astype(np.float64)
    t1 = np.sum(s1 != 0, axis=-1).astype(np.float64)
    t2 = np.sum(s2 != 0, axis=-1).astype(np.float64)
    denom = np.sqrt(t1 * t2)
    return np.where(denom > 0.0, (concordant - discordant) / denom, 0.0)


def _rowwise_topk_overlap_and_jaccard(
    a: np.ndarray, b: np.ndarray, k: int
) -> Tuple[float, float]:
    """Computes mean Top-K set overlap (`|A∩B|/K`) and Jaccard (`|A∩B|/|A∪B|`)."""
    n, m = a.shape
    k_eff = min(int(k), m)
    if n == 0 or k_eff == 0:
        return 0.0, 0.0
    top_a = np.argsort(-a, axis=-1)[:, :k_eff]
    top_b = np.argsort(-b, axis=-1)[:, :k_eff]
    # Vectorized set intersection via broadcast equality `[N, K, K]`
    inter = (top_a[:, :, None] == top_b[:, None, :]).any(axis=-1).sum(axis=-1).astype(np.float64)
    overlap = float(np.mean(inter / float(k_eff)))
    union = (2.0 * float(k_eff)) - inter
    jaccard = float(np.mean(np.where(union > 0.0, inter / union, 0.0)))
    return overlap, jaccard


def _extract_positive_indices(
    n_preds: int,
    qrels_dict: Dict[str, Dict[str, int]],
    candidate_labels: Sequence[str],
) -> np.ndarray:
    label_to_idx = {lbl: idx for idx, lbl in enumerate(candidate_labels)}
    pos_indices = np.full(n_preds, -1, dtype=np.int64)
    for row_idx in range(n_preds):
        rel_map = qrels_dict.get(f"q_{row_idx}", {})
        for lbl, rel in rel_map.items():
            if int(rel) > 0 and lbl in label_to_idx:
                pos_indices[row_idx] = label_to_idx[lbl]
                break
    return pos_indices


def _compute_reordering_dynamics(
    rr_scores: np.ndarray,
    s2_scores: np.ndarray,
    pos_indices: np.ndarray,
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Computes query-level Win/Tie/Loss rates, Top-K Promotion/Demotion rates,
    Stage-2 Spearman rank correlation, and Stage-2 Top-K Jaccard overlap.
    """
    valid_mask = pos_indices >= 0
    if not np.any(valid_mask):
        return {}

    v_rr = rr_scores[valid_mask]
    v_s2 = s2_scores[valid_mask]
    v_pos = pos_indices[valid_mask]
    n_v = int(v_pos.size)
    row_ar = np.arange(n_v)

    rr_pos = v_rr[row_ar, v_pos]
    s2_pos = v_s2[row_ar, v_pos]
    rr_ranks = (v_rr > rr_pos[:, None]).sum(axis=1) + 1
    s2_ranks = (v_s2 > s2_pos[:, None]).sum(axis=1) + 1

    wins = rr_ranks < s2_ranks
    ties = rr_ranks == s2_ranks
    losses = rr_ranks > s2_ranks

    win_rate = float(np.mean(wins))
    tie_rate = float(np.mean(ties))
    loss_rate = float(np.mean(losses))

    s2_outside = s2_ranks > top_k
    s2_inside = s2_ranks <= top_k
    n_outside = int(np.sum(s2_outside))
    n_inside = int(np.sum(s2_inside))
    n_promo = int(np.sum(s2_outside & (rr_ranks <= top_k)))
    n_demo = int(np.sum(s2_inside & (rr_ranks > top_k)))
    promo_rate = (n_promo / float(n_outside)) if n_outside > 0 else 0.0
    demo_rate = (n_demo / float(n_inside)) if n_inside > 0 else 0.0

    rr_ndcg = np.where(rr_ranks <= top_k, 1.0 / np.log2(rr_ranks + 1.0), 0.0)
    s2_ndcg = np.where(s2_ranks <= top_k, 1.0 / np.log2(s2_ranks + 1.0), 0.0)

    spearman_rho = float(np.mean(_rowwise_spearman_rho(v_rr, v_s2)))
    topk_overlap, topk_jaccard = _rowwise_topk_overlap_and_jaccard(v_rr, v_s2, top_k)

    return {
        "n": n_v,
        f"s2_ndcg@{top_k}": round(float(np.mean(s2_ndcg)), 5),
        f"rr_ndcg@{top_k}": round(float(np.mean(rr_ndcg)), 5),
        f"delta_ndcg@{top_k}": round(float(np.mean(rr_ndcg - s2_ndcg)), 5),
        "win_rate": round(win_rate, 5),
        "tie_rate": round(tie_rate, 5),
        "loss_rate": round(loss_rate, 5),
        "net_win_rate": round(win_rate - loss_rate, 5),
        f"top{top_k}_promo_rate": round(promo_rate, 5),
        f"top{top_k}_demo_rate": round(demo_rate, 5),
        f"n_top{top_k}_promoted": n_promo,
        f"n_top{top_k}_demoted": n_demo,
        "s2_spearman_rho": round(spearman_rho, 5),
        f"s2_top{top_k}_overlap": round(topk_overlap, 5),
        f"s2_top{top_k}_jaccard": round(topk_jaccard, 5),
    }


def _paired_bootstrap_ci(
    rr_vals: np.ndarray,
    s2_vals: np.ndarray,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> Dict[str, float]:
    """Chunked vectorized paired bootstrap 95% confidence interval for `mean(rr_vals - s2_vals)`."""
    deltas = np.asarray(rr_vals, dtype=np.float64) - np.asarray(
        s2_vals, dtype=np.float64
    )
    n = int(deltas.size)
    if n == 0:
        return {
            "n": 0,
            "mean_delta": 0.0,
            "ci95_lo": 0.0,
            "ci95_hi": 0.0,
            "p_gt_zero": 0.0,
        }
    mean_d = float(np.mean(deltas))
    if n == 1 or n_bootstrap <= 0:
        return {
            "n": n,
            "mean_delta": round(mean_d, 5),
            "ci95_lo": round(mean_d, 5),
            "ci95_hi": round(mean_d, 5),
            "p_gt_zero": 1.0 if mean_d > 0.0 else 0.0,
        }

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_bootstrap, dtype=np.float64)
    chunk = min(50, n_bootstrap)
    done = 0
    while done < n_bootstrap:
        cur = min(chunk, n_bootstrap - done)
        idx = rng.integers(0, n, size=(cur, n))
        boot_means[done : done + cur] = deltas[idx].mean(axis=1)
        done += cur

    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": n,
        "mean_delta": round(mean_d, 5),
        "ci95_lo": round(float(lo), 5),
        "ci95_hi": round(float(hi), 5),
        "p_gt_zero": round(float(np.mean(boot_means > 0.0)), 4),
    }


def _gini_coefficient(counts: np.ndarray) -> float:
    c = np.asarray(counts, dtype=np.float64).reshape(-1)
    u = int(c.size)
    total = float(np.sum(c))
    if u <= 1 or total <= 0.0:
        return 0.0
    c_sorted = np.sort(c)
    rank = np.arange(1, u + 1, dtype=np.float64)
    return float((2.0 * np.sum(rank * c_sorted)) / (float(u) * total) - (u + 1.0) / float(u))


def _compute_catalog_and_diversity(
    rr_scores: np.ndarray,
    s2_scores: Optional[np.ndarray],
    top_k: int = 5,
    candidate_embs: Optional[np.ndarray] = None,
    candidate_items: Optional[Sequence[Sequence[Any]]] = None,
) -> Dict[str, Any]:
    """
    Computes beyond-accuracy slate & catalog guardrails (side-by-side vs. Stage-2):
      - Catalog Coverage@K & Exposure Gini@K
      - Novelty@K (mean self-information `-log2 p(item)` across candidate pool)
      - Intra-List Diversity ILD@K (mean pairwise cosine distance among Top-K `candidate_embs`)
    """
    n_preds, n_cands = rr_scores.shape
    k_eff = min(int(top_k), n_cands)
    if n_preds == 0 or k_eff == 0:
        return {}

    rr_topk = np.argsort(-rr_scores, axis=-1)[:, :k_eff]
    s2_topk = (
        np.argsort(-s2_scores[:n_preds], axis=-1)[:, :k_eff]
        if (s2_scores is not None and s2_scores.shape[:2] == (n_preds, n_cands))
        else None
    )

    out: Dict[str, Any] = {"num_queries": n_preds, "top_k": k_eff}

    # 1. Intra-List Diversity (ILD@K) from candidate embeddings `[N, M, D]`
    if candidate_embs is not None:
        embs = np.asarray(candidate_embs, dtype=np.float64)[:n_preds]
        if embs.ndim == 3 and embs.shape[0] == n_preds and embs.shape[1] == n_cands and k_eff >= 2:
            norms = np.linalg.norm(embs, axis=-1, keepdims=True)
            normed = embs / np.clip(norms, 1e-12, None)
            row_ar = np.arange(n_preds)[:, None]

            def _mean_ild(topk_idx: np.ndarray) -> float:
                sel = normed[row_ar, topk_idx]  # [N, K, D]
                sim = np.einsum("nkd,njd->nkj", sel, sel)
                # Off-diagonal mean cosine similarity -> distance = 1 - sim
                off_diag_sum = np.sum(sim, axis=(1, 2)) - float(k_eff)
                mean_cos = off_diag_sum / float(k_eff * (k_eff - 1))
                return float(np.mean(1.0 - mean_cos))

            rr_ild = _mean_ild(rr_topk)
            out[f"rr_ild@{k_eff}"] = round(rr_ild, 5)
            if s2_topk is not None:
                s2_ild = _mean_ild(s2_topk)
                out[f"s2_ild@{k_eff}"] = round(s2_ild, 5)
                out[f"delta_ild@{k_eff}"] = round(rr_ild - s2_ild, 5)

    # 2. Catalog Coverage@K, Exposure Gini@K, and Novelty@K
    if candidate_items is not None and len(candidate_items) >= n_preds:
        item_to_int: Dict[Any, int] = {}
        item_grid = np.empty((n_preds, n_cands), dtype=np.int64)
        valid_grid = True
        for r in range(n_preds):
            row_items = candidate_items[r]
            if row_items is None or len(row_items) < n_cands:
                valid_grid = False
                break
            for c in range(n_cands):
                key = row_items[c]
                code = item_to_int.get(key)
                if code is None:
                    code = len(item_to_int)
                    item_to_int[key] = code
                item_grid[r, c] = code

        if valid_grid and len(item_to_int) > 0:
            u_items = len(item_to_int)
            pool_counts = np.bincount(item_grid.reshape(-1), minlength=u_items).astype(np.float64)
            p_pool = pool_counts / max(1.0, float(n_preds * n_cands))
            self_info = -np.log2(np.clip(p_pool, 1e-12, 1.0))
            row_ar = np.arange(n_preds)[:, None]

            def _exposure_stats(topk_idx: np.ndarray) -> Tuple[float, int, float, float]:
                sel_codes = item_grid[row_ar, topk_idx].reshape(-1)
                exp_counts = np.bincount(sel_codes, minlength=u_items)
                n_unique = int(np.sum(exp_counts > 0))
                cov = n_unique / float(u_items)
                gini = _gini_coefficient(exp_counts)
                novelty = float(np.mean(self_info[sel_codes]))
                return cov, n_unique, gini, novelty

            rr_cov, rr_uniq, rr_gini, rr_nov = _exposure_stats(rr_topk)
            out["pool_unique_items"] = u_items
            out[f"rr_catalog_coverage@{k_eff}"] = round(rr_cov, 5)
            out[f"rr_unique_exposed@{k_eff}"] = rr_uniq
            out[f"rr_gini@{k_eff}"] = round(rr_gini, 5)
            out[f"rr_novelty@{k_eff}"] = round(rr_nov, 5)

            if s2_topk is not None:
                s2_cov, s2_uniq, s2_gini, s2_nov = _exposure_stats(s2_topk)
                out[f"s2_catalog_coverage@{k_eff}"] = round(s2_cov, 5)
                out[f"s2_unique_exposed@{k_eff}"] = s2_uniq
                out[f"s2_gini@{k_eff}"] = round(s2_gini, 5)
                out[f"s2_novelty@{k_eff}"] = round(s2_nov, 5)
                out[f"delta_catalog_coverage@{k_eff}"] = round(rr_cov - s2_cov, 5)
                out[f"delta_gini@{k_eff}"] = round(rr_gini - s2_gini, 5)
                out[f"delta_novelty@{k_eff}"] = round(rr_nov - s2_nov, 5)

    return out


def compute_permutation_consistency_metrics(
    base_log_probs: np.ndarray,
    unpermuted_log_probs: np.ndarray,
    top_k: int = 5,
    qrels_dict: Optional[Dict[str, Dict[str, int]]] = None,
    candidate_labels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    3C Candidate Permutation Consistency Diagnostic:
    Compares baseline candidate log-probs against un-permuted log-probs obtained from
    randomly reordered candidate prompts (with matching permuted `ranker_embs`).
    Isolates order sensitivity inside Qwen's causal transformer layers.
    """
    base = np.asarray(base_log_probs, dtype=np.float64)
    perm = np.asarray(unpermuted_log_probs, dtype=np.float64)
    n_preds = min(len(base), len(perm))
    if n_preds == 0 or base.ndim != 2 or perm.shape[:2] != base.shape[:2]:
        return {"skipped": True, "reason": "Empty or mismatched log_probs"}

    base = base[:n_preds]
    perm = perm[:n_preds]
    n_cands = int(base.shape[1])
    k_eff = min(int(top_k), n_cands)

    tau_b = _rowwise_kendall_tau_b(base, perm)
    rho = _rowwise_spearman_rho(base, perm)
    top1_agree = float(np.mean(np.argmax(base, axis=-1) == np.argmax(perm, axis=-1)))
    topk_overlap, topk_jaccard = _rowwise_topk_overlap_and_jaccard(base, perm, k_eff)

    p_base = np.exp(base - np.max(base, axis=-1, keepdims=True))
    p_base = p_base / np.clip(np.sum(p_base, axis=-1, keepdims=True), 1e-12, None)
    lp_base = base - np.log(np.clip(np.sum(np.exp(base), axis=-1, keepdims=True), 1e-12, None))
    lp_perm = perm - np.log(np.clip(np.sum(np.exp(perm), axis=-1, keepdims=True), 1e-12, None))
    kl_vals = np.sum(p_base * (lp_base - lp_perm), axis=-1)
    log_abs = np.abs(lp_base - lp_perm)

    # p10 kendal tau is 10th-percentile Kendall's tau
    # which is how consistent the worst 10% of queries are.
    
    #top1 agreement is the fraction of queries where the #1 ranked movie stays identical
    # after shuffling (1.0 = 100%).
    
    #top5 overlap is the average fraction of the Top-5 set retained after shuffling
    #(`|A∩B|/K`)
    
    # top k jaccard: Jaccard (`|A∩B|/|A∪B|`)
    
    #kl divergence is diff between the prompt distr and the permuted prompt distr
    
    #p95_log_prob_abs_diff is the 95th percentile of the absolute change in natural
    # log-probability across every individual (query, candidate) pair in the evaluation slice.
    # that is, meaning 95% of all candidate slots 4_864 of 5_120 have a log-probability shift
    # at or below this number, and only the worst 5% (256 slots) exceed it.
    # 0.5 is normal for a Causal backbone with sharp logits.
    ## A low mean_kl_divergence ~ 0.02 and large top5_overlap ~ 94%
    #    alongside p95_log_prob_abs_diff = 0.5, says that the worst 5% log-prob
    #    shifts are concentrated on low-probability bottom-ranked candidates rather
    #    than the Top-5 recommendations
    
    res: Dict[str, Any] = {
        "num_examples": n_preds,
        "mean_kendall_tau": round(float(np.mean(tau_b)), 5),
        "p10_kendall_tau": round(float(np.percentile(tau_b, 10)), 5),
        "mean_spearman_rho": round(float(np.mean(rho)), 5),
        "top1_agreement": round(top1_agree, 5),
        f"top{k_eff}_overlap": round(topk_overlap, 5),
        f"top{k_eff}_jaccard": round(topk_jaccard, 5),
        "mean_kl_divergence": round(float(np.mean(kl_vals)), 6),
        "mean_log_prob_abs_diff": round(float(np.mean(log_abs)), 6),
        "p95_log_prob_abs_diff": round(float(np.percentile(log_abs, 95)), 6),
    }

    if qrels_dict is not None:
        labels = (
            list(candidate_labels)
            if candidate_labels is not None
            else [chr(ord("A") + i) for i in range(n_cands)]
        )
        pos_idx = _extract_positive_indices(n_preds, qrels_dict, labels[:n_cands])
        valid = pos_idx >= 0
        if np.any(valid):
            vb, vp, vpos = base[valid], perm[valid], pos_idx[valid]
            row_ar = np.arange(vpos.size)
            rb = (vb > vb[row_ar, vpos][:, None]).sum(axis=1) + 1
            rp = (vp > vp[row_ar, vpos][:, None]).sum(axis=1) + 1
            ndcg_b = float(np.where(rb <= k_eff, 1.0 / np.log2(rb + 1.0), 0.0).mean())
            ndcg_p = float(np.where(rp <= k_eff, 1.0 / np.log2(rp + 1.0), 0.0).mean())
            res[f"base_ndcg@{k_eff}"] = round(ndcg_b, 5)
            res[f"perm_ndcg@{k_eff}"] = round(ndcg_p, 5)
            res[f"delta_ndcg@{k_eff}"] = round(ndcg_p - ndcg_b, 5)

    return res


def compute_flipped_query_quantization_cost(
    quant_log_probs: np.ndarray,
    fp32_log_probs: np.ndarray,
    qrels_dict: Dict[str, Dict[str, int]],
    top_k: int = 5,
    candidate_labels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Measures ranking quality change (`ΔNDCG@K`, `ΔP@1`) specifically on the subset of queries
    where a quantized model flipped Top-1 relative to FP32, plus FP32 Top-1 vs. Top-2 margin
    on flipped vs. agreed queries to verify whether flips occur on near-ties.
    """
    q_arr = np.asarray(quant_log_probs, dtype=np.float64)
    f_arr = np.asarray(fp32_log_probs, dtype=np.float64)
    n_preds = min(len(q_arr), len(f_arr), len(qrels_dict))
    if n_preds == 0 or q_arr.ndim != 2 or f_arr.shape[:2] != q_arr.shape[:2]:
        return {}

    q_arr = q_arr[:n_preds]
    f_arr = f_arr[:n_preds]
    n_cands = int(q_arr.shape[1])
    k_eff = min(int(top_k), n_cands)
    labels = (
        list(candidate_labels)
        if candidate_labels is not None
        else [chr(ord("A") + i) for i in range(n_cands)]
    )
    pos_idx = _extract_positive_indices(n_preds, qrels_dict, labels[:n_cands])
    valid = pos_idx >= 0
    if not np.any(valid):
        return {}

    vq, vf, vpos = q_arr[valid], f_arr[valid], pos_idx[valid]
    n_v = int(vpos.size)
    row_ar = np.arange(n_v)

    flipped = np.argmax(vq, axis=-1) != np.argmax(vf, axis=-1)
    n_flipped = int(np.sum(flipped))

    # FP32 top1 - top2 margin
    f_sorted = np.sort(vf, axis=-1)
    f_margin = f_sorted[:, -1] - f_sorted[:, -2] if n_cands >= 2 else np.zeros(n_v)

    if n_flipped == 0:
        return {
            "n_valid": n_v,
            "n_flipped": 0,
            "flip_rate": 0.0,
            f"fp32_ndcg@{k_eff}_on_flipped": 0.0,
            f"quant_ndcg@{k_eff}_on_flipped": 0.0,
            f"delta_ndcg@{k_eff}_on_flipped": 0.0,
            "fp32_p1_on_flipped": 0.0,
            "quant_p1_on_flipped": 0.0,
            "delta_p1_on_flipped": 0.0,
            "mean_fp32_margin_on_flipped": 0.0,
            "mean_fp32_margin_on_agreed": round(float(np.mean(f_margin)), 5),
        }

    rq = (vq > vq[row_ar, vpos][:, None]).sum(axis=1) + 1
    rf = (vf > vf[row_ar, vpos][:, None]).sum(axis=1) + 1

    ndcg_q = np.where(rq <= k_eff, 1.0 / np.log2(rq + 1.0), 0.0)
    ndcg_f = np.where(rf <= k_eff, 1.0 / np.log2(rf + 1.0), 0.0)
    p1_q = (rq == 1).astype(np.float64)
    p1_f = (rf == 1).astype(np.float64)

    f_ndcg_fl = float(np.mean(ndcg_f[flipped]))
    q_ndcg_fl = float(np.mean(ndcg_q[flipped]))
    f_p1_fl = float(np.mean(p1_f[flipped]))
    q_p1_fl = float(np.mean(p1_q[flipped]))

    agreed = ~flipped
    return {
        "n_valid": n_v,
        "n_flipped": n_flipped,
        "flip_rate": round(n_flipped / float(n_v), 5),
        f"fp32_ndcg@{k_eff}_on_flipped": round(f_ndcg_fl, 5),
        f"quant_ndcg@{k_eff}_on_flipped": round(q_ndcg_fl, 5),
        f"delta_ndcg@{k_eff}_on_flipped": round(q_ndcg_fl - f_ndcg_fl, 5),
        "fp32_p1_on_flipped": round(f_p1_fl, 5),
        "quant_p1_on_flipped": round(q_p1_fl, 5),
        "delta_p1_on_flipped": round(q_p1_fl - f_p1_fl, 5),
        "mean_fp32_margin_on_flipped": round(float(np.mean(f_margin[flipped])), 5),
        "mean_fp32_margin_on_agreed": round(
            float(np.mean(f_margin[agreed])) if np.any(agreed) else 0.0, 5
        ),
    }


def compute_composite_reranker_metrics(
    candidate_scores: np.ndarray,
    qrels_dict: Dict[str, Dict[str, int]],
    query_tiers: Union[Sequence[int], np.ndarray, Dict[str, int]],
    top_k: int = 5,
    candidate_labels: Optional[List[str]] = None,
    tier_weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    stage2_candidate_scores: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Computes overall NDCG@K, MRR@K, Recall@K, Precision@{K,1,5},
    per-tier NDCG@K and Recall@K (head, torso, tail),
    `composite_ndcg@K` (sum of tier NDCGs weighted by `tier_weights`),
    candidate score distribution diagnostics (`cand_logit_entropy`,
    `cand_logit_std`, `cand_top1_prob`), and optional Stage-2 reordering
    dynamics (`delta_ndcg_vs_s2@K`, Win/Tie/Loss, Top-K Promo/Demo, Spearman rho).
    """
    scores_arr = np.asarray(candidate_scores, dtype=np.float64)
    if candidate_labels is None:
        n_cands = scores_arr.shape[1] if scores_arr.ndim == 2 else top_k
        candidate_labels = [chr(ord("A") + i) for i in range(n_cands)]

    n_avail_qrels = len(qrels_dict)
    n_preds = min(len(scores_arr), n_avail_qrels)

    ndcg_key = f"ndcg@{top_k}"
    mrr_key = f"mrr@{top_k}"
    recall_key = f"recall@{top_k}"
    prec_k_key = f"precision@{top_k}"
    prec_1_key = "precision@1"
    prec_5_key = "precision@5"

    if n_preds == 0:
        return {
            f"balanced_ndcg@{top_k}": 0.0,
            f"composite_ndcg@{top_k}": 0.0,
            ndcg_key: 0.0,
            mrr_key: 0.0,
            recall_key: 0.0,
            prec_k_key: 0.0,
            prec_1_key: 0.0,
            prec_5_key: 0.0,
            f"ndcg_head@{top_k}": 0.0,
            f"ndcg_torso@{top_k}": 0.0,
            f"ndcg_tail@{top_k}": 0.0,
            f"recall_head@{top_k}": 0.0,
            f"recall_torso@{top_k}": 0.0,
            f"recall_tail@{top_k}": 0.0,
            "cand_logit_entropy": 0.0,
            "cand_logit_std": 0.0,
            "cand_top1_prob": 0.0,
        }

    scores_arr = scores_arr[:n_preds]
    q_keys = [f"q_{idx}" for idx in range(n_preds)]

    # Candidate probability distribution diagnostics across queries
    shifted_scores = scores_arr - np.max(scores_arr, axis=-1, keepdims=True)
    exp_scores = np.exp(shifted_scores)
    probs = exp_scores / np.clip(
        np.sum(exp_scores, axis=-1, keepdims=True), 1e-12, None
    )
    cand_logit_entropy = float(
        -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=-1).mean()
    )
    cand_logit_std = float(np.std(scores_arr, axis=-1).mean())
    cand_top1_prob = float(np.max(probs, axis=-1).mean())

    n_cols = (
        min(len(candidate_labels), scores_arr.shape[1])
        if scores_arr.ndim == 2
        else len(candidate_labels)
    )
    run_dict: Dict[str, Dict[str, float]] = {
        q_keys[idx]: {
            candidate_labels[c_idx]: float(scores_arr[idx, c_idx])
            for c_idx in range(n_cols)
        }
        for idx in range(n_preds)
    }
    active_qrels_dict: Dict[str, Dict[str, int]] = {
        k: qrels_dict[k] for k in q_keys
    }

    overall_metric_keys = list(
        dict.fromkeys(
            [ndcg_key, mrr_key, recall_key, prec_k_key, prec_1_key, prec_5_key]
        )
    )
    overall_res = evaluate(
        Qrels(active_qrels_dict),
        Run(run_dict),
        overall_metric_keys,
    )

    if isinstance(query_tiers, dict):
        tiers_list = [int(query_tiers.get(k, 0)) for k in q_keys]
    else:
        tiers_arr = np.asarray(query_tiers, dtype=np.int64).reshape(-1)
        tiers_list = [
            int(tiers_arr[idx]) if idx < tiers_arr.size else 0
            for idx in range(n_preds)
        ]

    tier_ndcgs: Dict[int, float] = {}
    tier_recalls: Dict[int, float] = {}
    active_weight_sum = 0.0
    weighted_ndcg_sum = 0.0

    for tier_id, tier_name in TIER_NAMES.items():
        tier_q_keys = [
            q_keys[idx] for idx, t in enumerate(tiers_list) if t == tier_id
        ]
        w = float(tier_weights[tier_id])
        if len(tier_q_keys) > 0:
            tier_qrels = Qrels({k: active_qrels_dict[k] for k in tier_q_keys})
            tier_run = Run({k: run_dict[k] for k in tier_q_keys})
            tier_eval = evaluate(
                tier_qrels, tier_run, [ndcg_key, recall_key]
            )
            tier_ndcg_val = float(tier_eval[ndcg_key])
            tier_recall_val = float(tier_eval[recall_key])
            tier_ndcgs[tier_id] = tier_ndcg_val
            tier_recalls[tier_id] = tier_recall_val
            weighted_ndcg_sum += w * tier_ndcg_val
            active_weight_sum += w
        else:
            tier_ndcgs[tier_id] = 0.0
            tier_recalls[tier_id] = 0.0

    total_target_weight = float(sum(tier_weights))
    if active_weight_sum > 0.0:
        composite_ndcg = weighted_ndcg_sum * (total_target_weight / active_weight_sum)
    else:
        composite_ndcg = float(overall_res[ndcg_key]) * total_target_weight

    overall_ndcg_val = float(overall_res[ndcg_key])
    balanced_ndcg = 0.5 * overall_ndcg_val + 0.5 * float(composite_ndcg)
    metrics_out: Dict[str, float] = {
        f"balanced_ndcg@{top_k}": float(balanced_ndcg),
        f"composite_ndcg@{top_k}": float(composite_ndcg),
        ndcg_key: overall_ndcg_val,
        mrr_key: float(overall_res[mrr_key]),
        recall_key: float(overall_res[recall_key]),
        prec_k_key: float(overall_res[prec_k_key]),
        prec_1_key: float(overall_res[prec_1_key]),
        prec_5_key: float(overall_res[prec_5_key]),
        f"ndcg_head@{top_k}": tier_ndcgs[0],
        f"ndcg_torso@{top_k}": tier_ndcgs[1],
        f"ndcg_tail@{top_k}": tier_ndcgs[2],
        f"recall_head@{top_k}": tier_recalls[0],
        f"recall_torso@{top_k}": tier_recalls[1],
        f"recall_tail@{top_k}": tier_recalls[2],
        "cand_logit_entropy": round(cand_logit_entropy, 5),
        "cand_logit_std": round(cand_logit_std, 5),
        "cand_top1_prob": round(cand_top1_prob, 5),
    }

    if stage2_candidate_scores is not None and scores_arr.ndim == 2:
        s2_arr = np.asarray(stage2_candidate_scores, dtype=np.float64)[:n_preds]
        if s2_arr.shape == scores_arr.shape:
            pos_idx = _extract_positive_indices(
                n_preds, active_qrels_dict, candidate_labels[:n_cols]
            )
            reord = _compute_reordering_dynamics(
                scores_arr, s2_arr, pos_idx, top_k=top_k
            )
            if reord:
                metrics_out[f"s2_ndcg@{top_k}"] = float(reord[f"s2_ndcg@{top_k}"])
                metrics_out[f"delta_ndcg_vs_s2@{top_k}"] = float(
                    reord[f"delta_ndcg@{top_k}"]
                )
                metrics_out["win_rate_vs_s2"] = float(reord["win_rate"])
                metrics_out["tie_rate_vs_s2"] = float(reord["tie_rate"])
                metrics_out["loss_rate_vs_s2"] = float(reord["loss_rate"])
                metrics_out["net_win_rate_vs_s2"] = float(reord["net_win_rate"])
                metrics_out[f"top{top_k}_promo_rate"] = float(
                    reord[f"top{top_k}_promo_rate"]
                )
                metrics_out[f"top{top_k}_demo_rate"] = float(
                    reord[f"top{top_k}_demo_rate"]
                )
                metrics_out["s2_spearman_rho"] = float(reord["s2_spearman_rho"])
                metrics_out[f"s2_top{top_k}_jaccard"] = float(
                    reord[f"s2_top{top_k}_jaccard"]
                )

    return metrics_out


def make_reranker_compute_metrics(
    qrels_dict: Dict[str, Dict[str, int]],
    query_tiers: Union[Sequence[int], np.ndarray, Dict[str, int]],
    top_k: int = 5,
    candidate_labels: Optional[List[str]] = None,
    tier_weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    stage2_candidate_scores: Optional[np.ndarray] = None,
) -> Callable:
    """
    Factory returning a Hugging Face `Trainer` `compute_metrics` callback
    that evaluates `balanced_ndcg@K`, `composite_ndcg@K`, per-tier `ndcg`/`recall`,
    `ndcg@K`, `mrr@K`, `recall@K`, `precision@{K,1,5}`, and optional Stage-2
    reordering dynamics (`win_rate_vs_s2`, `net_win_rate_vs_s2`, `s2_spearman_rho`).
    """

    def compute_metrics(eval_pred) -> Dict[str, float]:
        candidate_scores, _ = eval_pred
        return compute_composite_reranker_metrics(
            candidate_scores=candidate_scores,
            qrels_dict=qrels_dict,
            query_tiers=query_tiers,
            top_k=top_k,
            candidate_labels=candidate_labels,
            tier_weights=tier_weights,
            stage2_candidate_scores=stage2_candidate_scores,
        )

    return compute_metrics


def compute_interaction_and_calibration_diagnostics(
    candidate_scores: np.ndarray,
    qrels_dict: Dict[str, Dict[str, int]],
    query_tiers: Union[Sequence[int], np.ndarray, Dict[str, int]],
    top_k: int = 5,
    candidate_labels: Optional[List[str]] = None,
    tier_weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    stage2_candidate_scores: Optional[np.ndarray] = None,
    candidate_embs: Optional[np.ndarray] = None,
    candidate_items: Optional[Sequence[Sequence[Any]]] = None,
    history_lengths: Optional[Sequence[int]] = None,
    n_ece_bins: int = 10,
    n_bootstrap: int = 500,
    bootstrap_seed: int = 42,
) -> Dict[str, object]:
    """
    Computes 3B quality, interaction, reordering, bootstrap-CI, history-stratified, and
    catalog/diversity diagnostics on predicted candidate scores/log-probs:
      1. Calibration (full split & natural top-(M-1)): 10-bin ECE, Brier, NLL, and post-hoc T*.
      2. Causal-Mask Slot Bias: top-1 prediction distribution, entropy ratio, and half-split acc.
      3. Stage-2 Reranker Lift: aggregate delta, natural vs. injected breakdown, query-level
         Win/Tie/Loss & Promo/Demo dynamics, paired bootstrap 95% CI, and watch-history-length lift.
      4. Beyond-Accuracy Guardrails: Catalog Coverage@K, Gini@K, ILD@K, and Novelty@K vs. Stage-2.
    """
    scores = np.asarray(candidate_scores, dtype=np.float64)
    n_preds = min(len(scores), len(qrels_dict))
    if n_preds == 0 or scores.ndim != 2:
        return {}

    scores = scores[:n_preds]
    n_cands = int(scores.shape[1])
    if candidate_labels is None:
        candidate_labels = [chr(ord("A") + i) for i in range(n_cands)]

    pos_indices = _extract_positive_indices(
        n_preds, qrels_dict, candidate_labels[:n_cands]
    )
    valid_mask = pos_indices >= 0
    valid_scores = scores[valid_mask]
    valid_pos = pos_indices[valid_mask]
    n_valid = int(valid_pos.size)

    def _softmax_and_log_softmax(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        shifted = z - np.max(z, axis=-1, keepdims=True)
        exp_z = np.exp(shifted)
        sum_exp = np.clip(np.sum(exp_z, axis=-1, keepdims=True), 1e-12, None)
        probs = exp_z / sum_exp
        log_probs = shifted - np.log(sum_exp)
        return probs, log_probs

    def _ece(conf: np.ndarray, correct: np.ndarray, n_bins: int) -> float:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        ece_val = 0.0
        for b in range(n_bins):
            lo, hi = edges[b], edges[b + 1]
            in_bin = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
            cnt = int(np.sum(in_bin))
            if cnt > 0:
                ece_val += (cnt / float(len(conf))) * abs(
                    float(np.mean(correct[in_bin])) - float(np.mean(conf[in_bin]))
                )
        return float(ece_val)

    def _compute_calibration_block(
        sc: np.ndarray, pos: np.ndarray
    ) -> Dict[str, float]:
        n_q = int(pos.size)
        if n_q == 0:
            return {}
        probs, log_probs = _softmax_and_log_softmax(sc)
        pred_top1 = np.argmax(sc, axis=-1)
        top1_conf = np.max(probs, axis=-1)
        top1_correct = (pred_top1 == pos).astype(np.float64)

        row_ar_c = np.arange(n_q)
        raw_nll = float(-np.mean(log_probs[row_ar_c, pos]))
        one_hot = np.zeros_like(probs)
        one_hot[row_ar_c, pos] = 1.0
        brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=-1)))
        raw_ece = _ece(top1_conf, top1_correct, n_ece_bins)

        # Coarse-to-fine 1D search for optimal temperature T* minimizing NLL
        def _nll_at_temp(t: float) -> float:
            _, lp_t = _softmax_and_log_softmax(sc / t)
            return float(-np.mean(lp_t[row_ar_c, pos]))

        coarse_ts = np.geomspace(0.1, 5.0, 50)
        coarse_nlls = [_nll_at_temp(float(t)) for t in coarse_ts]
        best_idx = int(np.argmin(coarse_nlls))
        lo_t = float(coarse_ts[max(0, best_idx - 1)])
        hi_t = float(coarse_ts[min(len(coarse_ts) - 1, best_idx + 1)])
        fine_ts = np.linspace(lo_t, hi_t, 40)
        fine_nlls = [_nll_at_temp(float(t)) for t in fine_ts]
        best_t = float(fine_ts[int(np.argmin(fine_nlls))])

        probs_t, log_probs_t = _softmax_and_log_softmax(sc / best_t)
        post_temp_nll = float(-np.mean(log_probs_t[row_ar_c, pos]))
        post_temp_ece = _ece(np.max(probs_t, axis=-1), top1_correct, n_ece_bins)

        return {
            "num_valid_queries": n_q,
            "top1_accuracy": round(float(np.mean(top1_correct)), 5),
            "mean_top1_confidence": round(float(np.mean(top1_conf)), 5),
            "confidence_minus_accuracy": round(
                float(np.mean(top1_conf) - np.mean(top1_correct)), 5
            ),
            "ece_10bin": round(raw_ece, 5),
            "brier_score": round(brier, 5),
            "nll": round(raw_nll, 5),
            "optimal_temperature": round(best_t, 4),
            "post_temp_nll": round(post_temp_nll, 5),
            "post_temp_ece_10bin": round(post_temp_ece, 5),
        }

    # 1. Calibration + post-hoc temperature scaling T* (full split)
    calibration: Dict[str, float] = _compute_calibration_block(
        valid_scores, valid_pos
    )

    # 2. Causal-Mask Slot Bias across candidate positions 'A'..'T'
    all_pred_top1 = np.argmax(scores, axis=-1)
    pred_counts = np.bincount(all_pred_top1, minlength=n_cands).astype(np.float64)
    pred_rates = pred_counts / max(1.0, float(np.sum(pred_counts)))
    nonzero_rates = pred_rates[pred_rates > 0]
    slot_entropy = float(-np.sum(nonzero_rates * np.log(nonzero_rates)))
    max_entropy = float(np.log(max(2, n_cands)))

    half = n_cands // 2
    first_half_pred_rate = float(np.sum(pred_rates[:half]))
    second_half_pred_rate = float(np.sum(pred_rates[half:]))

    first_half_acc = 0.0
    second_half_acc = 0.0
    if n_valid > 0:
        valid_pred = np.argmax(valid_scores, axis=-1)
        valid_correct = (valid_pred == valid_pos).astype(np.float64)
        fh_mask = valid_pos < half
        sh_mask = valid_pos >= half
        if np.any(fh_mask):
            first_half_acc = float(np.mean(valid_correct[fh_mask]))
        if np.any(sh_mask):
            second_half_acc = float(np.mean(valid_correct[sh_mask]))

    expected_count = n_preds / float(n_cands)
    chi2_uniform = float(
        np.sum(((pred_counts - expected_count) ** 2) / max(1e-12, expected_count))
    )

    causal_slot_bias: Dict[str, object] = {
        "slot_pred_entropy": round(slot_entropy, 5),
        "slot_pred_entropy_ratio": round(slot_entropy / max(1e-12, max_entropy), 5),
        "slot_max_minus_min_rate": round(
            float(np.max(pred_rates) - np.min(pred_rates)), 5
        ),
        "first_half_pred_rate": round(first_half_pred_rate, 5),
        "second_half_pred_rate": round(second_half_pred_rate, 5),
        "second_minus_first_half_pred_rate": round(
            second_half_pred_rate - first_half_pred_rate, 5
        ),
        "first_half_top1_acc": round(first_half_acc, 5),
        "second_half_top1_acc": round(second_half_acc, 5),
        "second_minus_first_half_top1_acc": round(
            second_half_acc - first_half_acc, 5
        ),
        "slot_chi2_uniform": round(chi2_uniform, 4),
        "slot_pred_rates": {
            candidate_labels[i]: round(float(pred_rates[i]), 4)
            for i in range(n_cands)
        },
    }

    result: Dict[str, object] = {
        "calibration": calibration,
        "causal_slot_bias": causal_slot_bias,
    }

    s2_arr: Optional[np.ndarray] = None
    if stage2_candidate_scores is not None:
        s2_cand = np.asarray(stage2_candidate_scores, dtype=np.float64)[:n_preds]
        if s2_cand.shape == scores.shape:
            s2_arr = s2_cand

    # 3. Stage-2 Reranker Lift, Reordering Dynamics, Bootstrap CIs & History-Length Stratification
    if s2_arr is not None:
        reranker_m = compute_composite_reranker_metrics(
            candidate_scores=scores,
            qrels_dict=qrels_dict,
            query_tiers=query_tiers,
            top_k=top_k,
            candidate_labels=candidate_labels,
            tier_weights=tier_weights,
        )
        stage2_m = compute_composite_reranker_metrics(
            candidate_scores=s2_arr,
            qrels_dict=qrels_dict,
            query_tiers=query_tiers,
            top_k=top_k,
            candidate_labels=candidate_labels,
            tier_weights=tier_weights,
        )
        lift_keys = [
            f"balanced_ndcg@{top_k}",
            f"composite_ndcg@{top_k}",
            f"ndcg@{top_k}",
            f"mrr@{top_k}",
            f"recall@{top_k}",
            "precision@1",
            f"ndcg_head@{top_k}",
            f"ndcg_torso@{top_k}",
            f"ndcg_tail@{top_k}",
        ]
        result["stage2_baseline"] = {
            k: round(float(stage2_m[k]), 5) for k in lift_keys if k in stage2_m
        }
        result["lift_vs_stage2"] = {
            k: round(float(reranker_m[k] - stage2_m[k]), 5)
            for k in lift_keys
            if k in reranker_m and k in stage2_m
        }

        # Natural Stage-2 top-(M-1) hits vs bottom-slot (s2_rank == M, likely injected misses)
        if n_valid > 0 and n_cands > 1:
            valid_s2 = s2_arr[valid_mask]
            row_ar = np.arange(n_valid)
            s2_pos_score = valid_s2[row_ar, valid_pos]
            rr_pos_score = valid_scores[row_ar, valid_pos]
            s2_ranks = (valid_s2 > s2_pos_score[:, None]).sum(axis=1) + 1
            rr_ranks = (valid_scores > rr_pos_score[:, None]).sum(axis=1) + 1

            s2_ndcg_arr = np.where(s2_ranks <= top_k, 1.0 / np.log2(s2_ranks + 1.0), 0.0)
            rr_ndcg_arr = np.where(rr_ranks <= top_k, 1.0 / np.log2(rr_ranks + 1.0), 0.0)
            s2_recall_arr = (s2_ranks <= top_k).astype(np.float64)
            rr_recall_arr = (rr_ranks <= top_k).astype(np.float64)
            s2_mrr_arr = np.where(s2_ranks <= top_k, 1.0 / s2_ranks.astype(np.float64), 0.0)
            rr_mrr_arr = np.where(rr_ranks <= top_k, 1.0 / rr_ranks.astype(np.float64), 0.0)
            s2_p1_arr = (s2_ranks == 1).astype(np.float64)
            rr_p1_arr = (rr_ranks == 1).astype(np.float64)

            if isinstance(query_tiers, dict):
                all_tiers_arr = np.asarray(
                    [int(query_tiers.get(f"q_{idx}", 0)) for idx in range(n_preds)],
                    dtype=np.int64,
                )
            else:
                raw_t = np.asarray(query_tiers, dtype=np.int64).reshape(-1)
                all_tiers_arr = np.asarray(
                    [int(raw_t[idx]) if idx < raw_t.size else 0 for idx in range(n_preds)],
                    dtype=np.int64,
                )
            valid_tiers = all_tiers_arr[valid_mask]

            def _slice_stats(mask: np.ndarray) -> Dict[str, float]:
                n_m = int(np.sum(mask))
                if n_m == 0:
                    return {
                        "n": 0,
                        f"s2_ndcg@{top_k}": 0.0,
                        f"rr_ndcg@{top_k}": 0.0,
                        f"delta_ndcg@{top_k}": 0.0,
                        f"s2_recall@{top_k}": 0.0,
                        f"rr_recall@{top_k}": 0.0,
                        f"delta_recall@{top_k}": 0.0,
                        f"s2_mrr@{top_k}": 0.0,
                        f"rr_mrr@{top_k}": 0.0,
                        f"delta_mrr@{top_k}": 0.0,
                        "s2_p1": 0.0,
                        "rr_p1": 0.0,
                        "delta_p1": 0.0,
                        "win_rate": 0.0,
                        "loss_rate": 0.0,
                        "net_win_rate": 0.0,
                    }
                s2_n = float(np.mean(s2_ndcg_arr[mask]))
                rr_n = float(np.mean(rr_ndcg_arr[mask]))
                s2_rec = float(np.mean(s2_recall_arr[mask]))
                rr_rec = float(np.mean(rr_recall_arr[mask]))
                s2_mrr = float(np.mean(s2_mrr_arr[mask]))
                rr_mrr = float(np.mean(rr_mrr_arr[mask]))
                s2_p1 = float(np.mean(s2_p1_arr[mask]))
                rr_p1 = float(np.mean(rr_p1_arr[mask]))
                w_rate = float(np.mean(rr_ranks[mask] < s2_ranks[mask]))
                l_rate = float(np.mean(rr_ranks[mask] > s2_ranks[mask]))
                return {
                    "n": n_m,
                    f"s2_ndcg@{top_k}": round(s2_n, 5),
                    f"rr_ndcg@{top_k}": round(rr_n, 5),
                    f"delta_ndcg@{top_k}": round(rr_n - s2_n, 5),
                    f"s2_recall@{top_k}": round(s2_rec, 5),
                    f"rr_recall@{top_k}": round(rr_rec, 5),
                    f"delta_recall@{top_k}": round(rr_rec - s2_rec, 5),
                    f"s2_mrr@{top_k}": round(s2_mrr, 5),
                    f"rr_mrr@{top_k}": round(rr_mrr, 5),
                    f"delta_mrr@{top_k}": round(rr_mrr - s2_mrr, 5),
                    "s2_p1": round(s2_p1, 5),
                    "rr_p1": round(rr_p1, 5),
                    "delta_p1": round(rr_p1 - s2_p1, 5),
                    "win_rate": round(w_rate, 5),
                    "loss_rate": round(l_rate, 5),
                    "net_win_rate": round(w_rate - l_rate, 5),
                }

            nat_mask = s2_ranks <= (n_cands - 1)
            bot_mask = s2_ranks == n_cands
            result["natural_vs_injected_breakdown"] = {
                "all_rows": _slice_stats(np.ones(n_valid, dtype=bool)),
                "natural_top_m_minus_1": _slice_stats(nat_mask),
                "natural_head": _slice_stats(nat_mask & (valid_tiers == 0)),
                "natural_torso": _slice_stats(nat_mask & (valid_tiers == 1)),
                "natural_tail": _slice_stats(nat_mask & (valid_tiers == 2)),
                "bottom_slot_rank_m": _slice_stats(bot_mask),
                "bottom_head": _slice_stats(bot_mask & (valid_tiers == 0)),
                "bottom_torso": _slice_stats(bot_mask & (valid_tiers == 1)),
                "bottom_tail": _slice_stats(bot_mask & (valid_tiers == 2)),
            }

            if np.any(nat_mask):
                result["calibration_natural_top_m_minus_1"] = (
                    _compute_calibration_block(
                        valid_scores[nat_mask], valid_pos[nat_mask]
                    )
                )

            # Query-level reordering dynamics (full split & natural top-(M-1))
            reord_all = _compute_reordering_dynamics(
                valid_scores, valid_s2, valid_pos, top_k=top_k
            )
            reord_nat = (
                _compute_reordering_dynamics(
                    valid_scores[nat_mask],
                    valid_s2[nat_mask],
                    valid_pos[nat_mask],
                    top_k=top_k,
                )
                if np.any(nat_mask)
                else {}
            )
            result["reordering_vs_stage2"] = {
                "all_rows": reord_all,
                "natural_top_m_minus_1": reord_nat,
            }

            # Paired Bootstrap 95% CIs on ΔNDCG@K and ΔP@1
            boot_slices: Dict[str, np.ndarray] = {
                "all_rows": np.ones(n_valid, dtype=bool),
                "natural_top_m_minus_1": nat_mask,
                "natural_head": nat_mask & (valid_tiers == 0),
                "natural_torso": nat_mask & (valid_tiers == 1),
                "natural_tail": nat_mask & (valid_tiers == 2),
            }
            bootstrap_ci: Dict[str, Any] = {}
            for offset_i, (s_name, s_mask) in enumerate(boot_slices.items()):
                bootstrap_ci[s_name] = {
                    f"delta_ndcg@{top_k}": _paired_bootstrap_ci(
                        rr_ndcg_arr[s_mask],
                        s2_ndcg_arr[s_mask],
                        n_bootstrap=n_bootstrap,
                        seed=bootstrap_seed + offset_i * 17,
                    ),
                    "delta_p1": _paired_bootstrap_ci(
                        rr_p1_arr[s_mask],
                        s2_p1_arr[s_mask],
                        n_bootstrap=n_bootstrap,
                        seed=bootstrap_seed + offset_i * 17 + 1,
                    ),
                }
            result["bootstrap_ci_vs_stage2"] = bootstrap_ci

            # Watch-history-length stratification on natural top-(M-1) queries
            if history_lengths is not None and len(history_lengths) >= n_preds:
                h_arr = np.asarray(history_lengths[:n_preds], dtype=np.int64)[valid_mask]
                hist_buckets = [
                    ("1-3", (h_arr >= 1) & (h_arr <= 3)),
                    ("4-7", (h_arr >= 4) & (h_arr <= 7)),
                    ("8-10", (h_arr >= 8) & (h_arr <= 10)),
                ]
                if np.any(h_arr > 10):
                    hist_buckets.append(("11+", h_arr > 10))
                if np.any(h_arr <= 0):
                    hist_buckets.insert(0, ("0", h_arr <= 0))
                result["history_length_breakdown"] = {
                    b_label: _slice_stats(nat_mask & b_mask)
                    for b_label, b_mask in hist_buckets
                }

    # 4. Beyond-accuracy catalog & diversity guardrails
    if candidate_embs is not None or candidate_items is not None:
        cat_div = _compute_catalog_and_diversity(
            rr_scores=scores,
            s2_scores=s2_arr,
            top_k=top_k,
            candidate_embs=candidate_embs,
            candidate_items=candidate_items,
        )
        if cat_div:
            result["catalog_and_diversity"] = cat_div

    return result
