import math
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from trl import SFTTrainer

from movie_lens_reranker.Callbacks import LayerDiagnosticsCallback


class RankerEmbeddingProjector(nn.Module):
    """
    Projects Stage-2 ranker embeddings into the LLM hidden dimension with LayerNorm
    and a learnable L2-norm scale initialized to match Qwen's native token embedding norm (~0.5).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        init_scale: float = 0.5,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.linear = nn.Linear(self.in_features, self.out_features)
        self.norm = nn.LayerNorm(self.out_features)
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))
        self._inv_sqrt_d = 1.0 / math.sqrt(max(1, self.out_features))

    @property
    def weight(self) -> nn.Parameter:
        """Exposes inner linear weight for gradient hooks and LayerDiagnosticsCallback."""
        return self.linear.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # LayerNorm output has L2 norm ~ sqrt(out_features); dividing by sqrt(out_features)
        # makes |self.scale| directly equal the projected vector L2 norm (~0.5 at init).
        return self.norm(self.linear(x)) * (self.scale * self._inv_sqrt_d)


class ListwiseSFTTrainer(SFTTrainer):
    """
    Custom SFTTrainer that:
      1. Injects normalized Stage-2 ranker embeddings into `<|vision_pad|>` token positions
         with optional tuneable modality dropout (`emb_dropout_prob`) to encourage text usage
      2. Aligns training with `composite_ndcg@K` via a Listwise Candidate Focal +
         Tier-Weighted (IPW) softmax loss at `pred_pos`
      3. Supports Option A Cross-Stage Score Distillation (`distill_alpha > 0`) using
         z-score normalized Stage-2 `candidate_scores` via temperature-scaled KL divergence.
    """

    # compute_loss() returns a per-microbatch mean; let Trainer scale by grad_accum
    loss_is_scaled_for_ga = False

    def __init__(
        self,
        *args,
        include_ranker_embeddings: bool = True,
        ranker_emb_dim: int = 24,
        emb_token_id: Optional[int] = None,
        candidate_token_ids: Optional[List[int]] = None,
        tier_loss_weights: Tuple[float, float, float] = (0.333, 0.333, 0.333),
        focal_gamma: float = 2.0,
        listwise_loss_alpha: float = 0.5,
        distill_alpha: float = 0.15,
        distill_temperature: float = 2.0,
        eval_top_k: int = 5,
        eval_tier_weights: Tuple[float, float, float] = (0.28, 0.34, 0.38),
        emb_dropout_prob: float = 0.0,
        projector_init_scale: float = 0.5,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # Override Trainer's forward-signature inference right after super().__init__
        self.model_accepts_loss_kwargs = False
        self.loss_is_scaled_for_ga = False

        self.include_ranker_embeddings = include_ranker_embeddings
        self.ranker_emb_dim = ranker_emb_dim
        self.emb_token_id = emb_token_id
        self.candidate_token_ids = candidate_token_ids
        self.tier_loss_weights = tier_loss_weights
        self.focal_gamma = float(focal_gamma)
        self.listwise_loss_alpha = float(listwise_loss_alpha)
        self.distill_alpha = float(distill_alpha)
        self.distill_temperature = float(distill_temperature)
        self.eval_top_k = int(eval_top_k)
        self.eval_tier_weights = eval_tier_weights
        self.emb_dropout_prob = min(1.0, max(0.0, float(emb_dropout_prob)))
        self.projector_init_scale = float(projector_init_scale)

        self._current_ranker_embs: Optional[torch.Tensor] = None
        self._current_input_ids: Optional[torch.Tensor] = None
        self._embed_hook_handle = None
        self._projector_init_weight: Optional[torch.Tensor] = None
        self._last_proj_emb_norm: Optional[float] = None
        self._last_text_emb_norm: Optional[float] = None
        self._reset_train_diagnostics_accum()

        # Wrap the data collator so `ranker_embs`, `pos_tier`, and `candidate_scores` survive collation
        orig_collator = self.data_collator

        def _collator_with_extras(features: List[Dict[str, Any]]) -> Dict[str, Any]:
            ranker_embs_list = [
                f.get("ranker_embs") for f in features if "ranker_embs" in f
            ]
            pos_tier_list = [f.get("pos_tier") for f in features if "pos_tier" in f]
            cand_scores_list = [
                f.get("candidate_scores") for f in features if "candidate_scores" in f
            ]

            stripped_features = [
                {
                    k: v
                    for k, v in f.items()
                    if k
                    not in (
                        "ranker_embs",
                        "pos_tier",
                        "candidate_scores",
                        "movie_id",
                        "label_rels_list",
                    )
                }
                for f in features
            ]
            batch = orig_collator(stripped_features)

            if self.include_ranker_embeddings and len(ranker_embs_list) == len(
                features
            ):
                batch["ranker_embs"] = torch.tensor(
                    ranker_embs_list, dtype=torch.float32
                )
            if len(pos_tier_list) == len(features):
                batch["pos_tier"] = torch.tensor(pos_tier_list, dtype=torch.long)
            if len(cand_scores_list) == len(features):
                batch["candidate_scores"] = torch.tensor(
                    cand_scores_list, dtype=torch.float32
                )

            return batch

        # The collator strips out the non-text columns and puts them in a batch dictionary
        self.data_collator = _collator_with_extras

        if self.include_ranker_embeddings:
            self._init_projector_and_hook()

        # Keep all trainable parameters (LoRA adapters + projector) in float32 when not
        # using bf16, since Qwen2.5 defaults to bfloat16 which GradScaler cannot unscale on T4.
        if not self.args.bf16:
            for param in self._unwrap_model(self.model).parameters():
                if param.requires_grad and param.dtype == torch.bfloat16:
                    param.data = param.data.to(torch.float32)

        diag_cb = LayerDiagnosticsCallback(self)
        self.callback_handler.callbacks.insert(0, diag_cb)

    def create_accelerator_and_postprocess(self):
        super().create_accelerator_and_postprocess()
        if self.args.fp16 and self.accelerator.scaler is not None:
            # Start well below float16's 65504 ceiling so initial backward gradients on T4
            # do not overflow on steps 1-2 before GradScaler backs off.
            self.accelerator.scaler._init_scale = 512.0
            if getattr(self.accelerator.scaler, "_scale", None) is not None:
                self.accelerator.scaler._scale.fill_(512.0)

    def _unwrap_model(self, model: Optional[nn.Module] = None) -> nn.Module:
        """Unwraps DDP / Accelerate model wrappers (called by both Trainer and export.py)."""
        target = model if model is not None else self.model
        if hasattr(self, "accelerator") and self.accelerator is not None:
            return self.accelerator.unwrap_model(target)
        while hasattr(target, "module"):
            target = target.module
        return target

    _unwrap_base_model = _unwrap_model

    def _init_projector_and_hook(self):
        unwrapped = self._unwrap_model(self.model)
        hidden_size = unwrapped.config.hidden_size
        device = next(unwrapped.parameters()).device

        projector = RankerEmbeddingProjector(
            self.ranker_emb_dim,
            hidden_size,
            init_scale=self.projector_init_scale,
        ).to(device=device, dtype=torch.float32)

        # Snapshot initial linear weights on CPU to measure ||W_t - W_0||_F (delta norm)
        self._projector_init_weight = projector.weight.detach().float().cpu().clone()

        def _record_projector_grad_norm(grad: torch.Tensor):
            if grad is not None:
                grad_norm = grad.detach().float().norm().item()
                if (
                    self.args.fp16
                    and hasattr(self, "accelerator")
                    and self.accelerator is not None
                    and self.accelerator.scaler is not None
                ):
                    scale = float(self.accelerator.scaler.get_scale())
                    if scale > 0.0:
                        grad_norm /= scale
                self._diag_accum["proj_grad_norm_sum"] += grad_norm
                self._diag_accum["proj_grad_steps"] += 1.0
            return None

        projector.weight.register_hook(_record_projector_grad_norm)

        # Register on the model BEFORE DDP wrapping so DDP synchronizes projector gradients
        unwrapped.ranker_emb_projector = projector
        self.ranker_emb_projector = projector

        embed_tokens = unwrapped.get_input_embeddings()

        def _inject_ranker_embs_hook(module, hook_inputs, output):
            if (
                not self.include_ranker_embeddings
                or self._current_ranker_embs is None
                or self._current_input_ids is None
                or self.emb_token_id is None
            ):
                return output

            input_ids = self._current_input_ids
            ranker_embs = self._current_ranker_embs.to(
                device=output.device, dtype=torch.float32
            )
            proj_module = getattr(
                self._unwrap_model(self.model),
                "ranker_emb_projector",
                self.ranker_emb_projector,
            )
            # Keep RankerEmbeddingProjector Linear + LayerNorm strictly in FP32 even
            # inside outer FP16 autocast regions to prevent T4 FP16 overflow.
            with torch.amp.autocast(
                device_type=output.device.type, enabled=False
            ):
                proj_embs = proj_module(ranker_embs)
            proj_embs = proj_embs.to(dtype=output.dtype)

            mask = input_ids == self.emb_token_id
            batch_size, n_slots, _ = proj_embs.shape
            out_cloned = output.clone()

            if self.model.training:
                # Measure pre-dropout norm so emb_norm_ratio reflects true projector scale
                with torch.no_grad():
                    self._last_proj_emb_norm = float(
                        proj_embs.detach().float().norm(dim=-1).mean().item()
                    )
                    text_mask = ~mask[: out_cloned.size(0)]
                    if text_mask.any():
                        self._last_text_emb_norm = float(
                            output.detach()
                            .float()[text_mask]
                            .norm(dim=-1)
                            .mean()
                            .item()
                        )
                    else:
                        self._last_text_emb_norm = float(
                            output.detach().float().norm(dim=-1).mean().item()
                        )

                # Per-query modality dropout: multiply by keep_mask (never skip proj_module)
                # so DDP with find_unused_parameters=False always sees projector gradients.
                if self.emb_dropout_prob > 0.0:
                    keep_mask = (
                        torch.rand((batch_size, 1, 1), device=proj_embs.device)
                        >= self.emb_dropout_prob
                    ).to(dtype=proj_embs.dtype)
                    proj_embs = proj_embs * keep_mask

            for b in range(min(batch_size, out_cloned.size(0))):
                positions = torch.nonzero(mask[b], as_tuple=False).squeeze(-1)
                n_match = min(positions.numel(), n_slots)
                if n_match > 0:
                    out_cloned[b, positions[:n_match]] = proj_embs[b, :n_match]

            return out_cloned

        self._embed_hook_handle = embed_tokens.register_forward_hook(
            _inject_ranker_embs_hook
        )

    def compute_loss(
        self,
        model: nn.Module,
        inputs: Dict[str, Union[torch.Tensor, Any]],
        return_outputs: bool = False,
        num_items_in_batch: Optional[torch.Tensor] = None,
    ):
        ranker_embs = inputs.pop("ranker_embs", None)
        pos_tier = inputs.pop("pos_tier", None)
        candidate_scores = inputs.pop("candidate_scores", None)

        if self.include_ranker_embeddings and ranker_embs is not None:
            self._current_ranker_embs = ranker_embs
            self._current_input_ids = inputs.get("input_ids")
        else:
            self._current_ranker_embs = None
            self._current_input_ids = None

        try:
            outputs = model(**inputs)
        finally:
            self._current_ranker_embs = None
            self._current_input_ids = None

        base_sft_loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]
        labels = inputs.get("labels")
        logits = outputs["logits"] if isinstance(outputs, dict) else outputs[1]

        if (
            labels is not None
            and logits is not None
            and self.candidate_token_ids is not None
            and len(self.candidate_token_ids) > 0
            and (self.listwise_loss_alpha > 0.0 or self.distill_alpha > 0.0)
        ):
            valid_mask = labels != -100
            has_target = valid_mask.any(dim=-1)
            if has_target.any():
                first_target_idx = valid_mask.int().argmax(dim=-1)
                pred_pos = (first_target_idx - 1).clamp(min=0)
                batch_indices = torch.arange(logits.size(0), device=logits.device)

                cand_token_tensor = torch.tensor(
                    self.candidate_token_ids,
                    device=logits.device,
                    dtype=torch.long,
                )
                first_step_cand_logits = logits[batch_indices, pred_pos][
                    :, cand_token_tensor
                ].float()

                target_token_ids = labels[batch_indices, first_target_idx]
                match_matrix = (
                    target_token_ids.unsqueeze(-1) == cand_token_tensor.unsqueeze(0)
                )
                valid_cand_row = has_target & match_matrix.any(dim=-1)

                if valid_cand_row.any():
                    target_cand_idx = match_matrix.int().argmax(dim=-1)
                    log_probs = F.log_softmax(first_step_cand_logits, dim=-1)
                    pos_log_probs = log_probs[batch_indices, target_cand_idx]
                    pos_probs = pos_log_probs.exp().clamp(min=1e-6, max=1.0 - 1e-6)

                    # Focal modulation: (1 - p_pos)^gamma
                    focal_factor = (1.0 - pos_probs) ** self.focal_gamma
                    per_sample_ce = -pos_log_probs * focal_factor

                    # Popularity tier IPW weighting (0=head, 1=torso, 2=tail)
                    if pos_tier is not None:
                        tier_w_tensor = torch.tensor(
                            self.tier_loss_weights,
                            device=logits.device,
                            dtype=torch.float32,
                        )
                        clamped_tiers = pos_tier.to(device=logits.device).clamp(
                            min=0, max=len(self.tier_loss_weights) - 1
                        )
                        sample_tier_weights = tier_w_tensor[clamped_tiers]
                        per_sample_ce = per_sample_ce * sample_tier_weights

                    listwise_focal_loss = per_sample_ce[valid_cand_row].mean()

                    # Option A: Cross-Stage Score Distillation from Stage-2 candidate_scores
                    kd_loss = torch.tensor(
                        0.0, device=logits.device, dtype=torch.float32
                    )
                    effective_distill_alpha = 0.0
                    if candidate_scores is not None and self.distill_alpha > 0.0:
                        scores_f = candidate_scores.to(
                            device=logits.device, dtype=torch.float32
                        )[valid_cand_row]
                        # Row-wise z-score normalization ensures invariant scale across queries
                        mean_s = scores_f.mean(dim=-1, keepdim=True)
                        std_s = scores_f.std(dim=-1, keepdim=True).clamp(min=1e-6)
                        norm_scores = (scores_f - mean_s) / std_s

                        tau = max(1e-3, self.distill_temperature)
                        teacher_probs = F.softmax(norm_scores / tau, dim=-1)
                        student_log_probs = F.log_softmax(
                            first_step_cand_logits[valid_cand_row] / tau, dim=-1
                        )
                        kd_loss = F.kl_div(
                            student_log_probs, teacher_probs, reduction="batchmean"
                        ) * (tau ** 2)
                        effective_distill_alpha = self.distill_alpha

                    supervised_weight = max(
                        0.0, 1.0 - self.listwise_loss_alpha - effective_distill_alpha
                    )
                    total_loss = (
                        supervised_weight * base_sft_loss.float()
                        + self.listwise_loss_alpha * listwise_focal_loss.float()
                        + effective_distill_alpha * kd_loss.float()
                    )

                    if model.training:
                        with torch.no_grad():
                            valid_logits = first_step_cand_logits[valid_cand_row]
                            valid_targets = target_cand_idx[valid_cand_row]
                            valid_log_probs = log_probs[valid_cand_row]
                            n_valid = int(valid_logits.size(0))

                            probs = valid_log_probs.exp()
                            entropy_sum = (
                                -(probs * valid_log_probs).sum(dim=-1).sum().item()
                            )
                            std_sum = valid_logits.std(dim=-1).sum().item()
                            top1_sum = probs.max(dim=-1).values.sum().item()

                            # Exact per-sample NDCG@K, MRR@K, Recall@K, Precision@{1,K}
                            target_scores = valid_logits.gather(
                                1, valid_targets.unsqueeze(1)
                            )
                            ranks = (valid_logits > target_scores).sum(dim=-1) + 1
                            in_top_k = (ranks <= self.eval_top_k).float()
                            in_top_1 = (ranks == 1).float()
                            sample_ndcg = in_top_k / torch.log2(ranks.float() + 1.0)
                            sample_mrr = in_top_k / ranks.float()

                            self._diag_accum["n_samples"] += n_valid
                            self._diag_accum["n_steps"] += 1
                            self._diag_accum["ndcg_sum"] += sample_ndcg.sum().item()
                            self._diag_accum["mrr_sum"] += sample_mrr.sum().item()
                            self._diag_accum["recall_sum"] += in_top_k.sum().item()
                            self._diag_accum["prec1_sum"] += in_top_1.sum().item()
                            self._diag_accum["entropy_sum"] += entropy_sum
                            self._diag_accum["std_sum"] += std_sum
                            self._diag_accum["top1_sum"] += top1_sum
                            self._diag_accum["loss_sft_sum"] += (
                                base_sft_loss.detach().float().item()
                            )
                            self._diag_accum["loss_lw_sum"] += (
                                listwise_focal_loss.detach().float().item()
                            )
                            self._diag_accum["loss_kd_sum"] += (
                                kd_loss.detach().float().item()
                            )
                            if (
                                self._last_proj_emb_norm is not None
                                and self._last_text_emb_norm is not None
                            ):
                                self._diag_accum["proj_emb_norm_sum"] += (
                                    self._last_proj_emb_norm
                                )
                                self._diag_accum["text_emb_norm_sum"] += (
                                    self._last_text_emb_norm
                                )
                                self._diag_accum["emb_norm_steps"] += 1.0
                            self._last_proj_emb_norm = None
                            self._last_text_emb_norm = None

                            if pos_tier is not None:
                                valid_tiers = pos_tier.to(device=logits.device)[
                                    valid_cand_row
                                ]
                                for t_id in (0, 1, 2):
                                    t_mask = valid_tiers == t_id
                                    t_cnt = int(t_mask.sum().item())
                                    if t_cnt > 0:
                                        self._diag_accum[f"tier_{t_id}_cnt"] += t_cnt
                                        self._diag_accum[
                                            f"tier_{t_id}_ndcg_sum"
                                        ] += sample_ndcg[t_mask].sum().item()
                                        self._diag_accum[
                                            f"tier_{t_id}_recall_sum"
                                        ] += in_top_k[t_mask].sum().item()

                    if isinstance(outputs, dict):
                        outputs["loss"] = total_loss

                    return (total_loss, outputs) if return_outputs else total_loss

        return (base_sft_loss, outputs) if return_outputs else base_sft_loss

    def _reset_train_diagnostics_accum(self):
        self._diag_accum: Dict[str, float] = {
            "n_samples": 0.0,
            "n_steps": 0.0,
            "ndcg_sum": 0.0,
            "mrr_sum": 0.0,
            "recall_sum": 0.0,
            "prec1_sum": 0.0,
            "entropy_sum": 0.0,
            "std_sum": 0.0,
            "top1_sum": 0.0,
            "loss_sft_sum": 0.0,
            "loss_lw_sum": 0.0,
            "loss_kd_sum": 0.0,
            "proj_grad_norm_sum": 0.0,
            "proj_grad_steps": 0.0,
            "proj_emb_norm_sum": 0.0,
            "text_emb_norm_sum": 0.0,
            "emb_norm_steps": 0.0,
            "tier_0_cnt": 0.0,
            "tier_0_ndcg_sum": 0.0,
            "tier_0_recall_sum": 0.0,
            "tier_1_cnt": 0.0,
            "tier_1_ndcg_sum": 0.0,
            "tier_1_recall_sum": 0.0,
            "tier_2_cnt": 0.0,
            "tier_2_ndcg_sum": 0.0,
            "tier_2_recall_sum": 0.0,
        }

    def pop_epoch_train_diagnostics(self) -> Dict[str, float]:
        """Returns window-averaged `train_*` metrics matching `eval_*` keys plus projector diagnostics."""
        acc = self._diag_accum
        n_samples = max(1.0, acc["n_samples"])
        n_steps = max(1.0, acc["n_steps"])
        k = self.eval_top_k

        tier_ndcgs: Dict[int, float] = {}
        tier_recalls: Dict[int, float] = {}
        weighted_sum = 0.0
        active_w_sum = 0.0
        for t_id in (0, 1, 2):
            cnt = acc[f"tier_{t_id}_cnt"]
            w = float(self.eval_tier_weights[t_id])
            if cnt > 0:
                val = acc[f"tier_{t_id}_ndcg_sum"] / cnt
                tier_ndcgs[t_id] = val
                tier_recalls[t_id] = acc[f"tier_{t_id}_recall_sum"] / cnt
                weighted_sum += w * val
                active_w_sum += w
            else:
                tier_ndcgs[t_id] = 0.0
                tier_recalls[t_id] = 0.0

        overall_ndcg = acc["ndcg_sum"] / n_samples
        overall_recall = acc["recall_sum"] / n_samples
        total_w = float(sum(self.eval_tier_weights))
        if active_w_sum > 0.0:
            composite_ndcg = weighted_sum * (total_w / active_w_sum)
        else:
            composite_ndcg = overall_ndcg * total_w

        res: Dict[str, float] = {
            f"train_composite_ndcg@{k}": round(composite_ndcg, 5),
            f"train_ndcg@{k}": round(overall_ndcg, 5),
            f"train_mrr@{k}": round(acc["mrr_sum"] / n_samples, 5),
            f"train_recall@{k}": round(overall_recall, 5),
            f"train_precision@{k}": round(overall_recall / float(k), 5),
            "train_precision@1": round(acc["prec1_sum"] / n_samples, 5),
            f"train_ndcg_head@{k}": round(tier_ndcgs[0], 5),
            f"train_ndcg_torso@{k}": round(tier_ndcgs[1], 5),
            f"train_ndcg_tail@{k}": round(tier_ndcgs[2], 5),
            f"train_recall_head@{k}": round(tier_recalls[0], 5),
            f"train_recall_torso@{k}": round(tier_recalls[1], 5),
            f"train_recall_tail@{k}": round(tier_recalls[2], 5),
            "train_cand_logit_entropy": round(acc["entropy_sum"] / n_samples, 5),
            "train_cand_logit_std": round(acc["std_sum"] / n_samples, 5),
            "train_cand_top1_prob": round(acc["top1_sum"] / n_samples, 5),
            "loss_sft_raw": round(acc["loss_sft_sum"] / n_steps, 5),
            "loss_listwise_raw": round(acc["loss_lw_sum"] / n_steps, 5),
            "loss_distill_raw": round(acc["loss_kd_sum"] / n_steps, 5),
        }

        if self.include_ranker_embeddings and hasattr(self, "ranker_emb_projector"):
            proj_module = getattr(
                self._unwrap_model(self.model),
                "ranker_emb_projector",
                self.ranker_emb_projector,
            )
            if self._projector_init_weight is not None:
                delta_norm = float(
                    (
                        proj_module.weight.detach().float().cpu()
                        - self._projector_init_weight
                    )
                    .norm()
                    .item()
                )
                res["projector_delta_norm"] = round(delta_norm, 5)
            if hasattr(proj_module, "scale"):
                res["projector_scale"] = round(
                    float(proj_module.scale.detach().float().item()), 5
                )
            if acc["proj_grad_steps"] > 0:
                res["projector_grad_norm"] = round(
                    acc["proj_grad_norm_sum"] / acc["proj_grad_steps"], 5
                )
            if acc["emb_norm_steps"] > 0:
                p_norm = acc["proj_emb_norm_sum"] / acc["emb_norm_steps"]
                t_norm = acc["text_emb_norm_sum"] / acc["emb_norm_steps"]
                res["projected_emb_norm"] = round(p_norm, 5)
                res["text_token_emb_norm"] = round(t_norm, 5)
                res["emb_norm_ratio"] = round(p_norm / max(1e-8, t_norm), 5)

        self._reset_train_diagnostics_accum()
        return res