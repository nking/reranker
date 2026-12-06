import math
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from trl import SFTTrainer

from movie_lens_reranker.Callbacks import LayerDiagnosticsCallback


class RankerEmbeddingProjector(nn.Module):
    """
    Interaction-aware Stage-2 GATv2 embedding projector + permutation-equivariant
    DeepSets collaborative scoring head + learnable per-slot letter-bias calibration:
      1. Builds user-candidate interaction features `[x_i, u, x_i * u, |x_i - u|, cos(u, x_i)]`
         through `fc1 -> SiLU` (`[B, 1 + K, hidden_dim]`) and projects them via
         `fc2 -> LayerNorm * scale` into Qwen's hidden dimension (~0.5 L2 norm at init).
      2. Scores candidates directly via a permutation-equivariant DeepSets head
         `collab_head([h_cand, h_cand - mean(h_cand)])` (zero-centered across the K slots),
         giving `fc1` direct gradients from Step 1 with zero positional or letter bias.
      3. Exposes a zero-centered learnable `slot_bias` (`[K]`) to cancel Qwen2.5's frozen
         `lm_head` static letter priors (`A`..`T`) without changing ONNX/Triton I/O signatures.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_dim: int = 256,
        num_candidates: int = 20,
        init_scale: float = 0.5,
        init_collab_scale: float = 0.0,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.hidden_dim = int(hidden_dim)
        self.num_candidates = int(num_candidates)
        interaction_dim = 4 * self.in_features + 1
        self.fc1 = nn.Linear(interaction_dim, self.hidden_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(self.hidden_dim, self.out_features)
        self.norm = nn.LayerNorm(self.out_features)
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))
        # Permutation-equivariant DeepSets scoring head over [h_cand, h_cand - slate_mean]
        self.collab_head = nn.Linear(2 * self.hidden_dim, 1, bias=False)
        nn.init.normal_(self.collab_head.weight, mean=0.0, std=1e-2)
        # Learnable per-slot calibration bias canceling frozen lm_head letter priors ('A'..'T')
        self.slot_bias = nn.Parameter(torch.zeros(self.num_candidates))
        self._inv_sqrt_d = 1.0 / math.sqrt(max(1, self.out_features))

    @property
    def weight(self) -> nn.Parameter:
        """Exposes output projection weight for gradient hooks, dtype checks, and LayerDiagnosticsCallback."""
        return self.fc2.weight

    def _encode_interactions(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1 + K, D] where slot 0 is the user embedding and slots 1..K are candidate embeddings
        u = x[:, 0:1, :]
        u_broad = u.expand_as(x)
        u_norm = torch.sqrt((u * u).sum(dim=-1, keepdim=True) + 1e-8)
        x_norm = torch.sqrt((x * x).sum(dim=-1, keepdim=True) + 1e-8)
        cos_sim = ((x / x_norm) * (u / u_norm)).sum(dim=-1, keepdim=True)
        feats = torch.cat(
            [x, u_broad, x * u_broad, torch.abs(x - u_broad), cos_sim], dim=-1
        )
        return self.act(self.fc1(feats))

    def _collab_from_hidden(self, h: torch.Tensor) -> torch.Tensor:
        h_cand = h[:, 1:, :]
        h_mean = h_cand.mean(dim=1, keepdim=True)
        h_ctx = torch.cat([h_cand, h_cand - h_mean], dim=-1)
        raw = self.collab_head(h_ctx).squeeze(-1)
        # Zero-centering makes the head softmax-shift-invariant and strictly 0.0 when x == 0
        return raw - raw.mean(dim=-1, keepdim=True)

    def compute_collab_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Computes permutation-equivariant, zero-centered collaborative logits `[B, K]`."""
        return self._collab_from_hidden(self._encode_interactions(x))

    def compute_slot_bias(self) -> torch.Tensor:
        """Returns zero-centered per-slot calibration bias `[K]`."""
        return self.slot_bias - self.slot_bias.mean()

    def forward_with_collab(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes projected embeddings `[B, 1+K, H_llm]` and collab logits `[B, K]` in one pass."""
        h = self._encode_interactions(x)
        proj = self.norm(self.fc2(h)) * (self.scale * self._inv_sqrt_d)
        collab = self._collab_from_hidden(h)
        return proj, collab

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self._encode_interactions(x)
        # LayerNorm output has L2 norm ~ sqrt(out_features); dividing by sqrt(out_features)
        # makes |self.scale| directly equal the projected vector L2 norm (~0.5 at init).
        return self.norm(self.fc2(h)) * (self.scale * self._inv_sqrt_d)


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
        tier_loss_weights: Tuple[float, float, float] = (1.00, 1.10, 1.25),
        focal_gamma: float = 0.0,
        listwise_loss_alpha: float = 0.60,
        llm_aux_alpha: float = 0.35,
        distill_alpha: float = 0.0,
        collab_distill_alpha: float = 0.20,
        distill_temperature: float = 1.0,
        slot_balance_alpha: float = 0.15,
        slot_balance_ema_beta: float = 0.02,
        eval_top_k: int = 5,
        eval_tier_weights: Tuple[float, float, float] = (0.28, 0.34, 0.38),
        emb_dropout_prob: float = 0.0,
        projector_init_scale: float = 0.5,
        collab_init_scale: float = 0.0,
        projector_lr_mult: float = 5.0,
        slot_bias_lr_mult: float = 30.0,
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
        self.llm_aux_alpha = float(llm_aux_alpha)
        self.distill_alpha = float(distill_alpha)
        self.collab_distill_alpha = float(collab_distill_alpha)
        self.distill_temperature = float(distill_temperature)
        self.slot_balance_alpha = float(slot_balance_alpha)
        self.slot_balance_ema_beta = min(0.5, max(1e-3, float(slot_balance_ema_beta)))
        self.eval_top_k = int(eval_top_k)
        self.eval_tier_weights = eval_tier_weights
        self.emb_dropout_prob = min(1.0, max(0.0, float(emb_dropout_prob)))
        self.projector_init_scale = float(projector_init_scale)
        self.collab_init_scale = float(collab_init_scale)
        self.projector_lr_mult = float(projector_lr_mult)
        self.slot_bias_lr_mult = float(slot_bias_lr_mult)

        self._current_ranker_embs: Optional[torch.Tensor] = None
        self._current_input_ids: Optional[torch.Tensor] = None
        self._current_emb_keep_mask: Optional[torch.Tensor] = None
        self._embed_hook_handle = None
        self._projector_init_weight: Optional[torch.Tensor] = None
        self._last_proj_emb_norm: Optional[float] = None
        self._last_text_emb_norm: Optional[float] = None
        n_cands_init = len(candidate_token_ids) if candidate_token_ids else 20
        self._running_slot_probs: torch.Tensor = torch.full(
            (n_cands_init,), 1.0 / float(max(1, n_cands_init)), dtype=torch.float32
        )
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

    def create_optimizer(self):
        """Gives `ranker_emb_projector` (`projector_lr_mult * lr`) and `slot_bias` (`slot_bias_lr_mult * lr`, 0 decay) dedicated LRs."""
        if self.optimizer is not None:
            return self.optimizer
        if (
            not self.include_ranker_embeddings
            or (
                abs(self.projector_lr_mult - 1.0) < 1e-6
                and abs(self.slot_bias_lr_mult - 1.0) < 1e-6
            )
        ):
            return super().create_optimizer()

        opt_model = self.model
        decay_parameters = set(self.get_decay_parameter_names(opt_model))
        proj_lr = self.args.learning_rate * self.projector_lr_mult
        slot_bias_lr = self.args.learning_rate * self.slot_bias_lr_mult

        base_decay, base_no_decay = [], []
        proj_decay, proj_no_decay = [], []
        slot_bias_params = []

        for name, param in opt_model.named_parameters():
            if not param.requires_grad:
                continue
            is_slot_bias = name.endswith(".slot_bias") or name == "slot_bias"
            if is_slot_bias:
                slot_bias_params.append(param)
                continue
            is_proj = "ranker_emb_projector" in name
            is_scale = name.endswith((".scale", ".collab_scale")) or name in (
                "scale",
                "collab_scale",
            )
            is_decay = (name in decay_parameters) and not is_scale
            if is_proj:
                (proj_decay if is_decay else proj_no_decay).append(param)
            else:
                (base_decay if is_decay else base_no_decay).append(param)

        optimizer_grouped_parameters = []
        if base_decay:
            optimizer_grouped_parameters.append(
                {
                    "params": base_decay,
                    "weight_decay": self.args.weight_decay,
                    "lr": self.args.learning_rate,
                }
            )
        if base_no_decay:
            optimizer_grouped_parameters.append(
                {
                    "params": base_no_decay,
                    "weight_decay": 0.0,
                    "lr": self.args.learning_rate,
                }
            )
        if proj_decay:
            optimizer_grouped_parameters.append(
                {
                    "params": proj_decay,
                    "weight_decay": self.args.weight_decay,
                    "lr": proj_lr,
                }
            )
        if proj_no_decay:
            optimizer_grouped_parameters.append(
                {
                    "params": proj_no_decay,
                    "weight_decay": 0.0,
                    "lr": proj_lr,
                }
            )
        if slot_bias_params:
            optimizer_grouped_parameters.append(
                {
                    "params": slot_bias_params,
                    "weight_decay": 0.0,
                    "lr": slot_bias_lr,
                }
            )

        optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(
            self.args, opt_model
        )
        self.optimizer = optimizer_cls(
            optimizer_grouped_parameters, **optimizer_kwargs
        )
        return self.optimizer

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

        n_cands = len(self.candidate_token_ids) if self.candidate_token_ids else 20
        projector = RankerEmbeddingProjector(
            self.ranker_emb_dim,
            hidden_size,
            num_candidates=n_cands,
            init_scale=self.projector_init_scale,
            init_collab_scale=self.collab_init_scale,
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
                    )
                    self._current_emb_keep_mask = keep_mask.squeeze(-1).float()
                    proj_embs = proj_embs * keep_mask.to(dtype=proj_embs.dtype)
                else:
                    self._current_emb_keep_mask = None
            else:
                self._current_emb_keep_mask = None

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

        labels = inputs.get("labels")
        use_first_token_ranking = (
            labels is not None
            and self.candidate_token_ids is not None
            and len(self.candidate_token_ids) > 0
            and (self.listwise_loss_alpha > 0.0 or self.distill_alpha > 0.0)
        )

        # Omit `labels` from the inner CausalLM forward when ranking at `pred_pos` so we avoid
        # computing full-sequence CE over 39 irrelevant comma/negative-permutation tokens and
        # avoid allocating a [B, seq_len, 151936] FP32 shifted-logits buffer on T4 VRAM.
        model_inputs = (
            {k: v for k, v in inputs.items() if k != "labels"}
            if use_first_token_ranking
            else inputs
        )

        if self.include_ranker_embeddings and ranker_embs is not None:
            self._current_ranker_embs = ranker_embs
            self._current_input_ids = model_inputs.get("input_ids")
        else:
            self._current_ranker_embs = None
            self._current_input_ids = None
        self._current_emb_keep_mask = None

        try:
            outputs = model(**model_inputs)
            emb_keep_mask = self._current_emb_keep_mask
        finally:
            self._current_ranker_embs = None
            self._current_input_ids = None
            self._current_emb_keep_mask = None

        if isinstance(outputs, dict):
            base_sft_loss = outputs.get("loss")
            logits = outputs.get("logits")
        elif hasattr(outputs, "logits"):
            base_sft_loss = getattr(outputs, "loss", None)
            logits = outputs.logits
        else:
            base_sft_loss = None if use_first_token_ranking else outputs[0]
            logits = outputs[0] if use_first_token_ranking else outputs[1]

        if use_first_token_ranking and logits is not None:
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
                pred_pos_logits = logits[batch_indices, pred_pos].float()
                llm_cand_logits = pred_pos_logits[:, cand_token_tensor]
                collab_logits_raw: Optional[torch.Tensor] = None
                collab_logits_masked: Optional[torch.Tensor] = None

                # Separate LLM + slot_bias branch from permutation-equivariant collaborative
                # residual so both can be supervised cleanly without gradient starvation
                # (sum mirrors OnnxExportableQwenReranker.forward for <1e-5 export parity).
                if (
                    self.include_ranker_embeddings
                    and hasattr(self, "ranker_emb_projector")
                ):
                    proj_module = getattr(
                        self._unwrap_model(model),
                        "ranker_emb_projector",
                        self.ranker_emb_projector,
                    )
                    with torch.amp.autocast(
                        device_type=logits.device.type, enabled=False
                    ):
                        # Slot bias cancels frozen lm_head letter priors even under emb dropout
                        if hasattr(proj_module, "compute_slot_bias"):
                            slot_bias = proj_module.compute_slot_bias().to(
                                device=logits.device, dtype=torch.float32
                            )
                            llm_cand_logits = llm_cand_logits + slot_bias.unsqueeze(0)

                        if ranker_embs is not None and hasattr(
                            proj_module, "compute_collab_logits"
                        ):
                            collab_logits_raw = proj_module.compute_collab_logits(
                                ranker_embs.to(
                                    device=logits.device, dtype=torch.float32
                                )
                            )
                            if emb_keep_mask is not None:
                                collab_logits_masked = (
                                    collab_logits_raw
                                    * emb_keep_mask.to(
                                        device=collab_logits_raw.device,
                                        dtype=collab_logits_raw.dtype,
                                    )
                                )
                            else:
                                collab_logits_masked = collab_logits_raw

                first_step_cand_logits = (
                    llm_cand_logits + collab_logits_masked
                    if collab_logits_masked is not None
                    else llm_cand_logits
                )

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

                    # Single-token full-vocabulary SFT loss ONLY at `pred_pos` (winning letter)
                    # instead of 40-token comma/negative-permutation CE.
                    base_sft_loss = F.cross_entropy(
                        pred_pos_logits[valid_cand_row],
                        target_token_ids[valid_cand_row],
                    )

                    # Focal modulation: (1 - p_pos)^gamma (standard calibrated CE when gamma=0.0)
                    focal_factor = (
                        (1.0 - pos_probs) ** self.focal_gamma
                        if self.focal_gamma > 0.0
                        else 1.0
                    )
                    per_sample_ce = -pos_log_probs * focal_factor

                    # Popularity tier IPW weighting (0=head, 1=torso, 2=tail)
                    sample_tier_weights: Optional[torch.Tensor] = None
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

                    # Direct 20-way listwise CE on Qwen's LLM branch (`llm_cand_logits`) on 100%
                    # of batches so `collab_head` cannot starve the 24-layer LoRA backbone.
                    llm_aux_loss = torch.tensor(
                        0.0, device=logits.device, dtype=torch.float32
                    )
                    effective_llm_aux_alpha = 0.0
                    if self.llm_aux_alpha > 0.0:
                        llm_log_probs = F.log_softmax(llm_cand_logits, dim=-1)
                        llm_per_sample_ce = -llm_log_probs[
                            batch_indices, target_cand_idx
                        ]
                        if sample_tier_weights is not None:
                            llm_per_sample_ce = (
                                llm_per_sample_ce * sample_tier_weights
                            )
                        llm_aux_loss = llm_per_sample_ce[valid_cand_row].mean()
                        effective_llm_aux_alpha = self.llm_aux_alpha

                    # Stage-2 teacher distribution (row-wise z-scored candidate_scores)
                    teacher_probs: Optional[torch.Tensor] = None
                    tau = max(1e-3, self.distill_temperature)
                    if candidate_scores is not None and (
                        self.distill_alpha > 0.0 or self.collab_distill_alpha > 0.0
                    ):
                        scores_f = candidate_scores.to(
                            device=logits.device, dtype=torch.float32
                        )[valid_cand_row]
                        mean_s = scores_f.mean(dim=-1, keepdim=True)
                        std_s = scores_f.std(dim=-1, keepdim=True).clamp(min=1e-6)
                        norm_scores = (scores_f - mean_s) / std_s
                        teacher_probs = F.softmax(norm_scores / tau, dim=-1)

                    # Option A: Full-model Cross-Stage Distillation (optional; default 0.0)
                    kd_loss = torch.tensor(
                        0.0, device=logits.device, dtype=torch.float32
                    )
                    effective_distill_alpha = 0.0
                    if teacher_probs is not None and self.distill_alpha > 0.0:
                        student_log_probs = F.log_softmax(
                            first_step_cand_logits[valid_cand_row] / tau, dim=-1
                        )
                        kd_loss = F.kl_div(
                            student_log_probs, teacher_probs, reduction="batchmean"
                        ) * (tau ** 2)
                        effective_distill_alpha = self.distill_alpha

                    # Decoupled Collab-Only Distillation: anchors `collab_head` to Stage-2's
                    # exact ranking geometry (closing Head gap) while keeping Qwen's LLM branch
                    # 100% free of Stage-2 popularity bias.
                    collab_kd_loss = torch.tensor(
                        0.0, device=logits.device, dtype=torch.float32
                    )
                    effective_collab_kd_alpha = 0.0
                    if (
                        teacher_probs is not None
                        and collab_logits_raw is not None
                        and self.collab_distill_alpha > 0.0
                    ):
                        collab_log_probs = F.log_softmax(
                            collab_logits_raw[valid_cand_row] / tau, dim=-1
                        )
                        collab_kd_loss = F.kl_div(
                            collab_log_probs, teacher_probs, reduction="batchmean"
                        ) * (tau ** 2)
                        effective_collab_kd_alpha = self.collab_distill_alpha

                    # EMA-smoothed marginal slot-balance regularizer on combined logits
                    slot_balance_loss = torch.tensor(
                        0.0, device=logits.device, dtype=torch.float32
                    )
                    if model.training and self.slot_balance_alpha > 0.0:
                        batch_probs = F.softmax(
                            first_step_cand_logits[valid_cand_row], dim=-1
                        )
                        batch_mean_p = batch_probs.mean(dim=0)
                        n_slots_k = int(batch_mean_p.numel())
                        if self._running_slot_probs.numel() != n_slots_k:
                            self._running_slot_probs = torch.full(
                                (n_slots_k,),
                                1.0 / float(n_slots_k),
                                dtype=torch.float32,
                            )
                        ema_p = self._running_slot_probs.to(
                            device=logits.device, dtype=torch.float32
                        )
                        beta = self.slot_balance_ema_beta
                        p_tilde = (1.0 - beta) * ema_p + beta * batch_mean_p
                        uniform_log_p = -math.log(float(n_slots_k))
                        kl_uniform = (
                            p_tilde
                            * (torch.log(p_tilde.clamp(min=1e-8)) - uniform_log_p)
                        ).sum()
                        slot_balance_loss = kl_uniform / beta
                        self._running_slot_probs = p_tilde.detach().cpu()

                    supervised_weight = max(
                        0.0,
                        1.0
                        - self.listwise_loss_alpha
                        - effective_llm_aux_alpha
                        - effective_distill_alpha,
                    )
                    total_loss = (
                        supervised_weight * base_sft_loss.float()
                        + self.listwise_loss_alpha * listwise_focal_loss.float()
                        + effective_llm_aux_alpha * llm_aux_loss.float()
                        + effective_distill_alpha * kd_loss.float()
                        + effective_collab_kd_alpha * collab_kd_loss.float()
                        + self.slot_balance_alpha * slot_balance_loss.float()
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

                            # Branch-only NDCG@K, logit-std ratio, and rank correlation diagnostics
                            v_llm = llm_cand_logits[valid_cand_row]
                            llm_t_scores = v_llm.gather(
                                1, valid_targets.unsqueeze(1)
                            )
                            llm_ranks = (v_llm > llm_t_scores).sum(dim=-1) + 1
                            llm_ndcg = (
                                (llm_ranks <= self.eval_top_k).float()
                                / torch.log2(llm_ranks.float() + 1.0)
                            )
                            self._diag_accum["llm_ndcg_sum"] += llm_ndcg.sum().item()
                            self._diag_accum["llm_std_sum"] += (
                                v_llm.std(dim=-1).sum().item()
                            )

                            if collab_logits_raw is not None:
                                v_col = collab_logits_raw[valid_cand_row]
                                col_t_scores = v_col.gather(
                                    1, valid_targets.unsqueeze(1)
                                )
                                col_ranks = (v_col > col_t_scores).sum(dim=-1) + 1
                                col_ndcg = (
                                    (col_ranks <= self.eval_top_k).float()
                                    / torch.log2(col_ranks.float() + 1.0)
                                )
                                self._diag_accum["collab_ndcg_sum"] += (
                                    col_ndcg.sum().item()
                                )
                                self._diag_accum["collab_std_sum"] += (
                                    v_col.std(dim=-1).sum().item()
                                )
                                self._diag_accum["collab_samples"] += n_valid

                                # Vectorized per-query Spearman rank correlation between branches
                                n_c = v_llm.size(-1)
                                if n_c > 1:
                                    r_llm = torch.argsort(
                                        torch.argsort(v_llm, dim=-1), dim=-1
                                    ).float()
                                    r_col = torch.argsort(
                                        torch.argsort(v_col, dim=-1), dim=-1
                                    ).float()
                                    r_llm_c = r_llm - r_llm.mean(dim=-1, keepdim=True)
                                    r_col_c = r_col - r_col.mean(dim=-1, keepdim=True)
                                    denom = (
                                        r_llm_c.norm(dim=-1) * r_col_c.norm(dim=-1)
                                    ).clamp(min=1e-8)
                                    rho = (r_llm_c * r_col_c).sum(dim=-1) / denom
                                    self._diag_accum["branch_corr_sum"] += (
                                        rho.sum().item()
                                    )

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
                            self._diag_accum["loss_llm_aux_sum"] += (
                                llm_aux_loss.detach().float().item()
                            )
                            self._diag_accum["loss_kd_sum"] += (
                                kd_loss.detach().float().item()
                            )
                            self._diag_accum["loss_collab_kd_sum"] += (
                                collab_kd_loss.detach().float().item()
                            )
                            self._diag_accum["loss_slot_sum"] += (
                                slot_balance_loss.detach().float().item()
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
                        if return_outputs:
                            outputs["logits"] = first_step_cand_logits

                    return (total_loss, outputs) if return_outputs else total_loss

        if base_sft_loss is None and logits is not None and labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            base_sft_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            if isinstance(outputs, dict):
                outputs["loss"] = base_sft_loss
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
            "loss_llm_aux_sum": 0.0,
            "loss_kd_sum": 0.0,
            "loss_collab_kd_sum": 0.0,
            "loss_slot_sum": 0.0,
            "llm_ndcg_sum": 0.0,
            "collab_ndcg_sum": 0.0,
            "llm_std_sum": 0.0,
            "collab_std_sum": 0.0,
            "branch_corr_sum": 0.0,
            "collab_samples": 0.0,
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

        balanced_ndcg = 0.5 * overall_ndcg + 0.5 * composite_ndcg
        res: Dict[str, float] = {
            f"train_balanced_ndcg@{k}": round(balanced_ndcg, 5),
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
            f"train_llm_only_ndcg@{k}": round(acc["llm_ndcg_sum"] / n_samples, 5),
            f"train_collab_only_ndcg@{k}": round(
                acc["collab_ndcg_sum"] / max(1.0, acc["collab_samples"]), 5
            )
            if acc["collab_samples"] > 0
            else 0.0,
            f"train_branch_synergy_ndcg@{k}": round(
                overall_ndcg
                - max(
                    acc["llm_ndcg_sum"] / n_samples,
                    (
                        acc["collab_ndcg_sum"] / max(1.0, acc["collab_samples"])
                        if acc["collab_samples"] > 0
                        else 0.0
                    ),
                ),
                5,
            ),
            "train_llm_logit_std": round(acc["llm_std_sum"] / n_samples, 5),
            "train_collab_logit_std": round(
                acc["collab_std_sum"] / max(1.0, acc["collab_samples"]), 5
            )
            if acc["collab_samples"] > 0
            else 0.0,
            "train_branch_std_ratio": round(
                (acc["llm_std_sum"] / n_samples)
                / max(1e-6, acc["collab_std_sum"] / max(1.0, acc["collab_samples"])),
                5,
            )
            if acc["collab_samples"] > 0
            else 0.0,
            "train_branch_rank_corr": round(
                acc["branch_corr_sum"] / max(1.0, acc["collab_samples"]), 5
            )
            if acc["collab_samples"] > 0
            else 0.0,
            "loss_listwise_raw": round(acc["loss_lw_sum"] / n_steps, 5),
            "loss_llm_aux_raw": round(acc["loss_llm_aux_sum"] / n_steps, 5),
            "loss_distill_raw": round(acc["loss_kd_sum"] / n_steps, 5),
            "loss_collab_kd_raw": round(acc["loss_collab_kd_sum"] / n_steps, 5),
            "loss_slot_raw": round(acc["loss_slot_sum"] / n_steps, 5),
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
            if hasattr(proj_module, "collab_scale"):
                res["projector_collab_scale"] = round(
                    float(proj_module.collab_scale.detach().float().item()), 5
                )
            if hasattr(proj_module, "collab_head"):
                res["projector_collab_weight_norm"] = round(
                    float(proj_module.collab_head.weight.detach().float().norm().item()),
                    5,
                )
            if hasattr(proj_module, "slot_bias"):
                sb = proj_module.slot_bias.detach().float()
                res["slot_bias_std"] = round(float(sb.std().item()), 5)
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