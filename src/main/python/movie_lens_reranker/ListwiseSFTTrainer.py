import inspect
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast
from trl import SFTTrainer

from movie_lens_reranker.Callbacks import LayerDiagnosticsCallback


class RankerEmbeddingProjector(nn.Module):
    """
    Unified Stage-2 GATv2 embedding projector + per-candidate DeepSets LLM readout head +
    permutation-equivariant DeepSets collaborative head + learnable per-slot bias:
      1. Builds user-candidate interaction features `[x_i, u, x_i * u, |x_i - u|, cos(u, x_i)]`
         through `fc1 -> SiLU` (`[B, 1 + K, hidden_dim]`) and projects them via
         `fc2 -> LayerNorm * scale` into Qwen's hidden dimension (~0.5 L2 norm at init).
      2. Scores each candidate directly from Qwen's per-candidate final hidden state `h_i`
         (read out at each candidate's end-of-line `<|vision_pad|>` token, slots `1..K`) via
         a shared permutation-equivariant DeepSets readout head:
         `LayerNorm(H) -> llm_fc1(H -> 256) -> SiLU -> [z_i, z_i - mean(z)] -> llm_score_out(512 -> 1)`.
      3. Scores candidates collaboratively via `collab_head([h_cand, h_cand - mean(h_cand)])`,
         zero-centered across the K slots (strictly 0.0 when `x == 0`).
      4. Exposes a zero-centered learnable `slot_bias` (`[K]`) to cancel any residual causal
         positional slope across slots `0..K-1`.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_dim: int = 256,
        num_candidates: int = 20,
        init_scale: float = 0.5,
        llm_head_hidden_dim: int = 256,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.hidden_dim = int(hidden_dim)
        self.num_candidates = int(num_candidates)
        self.llm_head_hidden_dim = int(llm_head_hidden_dim)

        interaction_dim = 4 * self.in_features + 1
        self.fc1 = nn.Linear(interaction_dim, self.hidden_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(self.hidden_dim, self.out_features)
        self.norm = nn.LayerNorm(self.out_features)
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))

        # Permutation-equivariant DeepSets collaborative head over [h_cand, h_cand - slate_mean]
        self.collab_head = nn.Linear(2 * self.hidden_dim, 1, bias=False)
        nn.init.normal_(self.collab_head.weight, mean=0.0, std=1e-2)

        # Per-candidate DeepSets LLM readout head over Qwen final hidden states [B, K, H]
        self.llm_norm = nn.LayerNorm(self.out_features)
        self.llm_fc1 = nn.Linear(self.out_features, self.llm_head_hidden_dim)
        self.llm_act = nn.SiLU()
        self.llm_score_out = nn.Linear(2 * self.llm_head_hidden_dim, 1, bias=False)
        nn.init.normal_(self.llm_score_out.weight, mean=0.0, std=2e-2)

        # Learnable per-slot calibration bias canceling residual causal positional slope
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

    def score_cand_hidden(self, cand_hidden: torch.Tensor) -> torch.Tensor:
        """
        Scores per-candidate Qwen final hidden states `cand_hidden` `[B, K, H]` via a
        shared permutation-equivariant DeepSets head, returning zero-centered `[B, K]` logits.
        """
        z = self.llm_act(self.llm_fc1(self.llm_norm(cand_hidden.float())))
        z_mean = z.mean(dim=1, keepdim=True)
        z_ctx = torch.cat([z, z - z_mean], dim=-1)
        raw = self.llm_score_out(z_ctx).squeeze(-1)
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


def gather_candidate_hidden_states(
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    emb_token_id: int,
    cand_slot_ids: torch.Tensor,
) -> torch.Tensor:
    """
    Loop-free, ONNX opset-17 traceable extraction of the `K` candidate hidden states `[B, K, H]`
    at occurrences `1..=K` of `emb_token_id` in `input_ids` (skipping slot `0` = user embedding).
    Works identically under both left-padding (inference) and right-padding (training/eval).
    """
    mask = input_ids == emb_token_id  # [B, S]
    slot_cumsum = mask.long().cumsum(dim=1) - 1  # [B, S]
    cand_match = mask.unsqueeze(1) & (slot_cumsum.unsqueeze(1) == cand_slot_ids)  # [B, K, S]
    cand_pos = cand_match.long().argmax(dim=-1)  # [B, K] in [0, S-1]
    gather_idx = cand_pos.unsqueeze(-1).expand(-1, -1, hidden_states.size(-1))  # [B, K, H]
    return torch.gather(hidden_states, dim=1, index=gather_idx)  # [B, K, H]


class ListwiseSFTTrainer(SFTTrainer):
    """
    Custom SFTTrainer implementing per-candidate hidden-state readout reranking:
      1. Injects Stage-2 GATv2 ranker embeddings into `<|vision_pad|>` positions with
         tuneable per-query modality dropout (`emb_dropout_prob`).
      2. Reads each candidate's final Qwen hidden state at its end-of-line `<|vision_pad|>`
         token and scores all K candidates via a shared DeepSets head (skipping the 151k-vocab
         `lm_head` backward pass completely).
      3. Holds `collab_head` muted during `collab_warmup_ratio` of training steps and ramps
         linearly over `collab_ramp_ratio` so Qwen's 24-layer LoRA backbone must learn text +
         watch-history + embedding semantics first, while `collab_head` pre-aligns to Stage-2
         via `collab_distill_alpha`.
    """

    # compute_loss() returns a per-microbatch mean; let Trainer scale by grad_accum
    loss_is_scaled_for_ga = False

    def __init__(
        self,
        *args,
        include_ranker_embeddings: bool = True,
        ranker_emb_dim: int = 24,
        emb_token_id: int = 0,
        candidate_token_ids: List[int] = (),
        tier_loss_weights: Tuple[float, float, float] = (1.00, 1.10, 1.25),
        listwise_loss_alpha: float = 0.70,
        llm_aux_alpha: float = 0.30,
        collab_distill_alpha: float = 0.15,
        distill_temperature: float = 1.0,
        slot_balance_alpha: float = 0.05,
        slot_balance_ema_beta: float = 0.02,
        eval_top_k: int = 5,
        eval_tier_weights: Tuple[float, float, float] = (0.28, 0.34, 0.38),
        emb_dropout_prob: float = 0.0,
        projector_init_scale: float = 0.5,
        projector_lr_mult: float = 5.0,
        slot_bias_lr_mult: float = 10.0,
        collab_warmup_ratio: float = 0.25,
        collab_ramp_ratio: float = 0.25,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False
        self.loss_is_scaled_for_ga = False

        if not candidate_token_ids:
            raise ValueError("candidate_token_ids must be a non-empty list of token IDs")

        self.include_ranker_embeddings = bool(include_ranker_embeddings)
        self.ranker_emb_dim = int(ranker_emb_dim)
        self.emb_token_id = int(emb_token_id)
        self.candidate_token_ids = [int(x) for x in candidate_token_ids]
        self.tier_loss_weights = tier_loss_weights
        self.listwise_loss_alpha = float(listwise_loss_alpha)
        self.llm_aux_alpha = float(llm_aux_alpha)
        self.collab_distill_alpha = float(collab_distill_alpha)
        self.distill_temperature = float(distill_temperature)
        self.slot_balance_alpha = float(slot_balance_alpha)
        self.slot_balance_ema_beta = min(0.5, max(1e-3, float(slot_balance_ema_beta)))
        self.eval_top_k = int(eval_top_k)
        self.eval_tier_weights = eval_tier_weights
        self.emb_dropout_prob = min(1.0, max(0.0, float(emb_dropout_prob)))
        self.projector_init_scale = float(projector_init_scale)
        self.projector_lr_mult = float(projector_lr_mult)
        self.slot_bias_lr_mult = float(slot_bias_lr_mult)
        self.collab_warmup_ratio = min(1.0, max(0.0, float(collab_warmup_ratio)))
        self.collab_ramp_ratio = min(1.0, max(0.0, float(collab_ramp_ratio)))

        self._current_ranker_embs: Optional[torch.Tensor] = None
        self._current_input_ids: Optional[torch.Tensor] = None
        self._current_emb_keep_mask: Optional[torch.Tensor] = None
        self._embed_hook_handle = None
        self._projector_init_weight: Optional[torch.Tensor] = None
        self._last_proj_emb_norm: Optional[float] = None
        self._last_text_emb_norm: Optional[float] = None
        self._last_collab_gate: float = 1.0

        n_cands = len(self.candidate_token_ids)
        self._cand_slot_ids_cpu: torch.Tensor = torch.arange(
            1, 1 + n_cands, dtype=torch.long
        ).view(1, n_cands, 1)
        self._running_slot_probs: torch.Tensor = torch.full(
            (n_cands,), 1.0 / float(n_cands), dtype=torch.float32
        )
        self._reset_train_diagnostics_accum()

        # Avoid materializing a [B, seq_len, 151936] vocab logits tensor on T4 VRAM
        self._logits_keep_kwarg: Optional[str] = self._detect_logits_keep_kwarg()

        # Wrap data collator so `ranker_embs`, `pos_tier`, and `candidate_scores` survive collation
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

        self.data_collator = _collator_with_extras
        self._init_projector_and_hook()

        # Keep all trainable parameters in float32 when not using bf16 (GradScaler on T4)
        if not self.args.bf16:
            for param in self._unwrap_model(self.model).parameters():
                if param.requires_grad and param.dtype == torch.bfloat16:
                    param.data = param.data.to(torch.float32)

        self.callback_handler.callbacks.insert(0, LayerDiagnosticsCallback(self))

    def _detect_logits_keep_kwarg(self) -> Optional[str]:
        try:
            unwrapped = self._unwrap_model(self.model)
            target = (
                unwrapped.get_base_model()
                if hasattr(unwrapped, "get_base_model")
                else unwrapped
            )
            sig = inspect.signature(target.forward)
            if "logits_to_keep" in sig.parameters:
                return "logits_to_keep"
            if "num_logits_to_keep" in sig.parameters:
                return "num_logits_to_keep"
        except Exception:
            pass
        return None

    def _compute_collab_gate(self, is_training: bool) -> float:
        """
        During training: mutes `collab_head` (`0.0`) for `collab_warmup_ratio` of total steps
        so Qwen learns text+history ranking first, then linearly ramps `0.0 -> 1.0` over
        `collab_ramp_ratio`. During eval: always returns `1.0` for exact ONNX parity.
        """
        if not is_training or (
            self.collab_warmup_ratio <= 0.0 and self.collab_ramp_ratio <= 0.0
        ):
            return 1.0
        state = getattr(self, "state", None)
        max_steps = int(getattr(state, "max_steps", 0) or 0)
        global_step = int(getattr(state, "global_step", 0) or 0)
        if max_steps <= 0:
            return 1.0
        progress = float(global_step) / float(max(1, max_steps))
        if progress < self.collab_warmup_ratio:
            return 0.0
        if self.collab_ramp_ratio <= 1e-6:
            return 1.0
        return float(
            min(1.0, max(0.0, (progress - self.collab_warmup_ratio) / self.collab_ramp_ratio))
        )

    def create_accelerator_and_postprocess(self):
        super().create_accelerator_and_postprocess()
        if self.args.fp16 and self.accelerator.scaler is not None:
            self.accelerator.scaler._init_scale = 512.0
            if getattr(self.accelerator.scaler, "_scale", None) is not None:
                self.accelerator.scaler._scale.fill_(512.0)

    def create_optimizer(self):
        """Gives `ranker_emb_projector` (`projector_lr_mult * lr`) and `slot_bias` (`slot_bias_lr_mult * lr`, 0 decay) dedicated LRs."""
        if self.optimizer is not None:
            return self.optimizer
        if (
            abs(self.projector_lr_mult - 1.0) < 1e-6
            and abs(self.slot_bias_lr_mult - 1.0) < 1e-6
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
            if name.endswith(".slot_bias") or name == "slot_bias":
                slot_bias_params.append(param)
                continue
            is_proj = "ranker_emb_projector" in name
            is_scale = name.endswith(".scale") or name == "scale"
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
        """Unwraps DDP / Accelerate model wrappers (called by Trainer and export.py)."""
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
            in_features=self.ranker_emb_dim,
            out_features=hidden_size,
            num_candidates=len(self.candidate_token_ids),
            init_scale=self.projector_init_scale,
        ).to(device=device, dtype=torch.float32)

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

        # Register BEFORE DDP wrapping so DDP synchronizes projector & readout head gradients
        unwrapped.ranker_emb_projector = projector
        self.ranker_emb_projector = projector

        if not self.include_ranker_embeddings:
            return

        embed_tokens = unwrapped.get_input_embeddings()

        def _inject_ranker_embs_hook(module, hook_inputs, output):
            if (
                not self.include_ranker_embeddings
                or self._current_ranker_embs is None
                or self._current_input_ids is None
            ):
                return output

            input_ids = self._current_input_ids
            ranker_embs = self._current_ranker_embs.to(
                device=output.device, dtype=torch.float32
            )
            proj_module = self._unwrap_model(self.model).ranker_emb_projector
            with torch.amp.autocast(
                device_type=output.device.type, enabled=False
            ):
                proj_embs = proj_module(ranker_embs)
            proj_embs = proj_embs.to(dtype=output.dtype)

            mask = input_ids == self.emb_token_id
            batch_size, n_slots, _ = proj_embs.shape
            out_cloned = output.clone()

            if self.model.training:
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

            # Vectorized slot injection (matches OnnxExportableQwenReranker bit-for-bit)
            slot_idx = (mask.long().cumsum(dim=1) - 1).clamp(min=0, max=n_slots - 1)
            gather_idx = slot_idx.unsqueeze(-1).expand(-1, -1, proj_embs.size(-1))
            gathered = torch.gather(proj_embs, dim=1, index=gather_idx)
            return torch.where(mask.unsqueeze(-1), gathered, out_cloned)

        self._embed_hook_handle = embed_tokens.register_forward_hook(
            _inject_ranker_embs_hook
        )

    @torch.no_grad()
    def score_batch_in_eval(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        ranker_embs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Eval/inference scoring helper mirroring `OnnxExportableQwenReranker.forward` bit-for-bit.
        Returns float32 log-probabilities `[B, K]`.
        """
        unwrapped = self._unwrap_model(self.model)
        was_training = self.model.training
        self.model.eval()
        unwrapped.eval()
        device = next(unwrapped.parameters()).device

        in_ids = input_ids.to(device)
        attn_mask = attention_mask.to(device)
        emb_t = (
            ranker_embs.to(device=device, dtype=torch.float32)
            if (self.include_ranker_embeddings and ranker_embs is not None)
            else None
        )
        proj_mod = unwrapped.ranker_emb_projector

        if self.include_ranker_embeddings and emb_t is not None:
            self._current_ranker_embs = emb_t
            self._current_input_ids = in_ids
            self._current_emb_keep_mask = None
        else:
            self._current_ranker_embs = None
            self._current_input_ids = None
            self._current_emb_keep_mask = None

        try:
            fwd_kwargs: Dict[str, Any] = {
                "input_ids": in_ids,
                "attention_mask": attn_mask,
                "output_hidden_states": True,
                "use_cache": False,
            }
            if self._logits_keep_kwarg is not None:
                fwd_kwargs[self._logits_keep_kwarg] = 1
            out = unwrapped(**fwd_kwargs)
        finally:
            self._current_ranker_embs = None
            self._current_input_ids = None
            self._current_emb_keep_mask = None
            if was_training:
                self.model.train()

        hs_tuple = out["hidden_states"] if isinstance(out, dict) else out.hidden_states
        cand_hidden = gather_candidate_hidden_states(
            hs_tuple[-1], in_ids, self.emb_token_id, self._cand_slot_ids_cpu.to(device)
        )
        with torch.amp.autocast(device_type=device.type, enabled=False):
            cand_logits = proj_mod.score_cand_hidden(cand_hidden).float()
            cand_logits = (
                cand_logits
                + proj_mod.compute_slot_bias().to(device=device).float().unsqueeze(0)
            )
            if self.include_ranker_embeddings and emb_t is not None:
                cand_logits = cand_logits + proj_mod.compute_collab_logits(emb_t).float()

        return torch.log_softmax(cand_logits, dim=-1)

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

        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        model_inputs["output_hidden_states"] = True
        model_inputs["use_cache"] = False
        if self._logits_keep_kwarg is not None:
            model_inputs[self._logits_keep_kwarg] = 1

        if self.include_ranker_embeddings and ranker_embs is not None:
            self._current_ranker_embs = ranker_embs
            self._current_input_ids = model_inputs["input_ids"]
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

        hs_tuple = (
            outputs["hidden_states"]
            if isinstance(outputs, dict)
            else outputs.hidden_states
        )
        last_hidden = hs_tuple[-1]  # [B, S, H]
        input_ids_t = model_inputs["input_ids"]
        device = input_ids_t.device
        batch_indices = torch.arange(input_ids_t.size(0), device=device)

        proj_module = self._unwrap_model(model).ranker_emb_projector
        cand_hidden = gather_candidate_hidden_states(
            last_hidden, input_ids_t, self.emb_token_id, self._cand_slot_ids_cpu.to(device)
        )

        collab_logits_raw: Optional[torch.Tensor] = None
        collab_logits_masked: Optional[torch.Tensor] = None
        collab_gate = self._compute_collab_gate(model.training)
        self._last_collab_gate = collab_gate

        with torch.amp.autocast(device_type=device.type, enabled=False):
            llm_cand_logits = proj_module.score_cand_hidden(cand_hidden).float()
            slot_bias = proj_module.compute_slot_bias().to(
                device=device, dtype=torch.float32
            )
            llm_cand_logits = llm_cand_logits + slot_bias.unsqueeze(0)

            if self.include_ranker_embeddings and ranker_embs is not None:
                collab_logits_raw = proj_module.compute_collab_logits(
                    ranker_embs.to(device=device, dtype=torch.float32)
                )
                collab_logits_masked = (
                    collab_logits_raw
                    * emb_keep_mask.to(
                        device=collab_logits_raw.device,
                        dtype=collab_logits_raw.dtype,
                    )
                    if emb_keep_mask is not None
                    else collab_logits_raw
                )

        first_step_cand_logits = (
            llm_cand_logits + collab_gate * collab_logits_masked
            if collab_logits_masked is not None
            else llm_cand_logits
        )

        # Resolve ground-truth winning candidate index from the first completion label token
        cand_token_tensor = torch.tensor(
            self.candidate_token_ids, device=device, dtype=torch.long
        )
        valid_mask = labels != -100
        has_target = valid_mask.any(dim=-1)
        first_target_idx = valid_mask.int().argmax(dim=-1)
        target_token_ids = labels[batch_indices, first_target_idx]
        match_matrix = (
            target_token_ids.unsqueeze(-1) == cand_token_tensor.unsqueeze(0)
        )
        valid_cand_row = has_target & match_matrix.any(dim=-1)
        target_cand_idx = match_matrix.int().argmax(dim=-1)

        log_probs = F.log_softmax(first_step_cand_logits, dim=-1)
        per_sample_ce = -log_probs[batch_indices, target_cand_idx]

        # Popularity tier IPW weighting (0=head, 1=torso, 2=tail)
        sample_tier_weights: Optional[torch.Tensor] = None
        if pos_tier is not None:
            tier_w_tensor = torch.tensor(
                self.tier_loss_weights, device=device, dtype=torch.float32
            )
            clamped_tiers = pos_tier.to(device=device).clamp(
                min=0, max=len(self.tier_loss_weights) - 1
            )
            sample_tier_weights = tier_w_tensor[clamped_tiers]
            per_sample_ce = per_sample_ce * sample_tier_weights

        listwise_loss = per_sample_ce[valid_cand_row].mean()

        # Direct 20-way listwise CE on Qwen's LLM branch (`llm_cand_logits`) on 100% of batches
        llm_aux_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
        if self.llm_aux_alpha > 0.0:
            llm_log_probs = F.log_softmax(llm_cand_logits, dim=-1)
            llm_per_sample_ce = -llm_log_probs[batch_indices, target_cand_idx]
            if sample_tier_weights is not None:
                llm_per_sample_ce = llm_per_sample_ce * sample_tier_weights
            llm_aux_loss = llm_per_sample_ce[valid_cand_row].mean()

        # Decoupled Collab-Only Distillation to Stage-2 scores (also pre-aligns & keeps DDP active during warmup)
        collab_kd_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
        effective_collab_kd_alpha = 0.0
        if (
            candidate_scores is not None
            and collab_logits_raw is not None
            and self.collab_distill_alpha > 0.0
        ):
            tau = max(1e-3, self.distill_temperature)
            scores_f = candidate_scores.to(device=device, dtype=torch.float32)[
                valid_cand_row
            ]
            mean_s = scores_f.mean(dim=-1, keepdim=True)
            std_s = scores_f.std(dim=-1, keepdim=True).clamp(min=1e-6)
            teacher_probs = F.softmax(((scores_f - mean_s) / std_s) / tau, dim=-1)
            collab_log_probs = F.log_softmax(
                collab_logits_raw[valid_cand_row] / tau, dim=-1
            )
            collab_kd_loss = F.kl_div(
                collab_log_probs, teacher_probs, reduction="batchmean"
            ) * (tau ** 2)
            effective_collab_kd_alpha = self.collab_distill_alpha

        # EMA-smoothed marginal slot-balance regularizer
        slot_balance_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
        if model.training and self.slot_balance_alpha > 0.0:
            batch_mean_p = F.softmax(
                first_step_cand_logits[valid_cand_row], dim=-1
            ).mean(dim=0)
            n_slots_k = int(batch_mean_p.numel())
            ema_p = self._running_slot_probs.to(device=device, dtype=torch.float32)
            beta = self.slot_balance_ema_beta
            p_tilde = (1.0 - beta) * ema_p + beta * batch_mean_p
            uniform_log_p = -math.log(float(n_slots_k))
            kl_uniform = (
                p_tilde * (torch.log(p_tilde.clamp(min=1e-8)) - uniform_log_p)
            ).sum()
            slot_balance_loss = kl_uniform / beta
            self._running_slot_probs = p_tilde.detach().cpu()

        total_loss = (
            self.listwise_loss_alpha * listwise_loss.float()
            + self.llm_aux_alpha * llm_aux_loss.float()
            + effective_collab_kd_alpha * collab_kd_loss.float()
            + self.slot_balance_alpha * slot_balance_loss.float()
        )

        # DDP safety: ensure `collab_head` always participates in autograd even if gate==0 and scores absent
        if (
            model.training
            and collab_logits_raw is not None
            and effective_collab_kd_alpha == 0.0
            and collab_gate == 0.0
        ):
            total_loss = total_loss + 0.0 * collab_logits_raw.sum()

        if model.training:
            with torch.no_grad():
                valid_logits = first_step_cand_logits[valid_cand_row]
                valid_targets = target_cand_idx[valid_cand_row]
                valid_log_probs = log_probs[valid_cand_row]
                n_valid = int(valid_logits.size(0))

                probs = valid_log_probs.exp()
                target_scores = valid_logits.gather(1, valid_targets.unsqueeze(1))
                ranks = (valid_logits > target_scores).sum(dim=-1) + 1
                in_top_k = (ranks <= self.eval_top_k).float()
                in_top_1 = (ranks == 1).float()
                sample_ndcg = in_top_k / torch.log2(ranks.float() + 1.0)
                sample_mrr = in_top_k / ranks.float()

                # Branch-only NDCG@K, logit-std ratio, and rank correlation diagnostics
                v_llm = llm_cand_logits[valid_cand_row]
                llm_t_scores = v_llm.gather(1, valid_targets.unsqueeze(1))
                llm_ranks = (v_llm > llm_t_scores).sum(dim=-1) + 1
                llm_ndcg = (llm_ranks <= self.eval_top_k).float() / torch.log2(
                    llm_ranks.float() + 1.0
                )
                self._diag_accum["llm_ndcg_sum"] += llm_ndcg.sum().item()
                self._diag_accum["llm_std_sum"] += v_llm.std(dim=-1).sum().item()

                if collab_logits_raw is not None:
                    v_col = collab_logits_raw[valid_cand_row]
                    col_t_scores = v_col.gather(1, valid_targets.unsqueeze(1))
                    col_ranks = (v_col > col_t_scores).sum(dim=-1) + 1
                    col_ndcg = (col_ranks <= self.eval_top_k).float() / torch.log2(
                        col_ranks.float() + 1.0
                    )
                    self._diag_accum["collab_ndcg_sum"] += col_ndcg.sum().item()
                    self._diag_accum["collab_std_sum"] += v_col.std(dim=-1).sum().item()
                    self._diag_accum["collab_samples"] += n_valid

                    if v_llm.size(-1) > 1:
                        r_llm = torch.argsort(
                            torch.argsort(v_llm, dim=-1), dim=-1
                        ).float()
                        r_col = torch.argsort(
                            torch.argsort(v_col, dim=-1), dim=-1
                        ).float()
                        r_llm_c = r_llm - r_llm.mean(dim=-1, keepdim=True)
                        r_col_c = r_col - r_col.mean(dim=-1, keepdim=True)
                        denom = (r_llm_c.norm(dim=-1) * r_col_c.norm(dim=-1)).clamp(
                            min=1e-8
                        )
                        self._diag_accum["branch_corr_sum"] += (
                            (r_llm_c * r_col_c).sum(dim=-1) / denom
                        ).sum().item()

                self._diag_accum["n_samples"] += n_valid
                self._diag_accum["n_steps"] += 1
                self._diag_accum["ndcg_sum"] += sample_ndcg.sum().item()
                self._diag_accum["mrr_sum"] += sample_mrr.sum().item()
                self._diag_accum["recall_sum"] += in_top_k.sum().item()
                self._diag_accum["prec1_sum"] += in_top_1.sum().item()
                self._diag_accum["entropy_sum"] += (
                    -(probs * valid_log_probs).sum(dim=-1).sum().item()
                )
                self._diag_accum["std_sum"] += valid_logits.std(dim=-1).sum().item()
                self._diag_accum["top1_sum"] += probs.max(dim=-1).values.sum().item()
                self._diag_accum["loss_lw_sum"] += listwise_loss.detach().float().item()
                self._diag_accum["loss_llm_aux_sum"] += (
                    llm_aux_loss.detach().float().item()
                )
                self._diag_accum["loss_collab_kd_sum"] += (
                    collab_kd_loss.detach().float().item()
                )
                self._diag_accum["loss_slot_sum"] += (
                    slot_balance_loss.detach().float().item()
                )
                self._diag_accum["collab_gate_sum"] += collab_gate
                if (
                    self._last_proj_emb_norm is not None
                    and self._last_text_emb_norm is not None
                ):
                    self._diag_accum["proj_emb_norm_sum"] += self._last_proj_emb_norm
                    self._diag_accum["text_emb_norm_sum"] += self._last_text_emb_norm
                    self._diag_accum["emb_norm_steps"] += 1.0
                self._last_proj_emb_norm = None
                self._last_text_emb_norm = None

                if pos_tier is not None:
                    valid_tiers = pos_tier.to(device=device)[valid_cand_row]
                    for t_id in (0, 1, 2):
                        t_mask = valid_tiers == t_id
                        t_cnt = int(t_mask.sum().item())
                        if t_cnt > 0:
                            self._diag_accum[f"tier_{t_id}_cnt"] += t_cnt
                            self._diag_accum[f"tier_{t_id}_ndcg_sum"] += (
                                sample_ndcg[t_mask].sum().item()
                            )
                            self._diag_accum[f"tier_{t_id}_recall_sum"] += (
                                in_top_k[t_mask].sum().item()
                            )

        # Return a lightweight CausalLMOutputWithPast (supports `.logits` in TRL `prediction_step`
        # without leaking 25-layer `hidden_states` into Trainer eval gather)
        if return_outputs:
            return (
                total_loss,
                CausalLMOutputWithPast(loss=total_loss, logits=first_step_cand_logits),
            )
        return total_loss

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
            "loss_lw_sum": 0.0,
            "loss_llm_aux_sum": 0.0,
            "loss_collab_kd_sum": 0.0,
            "loss_slot_sum": 0.0,
            "collab_gate_sum": 0.0,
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
        """Returns window-averaged `train_*` metrics matching `eval_*` keys plus projector/readout diagnostics."""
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
        composite_ndcg = (
            weighted_sum * (total_w / active_w_sum)
            if active_w_sum > 0.0
            else overall_ndcg * total_w
        )
        balanced_ndcg = 0.5 * overall_ndcg + 0.5 * composite_ndcg

        collab_n = max(1.0, acc["collab_samples"])
        collab_ndcg = acc["collab_ndcg_sum"] / collab_n if acc["collab_samples"] > 0 else 0.0
        collab_std = acc["collab_std_sum"] / collab_n if acc["collab_samples"] > 0 else 0.0
        llm_ndcg = acc["llm_ndcg_sum"] / n_samples
        llm_std = acc["llm_std_sum"] / n_samples

        proj_module = self._unwrap_model(self.model).ranker_emb_projector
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
            f"train_llm_only_ndcg@{k}": round(llm_ndcg, 5),
            f"train_collab_only_ndcg@{k}": round(collab_ndcg, 5),
            f"train_branch_synergy_ndcg@{k}": round(
                overall_ndcg - max(llm_ndcg, collab_ndcg), 5
            ),
            "train_llm_logit_std": round(llm_std, 5),
            "train_collab_logit_std": round(collab_std, 5),
            "train_branch_std_ratio": round(llm_std / max(1e-6, collab_std), 5)
            if acc["collab_samples"] > 0
            else 0.0,
            "train_branch_rank_corr": round(acc["branch_corr_sum"] / collab_n, 5)
            if acc["collab_samples"] > 0
            else 0.0,
            "train_collab_gate": round(acc["collab_gate_sum"] / n_steps, 5),
            "loss_listwise_raw": round(acc["loss_lw_sum"] / n_steps, 5),
            "loss_llm_aux_raw": round(acc["loss_llm_aux_sum"] / n_steps, 5),
            "loss_collab_kd_raw": round(acc["loss_collab_kd_sum"] / n_steps, 5),
            "loss_slot_raw": round(acc["loss_slot_sum"] / n_steps, 5),
            "projector_scale": round(
                float(proj_module.scale.detach().float().item()), 5
            ),
            "projector_collab_weight_norm": round(
                float(proj_module.collab_head.weight.detach().float().norm().item()), 5
            ),
            "llm_score_head_weight_norm": round(
                float(proj_module.llm_score_out.weight.detach().float().norm().item()), 5
            ),
            "slot_bias_std": round(
                float(proj_module.slot_bias.detach().float().std().item()), 5
            ),
        }

        if self._projector_init_weight is not None:
            delta_norm = float(
                (proj_module.weight.detach().float().cpu() - self._projector_init_weight)
                .norm()
                .item()
            )
            res["projector_delta_norm"] = round(delta_norm, 5)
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
