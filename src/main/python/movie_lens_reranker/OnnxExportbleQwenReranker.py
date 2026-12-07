from typing import Optional, Tuple
import torch
import torch.nn as nn


class _ProjectorWithCollabModule(nn.Module):
    """Wraps `forward_with_collab` via `nn.Module.__call__` so traced ONNX ops stay under `/projector/` (FP32-protected)."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    @property
    def weight(self) -> nn.Parameter:
        return self.inner.weight

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.inner.forward_with_collab(x)


class _PerCandidateReadoutHead(nn.Module):
    """
    Per-candidate DeepSets readout head stored at `self.candidate_head` so traced ONNX ops
    stay under `/candidate_head/` (FP32-protected and excluded from quantization).
    Pre-folds zero-centered `slot_bias` as a static FP32 buffer.
    """

    def __init__(self, projector: nn.Module, num_candidates: int):
        super().__init__()
        self.llm_norm = projector.llm_norm
        self.llm_fc1 = projector.llm_fc1
        self.llm_act = projector.llm_act
        self.llm_score_out = projector.llm_score_out
        sb = projector.compute_slot_bias().detach().float().view(1, num_candidates)
        self.register_buffer("slot_bias_buf", sb, persistent=True)

    def forward(self, cand_hidden: torch.Tensor) -> torch.Tensor:
        z = self.llm_act(self.llm_fc1(self.llm_norm(cand_hidden.float())))
        z_mean = z.mean(dim=1, keepdim=True)
        z_ctx = torch.cat([z, z - z_mean], dim=-1)
        raw = self.llm_score_out(z_ctx).squeeze(-1)
        return (raw - raw.mean(dim=-1, keepdim=True)) + self.slot_bias_buf


class OnnxExportableQwenReranker(nn.Module):
    """
    Wraps the merged Qwen2 transformer backbone (`qwen_model.model`, dropping `lm_head`),
    the Stage-2 GATv2 projector + collaborative head, and the per-candidate readout head
    into a single loop-free, ONNX-traceable module:
      Inputs:  input_ids [B, S], attention_mask [B, S], ranker_embs [B, 1+K, 24]
      Output:  candidate_log_probs [B, K]
    """

    def __init__(
        self,
        qwen_model: nn.Module,
        projector: nn.Module,
        emb_token_id: int,
        top_k: int,
        include_ranker_embeddings: bool = True,
    ):
        super().__init__()
        self.backbone = qwen_model.model
        self.emb_token_id = int(emb_token_id)
        self.include_ranker_embeddings = bool(include_ranker_embeddings)
        self.top_k = int(top_k)
        self.num_emb_slots = 1 + self.top_k

        self.projector: Optional[nn.Module] = (
            _ProjectorWithCollabModule(projector)
            if self.include_ranker_embeddings
            else None
        )
        self.candidate_head = _PerCandidateReadoutHead(projector, self.top_k)

        cand_slot_ids = torch.arange(1, 1 + self.top_k, dtype=torch.long).view(
            1, self.top_k, 1
        )
        self.register_buffer("cand_slot_ids", cand_slot_ids, persistent=True)

    def forward(
        self,
        input_ids: torch.Tensor,       # int64 [batch_size, seq_len] (left-padded)
        attention_mask: torch.Tensor,  # int64 [batch_size, seq_len]
        ranker_embs: torch.Tensor,     # float32 [batch_size, 1 + top_k, 24]
    ) -> torch.Tensor:                 # float32 [batch_size, top_k] log-probabilities
        inputs_embeds = self.backbone.embed_tokens(input_ids)
        mask = input_ids == self.emb_token_id
        slot_cumsum = mask.long().cumsum(dim=1) - 1

        collab_logits: Optional[torch.Tensor] = None
        if self.include_ranker_embeddings and self.projector is not None:
            embs_in = ranker_embs.to(dtype=self.projector.weight.dtype)
            projected_fp, collab_fp = self.projector(embs_in)
            projected = projected_fp.to(dtype=inputs_embeds.dtype)
            collab_logits = collab_fp.float()

            slot_idx = slot_cumsum.clamp(min=0, max=self.num_emb_slots - 1)
            gather_idx = slot_idx.unsqueeze(-1).expand(-1, -1, projected.size(-1))
            gathered_embs = torch.gather(projected, dim=1, index=gather_idx)
            inputs_embeds = torch.where(
                mask.unsqueeze(-1), gathered_embs, inputs_embeds
            )

        position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)

        hidden_states = self.backbone(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        )[0]

        # Extract candidate hidden states at end-of-line `<|vision_pad|>` slots `1..K`
        cand_match = mask.unsqueeze(1) & (
            slot_cumsum.unsqueeze(1) == self.cand_slot_ids
        )
        cand_pos = cand_match.long().argmax(dim=-1)
        cand_gather_idx = cand_pos.unsqueeze(-1).expand(
            -1, -1, hidden_states.size(-1)
        )
        cand_hidden = torch.gather(hidden_states, dim=1, index=cand_gather_idx)

        cand_logits = self.candidate_head(cand_hidden).float()
        if collab_logits is not None:
            cand_logits = cand_logits + collab_logits
        return torch.log_softmax(cand_logits, dim=-1)
