from typing import List, Optional, Tuple
import torch
import torch.nn as nn


class _ProjectorWithCollabModule(nn.Module):
    """Calls `forward_with_collab` via `nn.Module.__call__` so all traced ONNX ops stay under `/projector/` (FP32-protected)."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    @property
    def weight(self) -> nn.Parameter:
        return self.inner.weight

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.inner.forward_with_collab(x)


class OnnxExportableQwenReranker(nn.Module):
    """
    Wraps the merged Qwen2 transformer backbone (`qwen_model.model`), the trained
    24->hidden_size GATv2 projector, and the candidate output projection head
    into a single loop-free, ONNX-traceable module.
    """

    def __init__(
        self,
        qwen_model: nn.Module,
        projector: Optional[nn.Module],
        emb_token_id: int,
        candidate_token_ids: List[int],
        include_ranker_embeddings: bool = True,
    ):
        super().__init__()
        self.backbone = qwen_model.model
        self._projector_returns_collab = (
            projector is not None and hasattr(projector, "forward_with_collab")
        )
        self.projector = (
            _ProjectorWithCollabModule(projector)
            if self._projector_returns_collab
            else projector
        )
        self.emb_token_id = int(emb_token_id)
        self.include_ranker_embeddings = include_ranker_embeddings
        self.num_emb_slots = 1 + len(candidate_token_ids)

        cand_ids_tensor = torch.tensor(candidate_token_ids, dtype=torch.long)
        self.register_buffer("candidate_token_ids", cand_ids_tensor, persistent=True)

        lm_head = qwen_model.get_output_embeddings()
        hidden_size = lm_head.weight.size(1)
        top_k = len(candidate_token_ids)
        has_slot_bias = (
            include_ranker_embeddings
            and projector is not None
            and hasattr(projector, "compute_slot_bias")
        )
        use_bias = (lm_head.bias is not None) or has_slot_bias

        self.candidate_head = nn.Linear(
            hidden_size,
            top_k,
            bias=use_bias,
            dtype=lm_head.weight.dtype,
            device=lm_head.weight.device,
        )
        with torch.no_grad():
            self.candidate_head.weight.copy_(
                torch.index_select(lm_head.weight, dim=0, index=cand_ids_tensor)
            )
            if use_bias:
                if lm_head.bias is not None:
                    self.candidate_head.bias.copy_(
                        torch.index_select(lm_head.bias, dim=0, index=cand_ids_tensor)
                    )
                else:
                    self.candidate_head.bias.zero_()
                if has_slot_bias:
                    slot_bias = projector.compute_slot_bias().detach().to(
                        device=self.candidate_head.bias.device,
                        dtype=self.candidate_head.bias.dtype,
                    )
                    self.candidate_head.bias.add_(slot_bias)

    def forward(
        self,
        input_ids: torch.Tensor,       # int64 [batch_size, seq_len] (left-padded)
        attention_mask: torch.Tensor,  # int64 [batch_size, seq_len]
        ranker_embs: torch.Tensor,     # float32 [batch_size, 1 + top_k, 24]
    ) -> torch.Tensor:                 # float32 [batch_size, top_k] log-probabilities
        inputs_embeds = self.backbone.embed_tokens(input_ids)

        collab_logits: Optional[torch.Tensor] = None
        if self.include_ranker_embeddings and self.projector is not None:
            embs_in = ranker_embs.to(dtype=self.projector.weight.dtype)
            if self._projector_returns_collab:
                projected_fp, collab_fp = self.projector(embs_in)
                projected = projected_fp.to(dtype=inputs_embeds.dtype)
                collab_logits = collab_fp.float()
            else:
                projected = self.projector(embs_in).to(dtype=inputs_embeds.dtype)
                if hasattr(self.projector, "compute_collab_logits"):
                    collab_logits = self.projector.compute_collab_logits(embs_in).float()

            mask = input_ids == self.emb_token_id
            slot_idx = (mask.long().cumsum(dim=1) - 1).clamp(
                min=0, max=self.num_emb_slots - 1
            )
            gather_idx = slot_idx.unsqueeze(-1).expand(-1, -1, projected.size(-1))
            gathered_embs = torch.gather(projected, dim=1, index=gather_idx)
            inputs_embeds = torch.where(
                mask.unsqueeze(-1), gathered_embs, inputs_embeds
            )

        position_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)

        backbone_outputs = self.backbone(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        )
        hidden_states = backbone_outputs[0]

        last_token_idx = inputs_embeds.size(1) - 1
        last_hidden = hidden_states[:, last_token_idx, :]

        cand_logits = self.candidate_head(last_hidden).float()
        if collab_logits is not None:
            cand_logits = cand_logits + collab_logits
        return torch.log_softmax(cand_logits, dim=-1)