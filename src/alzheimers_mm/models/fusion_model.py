from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel


class MultimodalAlzheimerModel(nn.Module):
    """Modern two-tower model with cross-attention and gated fusion."""

    def __init__(
        self,
        text_model_name: str,
        audio_model_name: str,
        fusion_dim: int = 256,
        fusion_heads: int = 4,
        dropout: float = 0.2,
        freeze_text_encoder: bool = False,
        freeze_audio_encoder: bool = False,
        use_mmse_head: bool = False,
    ) -> None:
        super().__init__()
        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        self.audio_encoder = AutoModel.from_pretrained(audio_model_name)
        self.use_mmse_head = use_mmse_head

        text_hidden = self.text_encoder.config.hidden_size
        audio_hidden = self.audio_encoder.config.hidden_size

        self.text_proj = nn.Linear(text_hidden, fusion_dim)
        self.audio_proj = nn.Linear(audio_hidden, fusion_dim)
        self.cross_attention = nn.MultiheadAttention(
            fusion_dim,
            num_heads=fusion_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.gate = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.GELU(),
            nn.Linear(fusion_dim, fusion_dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(fusion_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 1),
        )
        self.mmse_head = nn.Linear(fusion_dim, 1) if use_mmse_head else None

        if freeze_text_encoder:
            _freeze(self.text_encoder)
        if freeze_audio_encoder:
            _freeze(self.audio_encoder)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        audio_values: torch.Tensor,
        audio_attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        text_outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        audio_outputs = self.audio_encoder(
            input_values=audio_values,
            attention_mask=audio_attention_mask,
        )

        text_tokens = self.text_proj(text_outputs.last_hidden_state)
        audio_tokens = self.audio_proj(audio_outputs.last_hidden_state)

        text_summary = text_tokens[:, :1, :]
        attended_audio, _ = self.cross_attention(
            query=text_summary,
            key=audio_tokens,
            value=audio_tokens,
            need_weights=False,
        )
        text_vec = text_summary.squeeze(1)
        audio_vec = attended_audio.squeeze(1)

        gate = self.gate(torch.cat([text_vec, audio_vec], dim=-1))
        fused = gate * text_vec + (1.0 - gate) * audio_vec
        fused = self.norm(self.dropout(fused))

        output = {"logits": self.classifier(fused).squeeze(-1), "embedding": fused}
        if self.mmse_head is not None:
            output["mmse"] = self.mmse_head(fused).squeeze(-1)
        return output


def _freeze(module: nn.Module) -> None:
    for param in module.parameters():
        param.requires_grad = False
