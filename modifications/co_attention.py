"""Modification 2: cross-attention fusion replacing concatenate-then-MLP.

Two bidirectional cross-modal layers let audio tokens and metadata-text tokens
attend to each other directly, then the fused audio stream is attention-pooled
into a single feature for the shared classification head.

The GPT/LLM class prior is deliberately NOT an input here: this path is
orthogonal to the baseline's existing with/without-prior comparison.
"""

from __future__ import annotations

import torch
from torch import nn


def _masked_softmax_pool(
    tokens: torch.Tensor,
    scores: torch.Tensor,
    padding_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Attention-pool ``tokens`` [B, L, D] with logits ``scores`` [B, L, 1]."""
    if padding_mask is not None:
        scores = scores.masked_fill(padding_mask.unsqueeze(-1), torch.finfo(scores.dtype).min)
    weights = torch.softmax(scores, dim=1)
    return (weights * tokens).sum(dim=1)


class CoAttentionLayer(nn.Module):
    """One bidirectional cross-attention layer: audio<->text, both directions."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        ffn_mult: int = 2,
        *,
        update_text: bool = True,
    ) -> None:
        super().__init__()
        # Only the audio stream is pooled for the classifier, so in the final
        # layer the text-side update is never read: those parameters would
        # receive no gradient. ``update_text=False`` drops them. Text is still
        # used as keys/values for the audio update in that layer.
        self.update_text = update_text
        self.audio_from_text = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm_audio_attn = nn.LayerNorm(d_model)
        self.norm_text_attn = nn.LayerNorm(d_model)
        self.norm_audio_ffn = nn.LayerNorm(d_model)
        self.ffn_audio = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
        )
        if update_text:
            self.text_from_audio = nn.MultiheadAttention(
                d_model, n_heads, dropout=dropout, batch_first=True
            )
            self.norm_text_ffn = nn.LayerNorm(d_model)
            self.ffn_text = nn.Sequential(
                nn.Linear(d_model, d_model * ffn_mult),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * ffn_mult, d_model),
            )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        audio: torch.Tensor,
        text: torch.Tensor,
        audio_padding_mask: torch.Tensor | None,
        text_padding_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Pre-norm residual cross-attention, both directions, computed from the
        # same inputs so neither direction sees the other's update this layer.
        audio_normed = self.norm_audio_attn(audio)
        text_normed = self.norm_text_attn(text)

        audio_delta, _ = self.audio_from_text(
            audio_normed, text_normed, text_normed,
            key_padding_mask=text_padding_mask, need_weights=False,
        )
        audio = audio + self.dropout(audio_delta)
        audio = audio + self.dropout(self.ffn_audio(self.norm_audio_ffn(audio)))

        if self.update_text:
            text_delta, _ = self.text_from_audio(
                text_normed, audio_normed, audio_normed,
                key_padding_mask=audio_padding_mask, need_weights=False,
            )
            text = text + self.dropout(text_delta)
            text = text + self.dropout(self.ffn_text(self.norm_text_ffn(text)))
        return audio, text


class CoAttentionFusion(nn.Module):
    """Mod. 2 fusion module.

    Parameters
    ----------
    audio_dim, text_dim
        Incoming token widths (e.g. 512 and 768 for LAION-CLAP / RoBERTa).
    d_model
        Shared fusion width; 256 in the proposal.
    n_layers
        Number of bidirectional co-attention layers; 2 in the proposal.
    modality_dropout
        Probability, per sample and per stream, of replacing a whole stream
        with its learned missing token during training.
    """

    def __init__(
        self,
        audio_dim: int,
        text_dim: int,
        *,
        d_model: int = 256,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.1,
        modality_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}.")
        self.d_model = d_model
        self.output_dim = d_model
        self.modality_dropout = float(modality_dropout)

        self.audio_proj = nn.Linear(audio_dim, d_model)
        self.text_proj = nn.Linear(text_dim, d_model)
        self.audio_in_norm = nn.LayerNorm(d_model)
        self.text_in_norm = nn.LayerNorm(d_model)

        # One learned vector per stream. Replaces a whole stream when modality
        # dropout fires or the metadata is empty. Not a stage in the path.
        self.missing_audio = nn.Parameter(torch.zeros(1, 1, d_model))
        self.missing_text = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.missing_audio, std=0.02)
        nn.init.normal_(self.missing_text, std=0.02)

        self.layers = nn.ModuleList(
            CoAttentionLayer(
                d_model, n_heads, dropout,
                update_text=False,
            )
            for index in range(n_layers)
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.pool_score = nn.Linear(d_model, 1)

    def _replace_stream(
        self,
        tokens: torch.Tensor,
        padding_mask: torch.Tensor | None,
        missing: torch.Tensor,
        replace: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Swap whole streams for ``missing`` where ``replace`` [B] is True."""
        if not bool(replace.any()):
            return tokens, padding_mask
        replace_b11 = replace.view(-1, 1, 1)
        tokens = torch.where(replace_b11, missing.to(tokens.dtype).expand_as(tokens), tokens)
        if padding_mask is not None:
            # The missing token occupies position 0 and is always visible.
            keep = torch.zeros_like(padding_mask)
            keep[:, 1:] = True
            padding_mask = torch.where(replace.view(-1, 1), keep, padding_mask)
        return tokens, padding_mask

    def forward(
        self,
        audio_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        *,
        audio_padding_mask: torch.Tensor | None = None,
        text_padding_mask: torch.Tensor | None = None,
        force_missing_audio: bool = False,
        force_missing_text: bool = False,
    ) -> torch.Tensor:
        """Returns the fused feature [B, d_model].

        ``force_missing_*`` drives the mechanism check: forcing one stream to
        its missing token and measuring the change in output logits.
        """
        audio = self.audio_in_norm(self.audio_proj(audio_tokens))
        text = self.text_in_norm(self.text_proj(text_tokens))
        batch = audio.shape[0]
        device = audio.device

        # A stream whose every position is padded carries no information:
        # treat it as absent (this is how empty metadata arrives).
        drop_audio = torch.zeros(batch, dtype=torch.bool, device=device)
        drop_text = torch.zeros(batch, dtype=torch.bool, device=device)
        if audio_padding_mask is not None:
            drop_audio |= audio_padding_mask.all(dim=1)
        if text_padding_mask is not None:
            drop_text |= text_padding_mask.all(dim=1)

        if self.training and self.modality_dropout > 0.0:
            fire_a = torch.rand(batch, device=device) < self.modality_dropout
            fire_t = torch.rand(batch, device=device) < self.modality_dropout
            # Never drop both streams for the same sample.
            both = fire_a & fire_t
            fire_t = fire_t & ~both
            drop_audio |= fire_a
            drop_text |= fire_t

        if force_missing_audio:
            drop_audio |= torch.ones(batch, dtype=torch.bool, device=device)
        if force_missing_text:
            drop_text |= torch.ones(batch, dtype=torch.bool, device=device)

        audio, audio_padding_mask = self._replace_stream(
            audio, audio_padding_mask, self.missing_audio, drop_audio
        )
        text, text_padding_mask = self._replace_stream(
            text, text_padding_mask, self.missing_text, drop_text
        )

        for layer in self.layers:
            audio, text = layer(audio, text, audio_padding_mask, text_padding_mask)

        audio = self.out_norm(audio)
        return _masked_softmax_pool(audio, self.pool_score(audio), audio_padding_mask)


class DeepMLPFusionControl(nn.Module):
    """Falsifier control: matched-capacity deep MLP, no cross-attention.

    Takes the same two streams, mean-pools each, concatenates, and runs a deep
    MLP. If this matches CoAttentionFusion within the stated tolerance, the
    gain is capacity rather than cross-modal attention.
    """

    def __init__(
        self,
        audio_dim: int,
        text_dim: int,
        *,
        d_model: int = 256,
        hidden_dim: int = 712,
        n_layers: int = 2,
        dropout: float = 0.1,
        modality_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.output_dim = d_model
        self.modality_dropout = float(modality_dropout)
        self.audio_proj = nn.Linear(audio_dim, d_model)
        self.text_proj = nn.Linear(text_dim, d_model)
        self.missing_audio = nn.Parameter(torch.zeros(1, d_model))
        self.missing_text = nn.Parameter(torch.zeros(1, d_model))
        nn.init.normal_(self.missing_audio, std=0.02)
        nn.init.normal_(self.missing_text, std=0.02)

        layers: list[nn.Module] = []
        current = d_model * 2
        for _ in range(n_layers):
            layers += [nn.Linear(current, hidden_dim), nn.GELU(), nn.Dropout(dropout)]
            current = hidden_dim
        layers.append(nn.Linear(current, d_model))
        self.mlp = nn.Sequential(*layers)

    @staticmethod
    def _pool(tokens: torch.Tensor, padding_mask: torch.Tensor | None) -> torch.Tensor:
        if padding_mask is None:
            return tokens.mean(dim=1)
        valid = (~padding_mask).unsqueeze(-1).to(tokens.dtype)
        return (tokens * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

    def forward(
        self,
        audio_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        *,
        audio_padding_mask: torch.Tensor | None = None,
        text_padding_mask: torch.Tensor | None = None,
        force_missing_audio: bool = False,
        force_missing_text: bool = False,
    ) -> torch.Tensor:
        audio = self.audio_proj(self._pool(audio_tokens, audio_padding_mask))
        text = self.text_proj(self._pool(text_tokens, text_padding_mask))
        batch = audio.shape[0]
        device = audio.device

        drop_audio = torch.zeros(batch, dtype=torch.bool, device=device)
        drop_text = torch.zeros(batch, dtype=torch.bool, device=device)
        if audio_padding_mask is not None:
            drop_audio |= audio_padding_mask.all(dim=1)
        if text_padding_mask is not None:
            drop_text |= text_padding_mask.all(dim=1)
        if self.training and self.modality_dropout > 0.0:
            fire_a = torch.rand(batch, device=device) < self.modality_dropout
            fire_t = torch.rand(batch, device=device) < self.modality_dropout
            both = fire_a & fire_t
            drop_audio |= fire_a
            drop_text |= fire_t & ~both
        if force_missing_audio:
            drop_audio |= True
        if force_missing_text:
            drop_text |= True

        audio = torch.where(drop_audio.unsqueeze(-1), self.missing_audio.to(audio.dtype), audio)
        text = torch.where(drop_text.unsqueeze(-1), self.missing_text.to(text.dtype), text)
        return self.mlp(torch.cat([audio, text], dim=-1))


__all__ = ["CoAttentionFusion", "CoAttentionLayer", "DeepMLPFusionControl"]
