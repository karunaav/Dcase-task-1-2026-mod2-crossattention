"""Token taps for Modification 2.

The ``lclap`` baseline hands the classifier a single fused vector:
``LAIONCLAPEmbeddingModel.forward`` concatenates one pooled audio embedding
with one pooled text embedding and calls ``.unsqueeze(1)``, so the
"embedding sequence" has length 1. Co-attention needs sequences on both
sides, so this module exposes two taps:

* **audio tokens** -- the per-window CLAP audio embeddings, taken before
  ``mean_segment_outputs`` collapses them. ``pack_segment_outputs`` (already
  in the repo) returns them as ``[B, W, 512]`` plus a padding mask.
* **text tokens** -- the CLAP RoBERTa per-token hidden states ``[B, L, 768]``,
  instead of the pooled projection that ``encode_text`` returns.

With Modification 1 in place, swap ``audio_tokens`` for the Mamba token
stream (``L = 32W``); the fusion module does not care which it receives.
"""

from __future__ import annotations

from typing import Any

import torch

from dcase2026_task1.models.audio_wrappers import (
    pack_segment_outputs,
    split_waveforms_into_segments,
)
from dcase2026_task1.models.clap import SUMMARY_METADATA_KEY, metadata_to_texts
from dcase2026_task1.models.lclap import LAIONCLAPBaseEncoder

ROBERTA_HIDDEN_DIM = 768


class LAIONCLAPTokenEncoder(LAIONCLAPBaseEncoder):
    """Returns token sequences for both modalities instead of pooled vectors."""

    audio_token_dim: int
    text_token_dim: int

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.audio_token_dim = self.audio_embedding_dim
        self.text_token_dim = ROBERTA_HIDDEN_DIM
        # Not used by the co-attention path, but kept so the object still
        # satisfies anything that reads ``output_dim``.
        self.output_dim = self.audio_embedding_dim + self.text_embedding_dim

    # ---------------------------------------------------------------- audio

    def audio_tokens(
        self,
        waveforms: torch.Tensor,
        padding_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-window audio embeddings ``[B, W, 512]`` and padding mask ``[B, W]``."""
        max_segment_samples = int(self.max_audio_seconds * self.sample_rate)
        segment_waveforms, _, segment_batch_indices = split_waveforms_into_segments(
            waveforms,
            padding_mask,
            max_segment_samples=max_segment_samples,
        )
        segment_embeddings = self._audio_embeddings_from_segments(segment_waveforms)
        return pack_segment_outputs(
            segment_embeddings,
            segment_batch_indices,
            batch_size=waveforms.shape[0],
        )

    # ----------------------------------------------------------------- text

    def text_tokens(
        self,
        metadata: list[dict[str, Any]] | None,
        *,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """RoBERTa per-token states ``[B, L, 768]`` and padding mask ``[B, L]``."""
        texts = metadata_to_texts(
            metadata,
            batch_size=batch_size,
            metadata_text_key=self.metadata_text_key,
        )
        model = getattr(self.clap_module, "model", None)
        tokenizer = getattr(self.clap_module, "tokenizer", None)
        text_branch = getattr(model, "text_branch", None)
        if model is None or tokenizer is None or text_branch is None:
            raise RuntimeError(
                "Co-attention fusion needs CLAP's RoBERTa text branch for per-token "
                "states, but clap_module.model.text_branch is unavailable. Check that "
                "the LAION-CLAP checkpoint loaded with a text branch "
                "(enable_text_branch), or fall back to --fusion-control-deep-mlp."
            )

        text_input = tokenizer(texts)
        input_ids = self._as_tensor(text_input["input_ids"], device=device)
        attention_mask = self._as_tensor(text_input["attention_mask"], device=device)
        if input_ids.ndim == 3:  # some tokenizers return [B, 1, L]
            input_ids = input_ids.squeeze(1)
            attention_mask = attention_mask.squeeze(1)

        branch_device = next(text_branch.parameters()).device
        outputs = text_branch(
            input_ids=input_ids.to(branch_device).long(),
            attention_mask=attention_mask.to(branch_device).long(),
        )
        hidden = getattr(outputs, "last_hidden_state", None)
        if hidden is None:
            hidden = outputs[0]
        hidden = hidden.to(device)

        padding_mask = attention_mask.to(device) == 0
        # An all-empty metadata string still tokenises to <s></s>; treat a
        # string with no content words as absent so the missing token fires.
        empty = torch.tensor(
            [len(text.strip()) == 0 for text in texts],
            dtype=torch.bool,
            device=device,
        )
        padding_mask = padding_mask | empty.unsqueeze(1)
        return hidden, padding_mask

    # --------------------------------------------------------------- joined

    def forward_tokens(
        self,
        waveforms: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        metadata: list[dict[str, Any]] | None = None,
    ) -> dict[str, torch.Tensor]:
        audio_tokens, audio_padding_mask = self.audio_tokens(waveforms, padding_mask)
        text_tokens, text_padding_mask = self.text_tokens(
            metadata,
            batch_size=waveforms.shape[0],
            device=waveforms.device,
        )
        return {
            "audio_tokens": audio_tokens,
            "audio_padding_mask": audio_padding_mask,
            "text_tokens": text_tokens,
            "text_padding_mask": text_padding_mask,
        }

    def forward(
        self,
        waveforms: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        metadata: list[dict[str, Any]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Baseline-compatible path, so this encoder is a drop-in replacement."""
        audio_embeddings = self._audio_embeddings(waveforms, padding_mask)
        text_embeddings = self._text_embeddings(
            metadata,
            batch_size=waveforms.shape[0],
            device=waveforms.device,
        )
        embeddings = torch.cat([audio_embeddings, text_embeddings], dim=-1).unsqueeze(1)
        return embeddings, self._single_token_padding_mask(
            batch_size=waveforms.shape[0],
            device=waveforms.device,
        )


__all__ = ["LAIONCLAPTokenEncoder", "ROBERTA_HIDDEN_DIM"]
