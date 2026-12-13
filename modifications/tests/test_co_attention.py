"""Tests for Modification 2. Run: python -m pytest modifications/tests -q"""

from __future__ import annotations

import torch

from modifications.co_attention import CoAttentionFusion, DeepMLPFusionControl

AUDIO_DIM, TEXT_DIM, D_MODEL = 512, 768, 256
BATCH, L_AUDIO, L_TEXT = 4, 6, 11


def _streams():
    torch.manual_seed(0)
    audio = torch.randn(BATCH, L_AUDIO, AUDIO_DIM)
    text = torch.randn(BATCH, L_TEXT, TEXT_DIM)
    audio_mask = torch.zeros(BATCH, L_AUDIO, dtype=torch.bool)
    audio_mask[0, 4:] = True
    text_mask = torch.zeros(BATCH, L_TEXT, dtype=torch.bool)
    text_mask[1, 3:] = True
    text_mask[2, :] = True  # empty metadata
    return audio, text, audio_mask, text_mask


def _fusion(**kwargs):
    return CoAttentionFusion(AUDIO_DIM, TEXT_DIM, d_model=D_MODEL, n_layers=2,
                             n_heads=4, **kwargs)


def test_output_shape_and_finiteness():
    audio, text, am, tm = _streams()
    fusion = _fusion().eval()
    out = fusion(audio, text, audio_padding_mask=am, text_padding_mask=tm)
    assert out.shape == (BATCH, D_MODEL)
    assert torch.isfinite(out).all()


def test_single_window_clip():
    _, text, _, tm = _streams()
    fusion = _fusion().eval()
    out = fusion(torch.randn(BATCH, 1, AUDIO_DIM), text, text_padding_mask=tm)
    assert out.shape == (BATCH, D_MODEL)


def test_every_parameter_receives_gradient():
    audio, text, am, tm = _streams()
    fusion = _fusion(modality_dropout=1.0).train()
    torch.manual_seed(3)
    fusion(audio, text, audio_padding_mask=am, text_padding_mask=tm).sum().backward()
    missing = [name for name, p in fusion.named_parameters() if p.grad is None]
    assert not missing, f"no gradient for {missing}"


def test_eval_is_deterministic_and_training_is_not():
    audio, text, am, tm = _streams()
    fusion = _fusion().eval()
    first = fusion(audio, text, audio_padding_mask=am, text_padding_mask=tm)
    second = fusion(audio, text, audio_padding_mask=am, text_padding_mask=tm)
    assert torch.allclose(first, second)

    fusion.train()
    torch.manual_seed(1)
    a = fusion(audio, text, audio_padding_mask=am, text_padding_mask=tm)
    b = fusion(audio, text, audio_padding_mask=am, text_padding_mask=tm)
    assert not torch.allclose(a, b)


def test_missing_token_changes_the_output():
    """The deck's mechanism check: forcing a stream must move the logits."""
    audio, text, am, tm = _streams()
    fusion = _fusion().eval()
    head = torch.nn.Linear(D_MODEL, 23)
    with torch.no_grad():
        base = head(fusion(audio, text, audio_padding_mask=am, text_padding_mask=tm))
        no_text = head(fusion(audio, text, audio_padding_mask=am,
                              text_padding_mask=tm, force_missing_text=True))
        no_audio = head(fusion(audio, text, audio_padding_mask=am,
                               text_padding_mask=tm, force_missing_audio=True))
    assert (base - no_text).abs().mean() > 1e-4
    assert (base - no_audio).abs().mean() > 1e-4


def test_empty_metadata_uses_the_missing_token():
    """Sample 2 has an all-padded text stream, so forcing text must not change it."""
    audio, text, am, tm = _streams()
    fusion = _fusion().eval()
    with torch.no_grad():
        base = fusion(audio, text, audio_padding_mask=am, text_padding_mask=tm)
        forced = fusion(audio, text, audio_padding_mask=am,
                        text_padding_mask=tm, force_missing_text=True)
    assert torch.allclose(base[2], forced[2], atol=1e-5)
    assert not torch.allclose(base[0], forced[0], atol=1e-5)


def test_control_matches_capacity():
    """The falsifier control must be within 0.5% of the co-attention path."""
    fusion = _fusion()
    control = DeepMLPFusionControl(AUDIO_DIM, TEXT_DIM, d_model=D_MODEL,
                                   hidden_dim=712, n_layers=2)
    n_fusion = sum(p.numel() for p in fusion.parameters())
    n_control = sum(p.numel() for p in control.parameters())
    assert abs(n_control - n_fusion) / n_fusion < 0.005, (n_fusion, n_control)


def test_control_runs():
    audio, text, am, tm = _streams()
    control = DeepMLPFusionControl(AUDIO_DIM, TEXT_DIM, d_model=D_MODEL,
                                  hidden_dim=712, n_layers=2).eval()
    out = control(audio, text, audio_padding_mask=am, text_padding_mask=tm)
    assert out.shape == (BATCH, D_MODEL)
    assert torch.isfinite(out).all()
