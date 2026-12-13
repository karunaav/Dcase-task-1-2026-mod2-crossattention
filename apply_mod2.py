#!/usr/bin/env python3
"""Apply Modification 2 (co-attention fusion) to CP-JKU's training.py.

Idempotent: running it twice is a no-op. Writes training.py.mod2.bak first.

    python apply_mod2.py src/dcase2026_task1/experiments/training.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARKER = "# --- mod2:co-attention ---"

IMPORTS = f'''{MARKER}
def _build_mod2_fusion(args, encoder):
    """Build the Mod. 2 fusion module and promote the encoder to expose tokens."""
    from modifications.co_attention import CoAttentionFusion, DeepMLPFusionControl
    from modifications.token_taps import LAIONCLAPTokenEncoder

    if not hasattr(encoder, "forward_tokens"):
        # Rebind the class so the already-loaded CLAP module is reused as-is.
        if not isinstance(encoder, LAIONCLAPTokenEncoder.__bases__[0]):
            raise RuntimeError(
                "--use-co-attention-fusion currently supports the lclap encoders only; "
                f"got {{type(encoder).__name__}}."
            )
        encoder.__class__ = LAIONCLAPTokenEncoder
        encoder.audio_token_dim = encoder.audio_embedding_dim
        encoder.text_token_dim = 768

    factory = DeepMLPFusionControl if args.fusion_control_deep_mlp else CoAttentionFusion
    kwargs = dict(
        d_model=args.co_attention_dim,
        dropout=args.head_dropout,
        modality_dropout=args.modality_dropout,
    )
    if args.fusion_control_deep_mlp:
        kwargs.update(hidden_dim=args.fusion_control_hidden_dim,
                      n_layers=args.fusion_control_layers)
    else:
        kwargs.update(n_layers=args.co_attention_layers,
                      n_heads=args.co_attention_heads)
    return factory(encoder.audio_token_dim, encoder.text_token_dim, **kwargs)


'''

ARGS = f'''    {MARKER}
    parser.add_argument(
        "--use-co-attention-fusion",
        action="store_true",
        help=(
            "Modification 2: replace concatenate-then-MLP with two bidirectional "
            "cross-modal layers over audio and metadata-text tokens. The LLM class "
            "prior is not an input to this path."
        ),
    )
    parser.add_argument("--co-attention-dim", type=int, default=256)
    parser.add_argument("--co-attention-layers", type=int, default=2)
    parser.add_argument("--co-attention-heads", type=int, default=4)
    parser.add_argument(
        "--modality-dropout",
        type=float,
        default=0.1,
        help="Per-sample, per-stream probability of replacing a stream with its "
             "learned missing token during training.",
    )
    parser.add_argument(
        "--fusion-control-deep-mlp",
        action="store_true",
        help="Falsifier control: matched-capacity deep MLP over mean-pooled streams, "
             "no cross-attention.",
    )
    parser.add_argument("--fusion-control-hidden-dim", type=int, default=718)
    parser.add_argument("--fusion-control-layers", type=int, default=3)
'''

INIT_ANCHOR = """            self.dropout = torch.nn.Dropout(args.head_dropout)
            self.use_llm_prior_embedding_fusion = args.use_llm_prior_embedding_fusion
            if self.use_llm_prior_embedding_fusion:"""

INIT_NEW = f"""            self.dropout = torch.nn.Dropout(args.head_dropout)
            {MARKER}
            self.use_co_attention_fusion = args.use_co_attention_fusion
            if self.use_co_attention_fusion:
                if args.use_llm_prior_embedding_fusion:
                    raise ValueError(
                        "--use-co-attention-fusion and --use-llm-prior-embedding-fusion "
                        "are mutually exclusive: the GPT prior is kept out of the Mod. 2 "
                        "path by design."
                    )
                self.co_attention_fusion = _build_mod2_fusion(args, self.embedding_model)
            else:
                self.co_attention_fusion = None
            self.use_llm_prior_embedding_fusion = args.use_llm_prior_embedding_fusion
            if self.use_co_attention_fusion:
                fusion_input_dim = self.co_attention_fusion.output_dim
                self.llm_class_embedding_bank = None
            elif self.use_llm_prior_embedding_fusion:"""

FWD_ANCHOR = """            embedding_sequence, embedding_padding_mask = self.embedding_model(
                waveforms,
                padding_mask,
                metadata=metadata,
            )
            audio_features = masked_mean_embedding_sequence("""

FWD_NEW = f"""            {MARKER}
            if self.use_co_attention_fusion:
                streams = self.embedding_model.forward_tokens(
                    waveforms,
                    padding_mask,
                    metadata=metadata,
                )
                fused_features = self.co_attention_fusion(
                    streams["audio_tokens"],
                    streams["text_tokens"],
                    audio_padding_mask=streams["audio_padding_mask"],
                    text_padding_mask=streams["text_padding_mask"],
                    force_missing_audio=force_missing_audio,
                    force_missing_text=force_missing_text,
                )
                return self.fusion_head(self.dropout(fused_features))

            embedding_sequence, embedding_padding_mask = self.embedding_model(
                waveforms,
                padding_mask,
                metadata=metadata,
            )
            audio_features = masked_mean_embedding_sequence("""

SIG_ANCHOR = """            metadata: list[dict[str, Any]] | None = None,
        ) -> Any:
            embedding_sequence, embedding_padding_mask = self.embedding_model("""

SIG_NEW = """            metadata: list[dict[str, Any]] | None = None,
            force_missing_audio: bool = False,
            force_missing_text: bool = False,
        ) -> Any:
            embedding_sequence, embedding_padding_mask = self.embedding_model("""

HP_ANCHOR = '                    "use_llm_prior_embedding_fusion": args.use_llm_prior_embedding_fusion,\n'
HP_NEW = (
    '                    "use_llm_prior_embedding_fusion": args.use_llm_prior_embedding_fusion,\n'
    '                    "use_co_attention_fusion": args.use_co_attention_fusion,\n'
    '                    "co_attention_dim": args.co_attention_dim,\n'
    '                    "co_attention_layers": args.co_attention_layers,\n'
    '                    "modality_dropout": args.modality_dropout,\n'
    '                    "fusion_control_deep_mlp": args.fusion_control_deep_mlp,\n'
)

PARSER_ANCHOR = "    return parser\n"


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    path = Path(sys.argv[1])
    text = path.read_text()

    if MARKER in text:
        print("Already patched; nothing to do.")
        return 0

    for name, anchor in (
        ("parser return", PARSER_ANCHOR),
        ("init", INIT_ANCHOR),
        ("forward signature", SIG_ANCHOR),
        ("forward body", FWD_ANCHOR),
        ("hyperparameters", HP_ANCHOR),
    ):
        if text.count(anchor) != 1:
            print(f"FAILED: anchor {name!r} found {text.count(anchor)} times, expected 1.")
            print("The upstream file has changed; patch the file by hand.")
            return 1

    shutil.copy2(path, path.with_suffix(path.suffix + ".mod2.bak"))

    text = text.replace(HP_ANCHOR, HP_NEW, 1)
    text = text.replace(PARSER_ANCHOR, ARGS + PARSER_ANCHOR, 1)
    text = text.replace(INIT_ANCHOR, INIT_NEW, 1)
    text = text.replace(SIG_ANCHOR, SIG_NEW, 1)
    text = text.replace(FWD_ANCHOR, FWD_NEW, 1)

    # Insert the helper just above build_prediction_head.
    helper_anchor = "def build_prediction_head(\n"
    if text.count(helper_anchor) != 1:
        print("FAILED: could not place the helper function.")
        return 1
    text = text.replace(helper_anchor, IMPORTS + helper_anchor, 1)

    path.write_text(text)
    print(f"Patched {path}")
    print(f"Backup at {path.with_suffix(path.suffix + '.mod2.bak')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
