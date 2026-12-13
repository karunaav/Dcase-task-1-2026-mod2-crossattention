# Cross-attention fusion (DCASE 2026 Task 1, CP-JKU stage 1)

Audio tokens query metadata-text tokens through two cross-attention layers.
Text is used as keys and values only; text representations are not updated.
The GPT/LLM class prior is not an input to this path.

## Use

Upload `xattn.zip` into `/scratch/fk2496/myproject/dcase2026-task1/`, then
from the Torch **login node** (prompt `[fk2496@torch-login-...]$`):

```bash
cd /scratch/fk2496/myproject/dcase2026-task1
unzip -o xattn.zip
bash run.sh
```

That installs the files, patches `training.py` if needed, and submits both
arms (3 seeds each, 12 epochs). Re-running is safe.

## Checking on it

```bash
squeue -u fk2496          # job states
bash collect_results.sh   # best hierarchical F1 per run
```

Optional unit tests, inside the container:

```bash
cd /scratch/fk2496/myproject && ./sing
bash dcase2026-task1/run_tests.sh
```

## What gets submitted

| File | Arm | Fusion parameters |
|---|---|---|
| `xattn_coattention.sbatch` | cross-attention | 1,385,729 |
| `xattn_control.sbatch` | matched deep MLP, no attention | 1,384,144 (-0.11%) |

Both run seeds 865021, 327521, 22282 at 12 epochs. Roughly 15 minutes per
run on an L40S; Slurm runs 4 concurrently and queues the rest.

The control is the falsifier. If it matches the cross-attention arm within
the tolerance stated in your proposal, the gain is capacity rather than
cross-modal attention.

## Files

| File | Purpose |
|---|---|
| `modifications/co_attention.py` | `CoAttentionFusion` and `DeepMLPFusionControl` |
| `modifications/token_taps.py` | `LAIONCLAPTokenEncoder` - exposes audio and text token sequences |
| `modifications/tests/test_co_attention.py` | 8 CPU tests |
| `apply_mod2.py` | Patches `training.py`; idempotent, writes a `.bak` |
| `run.sh` | Install + patch + submit |
| `run_tests.sh` | Tests, inside the container |
| `collect_results.sh` | Best hF per run |

## Flags added to training.py

`--use-co-attention-fusion`, `--co-attention-dim` (256), `--co-attention-layers`
(2), `--co-attention-heads` (4), `--modality-dropout` (0.1),
`--fusion-control-deep-mlp`, `--fusion-control-hidden-dim` (712),
`--fusion-control-layers` (2).

Names keep the `co-attention` prefix from the earlier revision; the
architecture is cross-attention. Cosmetic only.

`--use-co-attention-fusion` and `--use-llm-prior-embedding-fusion` are mutually
exclusive and raise if combined.

## Two things to know

**The audio tokens are per-window CLAP embeddings, not Mamba tokens.** Your
proposal takes `L_audio x 256` from Modification 1, which isn't implemented.
`token_taps.py` uses the repo's own `pack_segment_outputs` to expose one token
per 10-second window instead, so clips yield only 1-3 audio tokens. Expect a
smaller effect than the full design. When Mod. 1 lands, swap
`streams["audio_tokens"]`; the fusion module is agnostic to the source.

**Only the audio stream is pooled for the classifier.** This is why text is
never updated: a text update would be computed and discarded, and those
parameters would receive no gradient. In the earlier bidirectional version
that was about 527,000 dead parameters. `test_every_parameter_receives_gradient`
guards against it.

## Undo

```bash
cd /scratch/fk2496/myproject/dcase2026-task1
mv src/dcase2026_task1/experiments/training.py.mod2.bak \
   src/dcase2026_task1/experiments/training.py
```
