# Cross-attention fusion for DCASE 2026 Task 1

Modification 2 for the CP-JKU stage-1 system. The baseline mean-pools the CLAP
audio and text embeddings into one vector each, concatenates them, and runs an
MLP. This replaces that with two cross-attention layers in which audio tokens
query metadata-text tokens, followed by learned attention pooling over the audio
stream. The LLM class prior is not an input to this path.

Built on [CPJKU/dcase2026-task1](https://github.com/OptimusPrimus/dcase2026-task1).
`apply_mod2.py` patches their `training.py`; `token_taps.py` subclasses their
LAION-CLAP encoder to expose per-window audio embeddings and RoBERTa per-token
states, which the baseline does not surface.

CS-GY 6933 Machine Listening, NYU Tandon.

## What this found

1. **Cross-attention beats the baseline fusion** by 0.0080 hF at matched
   settings (0.7627 vs 0.7547, three seeds, non-overlapping ranges).
2. **Training budget was the confound.** At 12 epochs cross-attention looked
   0.043 *worse*; at 30 it leads. The modification converges more slowly than
   the MLP it replaces.
3. **CP-JKU's learning rate does not transfer.** Their 4e-6 is tuned for the
   full multi-stage pipeline; 3e-5 (the `training.py` default) is better for
   stage-1-only training, and at 4e-6 the two architectures are tied.
4. **The 256-dim projection was a bottleneck.** Widening to 512 gave the single
   largest gain of any change tried: 0.7686, the best result here.
5. **Attention is doing the work, not capacity.** A parameter-matched MLP with
   no attention (within 0.11%) scored 0.237 below cross-attention.
6. **The LLM class prior hurt** at a 12-epoch budget, by 0.017 hF.

## Results

Hierarchical F1 on BSD10k, three seeds (865021, 327521, 22282) unless noted,
batch size 18, NVIDIA L40S. Arms within a block differ only in the fusion stage.

### 30 epochs, learning rate 4e-6 (CP-JKU's sweep value)

| Arm | Seeds | Mean |
|---|---|---|
| Baseline, no prior | 0.760, 0.757, 0.755 | **0.7573** |
| Cross-attention | 0.7552, 0.7536, 0.7581 | **0.7556** |

The two are tied — 0.0017 apart, inside the seed spread.

### 30 epochs, learning rate 3e-5

| Arm | Seeds | Mean | SD |
|---|---|---|---|
| Cross-attention | 0.7610, 0.7630, 0.7640 | **0.7627** | 0.0015 |
| Baseline, no prior | 0.7542, 0.7558, 0.7540 | **0.7547** | 0.0010 |

Cross-attention leads by 0.0080. The seed ranges do not overlap: the
cross-attention minimum (0.7610) is above the baseline maximum (0.7558). 3e-5 is the
`training.py` default; 4e-6 comes from CP-JKU's sweep for their full
multi-stage pipeline and transfers poorly to stage-1-only training.

### Single-seed probes, 30 epochs

| Config | hF |
|---|---|
| Cross-attention, 512-dim fusion, 3e-5 | **0.7686** |
| Cross-attention, 256-dim fusion, 1e-5 | 0.763 |

Widening the fusion from 256 to 512 gave the largest single gain. The baseline
concatenates at 1024, so the original 256 projection was a bottleneck the
baseline did not have — removing it also removes that confound.

### 12 epochs, learning rate 4e-6

| Arm | Mean |
|---|---|
| Baseline, no prior | 0.7101 |
| Baseline + LLM prior | 0.6933 |
| Cross-attention | 0.6670 |
| Matched control | 0.4296 |

At this budget cross-attention appeared 0.043 behind the baseline. Extending to
30 epochs closed the gap entirely, so that deficit measured training budget
rather than architecture. Reported here because the capacity control was only
run at this budget.

**The matched control is the falsifier.** It sees the same two streams,
mean-pooled, through a deep MLP with no attention, at 1,384,144 parameters
against the fusion module's 1,385,729 -- a 0.11% difference. It scored 0.237
below cross-attention, so the mechanism is doing work that equivalent capacity
alone does not.

### Reproducibility

Two independent submissions of the same configuration produced identical
hierarchical F1 to 16 significant figures (0.7541907429695129). Seeding is fully
deterministic.

### Limitations

The audio side carries one token per 10-second window, so clips yield 1-3 audio
tokens. The proposal draws these from Modification 1 (a Mamba encoder,
`L = 32W`), which is not implemented here. `token_taps.py` is agnostic to the
source -- swapping in a denser stream is a one-line change.

The 0.7686 result is a single seed. The three-seed 3e-5 comparison is the
headline; treat the 512-dim figure as a promising observation.

No arm uses the BSD35k-CS pseudo-label stages that CP-JKU's published results
depend on, so none of these numbers are comparable to the challenge leaderboard.

## What to try next

Ordered by expected gain per GPU-hour.

| Change | Rationale | Cost |
|---|---|---|
| Three seeds at 512-dim | The best result is one seed; this makes it citable | 35 min |
| 512-dim combined with 1e-5 | Both beat the 256/3e-5 config separately | 35 min |
| Seed ensembling | Averaging logits across seeds typically adds 0.01-0.02 | no training |
| Hierarchy-aware loss | The metric is hierarchical; training uses flat cross-entropy over 23 classes that nest under 5 groups | a few hours |
| Mixup / SpecAugment | Standard for DCASE audio tasks; train accuracy reached 0.864 against 0.728 validation, so there is room | a few hours |
| BSD35k-CS pseudo-label stages | Where CP-JKU's published numbers come from; stage 1 alone cannot match them | a day, 35 GB download |
| Modification 1 (Mamba tokens) | Fixes the 1-3 audio token limit; helps this modification specifically | substantial |

## Use

From the Torch login node, in the repo:

```bash
unzip -o xattn.zip
bash run.sh
```

`run.sh` checks the environment, installs the files, patches `training.py` if
needed, and submits both experimental arms. Re-running is safe.

```bash
bash collect_results.sh
```

Unit tests, inside the container:

```bash
cd .. && ./sing
bash dcase2026-task1/run_tests.sh
```

## Job scripts

| File | Arm |
|---|---|
| `xattn_coattention.sbatch` | cross-attention, 4e-6 |
| `xattn_control.sbatch` | matched deep MLP, no attention |
| `baseline.sbatch` | CP-JKU fusion with LLM prior |
| `baseline_noprior.sbatch` | CP-JKU fusion without the prior |
| `xattn_hi3.sbatch` | cross-attention, 3e-5, 3 seeds |
| `baseline_noprior_hi3.sbatch` | baseline, 3e-5, 3 seeds |
| `xattn_512.sbatch` | cross-attention, 512-dim fusion |
| `xattn_1e5.sbatch` | cross-attention, 1e-5 |

`--account` is hardcoded; change it for your own Slurm project.

## Files

| File | Purpose |
|---|---|
| `modifications/co_attention.py` | `CoAttentionFusion`, `DeepMLPFusionControl` |
| `modifications/token_taps.py` | `LAIONCLAPTokenEncoder` -- exposes token sequences |
| `modifications/tests/test_co_attention.py` | 8 CPU tests |
| `apply_mod2.py` | Patches `training.py`; idempotent, writes a `.bak` |
| `results_12epoch.txt`, `results_30epoch.txt` | Raw per-run numbers |

## Flags added to training.py

`--use-co-attention-fusion`, `--co-attention-dim` (256), `--co-attention-layers`
(2), `--co-attention-heads` (4), `--modality-dropout` (0.1),
`--fusion-control-deep-mlp`, `--fusion-control-hidden-dim` (712),
`--fusion-control-layers` (2).

The flag names keep a `co-attention` prefix from an earlier revision; the
architecture is cross-attention. `--use-co-attention-fusion` and
`--use-llm-prior-embedding-fusion` are mutually exclusive and raise if combined.

## A note on the architecture

An earlier revision updated both streams at every layer -- true co-attention.
Because only the audio stream is pooled for the classifier, the final layer's
text update was computed and discarded: roughly 527,000 parameters receiving no
gradient. The current version updates audio only; text still serves as keys and
values. `test_every_parameter_receives_gradient` guards against the regression.

## Undo

```bash
mv src/dcase2026_task1/experiments/training.py.mod2.bak \
   src/dcase2026_task1/experiments/training.py
```
<img width="1266" height="1067" alt="image" src="https://github.com/user-attachments/assets/12f9e342-dd1a-4563-8235-d540c935c8d5" />
