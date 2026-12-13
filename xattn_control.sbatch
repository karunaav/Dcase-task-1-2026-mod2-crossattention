#!/bin/bash
#SBATCH -c 12
#SBATCH --mem 48GB
#SBATCH --time 4:00:00
#SBATCH --gres gpu:1
#SBATCH --job-name=xattn-ctl
#SBATCH --output logs/xattnctl.%A_%a.out
#SBATCH --account=torch_pr_1469_general
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=fk2496@nyu.edu
#SBATCH --array=0-2

set -euo pipefail

PROJECT=/scratch/fk2496/myproject
REPO=$PROJECT/dcase2026-task1
SEEDS=(865021 327521 22282)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}

cd "$REPO"

../sing << INNER
set -euo pipefail
export PYTHONPATH="$REPO"

python -m dcase2026_task1.experiments.training \
  --wandb-project=dcase2026-task1 \
  --wandb-mode=disabled \
  --embedding-model=lclap \
  --batch-size=18 \
  --use-co-attention-fusion \
  --co-attention-dim=256 \
  --fusion-control-deep-mlp \
  --fusion-control-hidden-dim=712 \
  --fusion-control-layers=2 \

  --modality-dropout=0.1 \
  --learning-rate=4e-6 \
  --weight-decay=0.01 \
  --warmup-epochs=1 \
  --lr-decay-start-epoch=1 \
  --min-learning-rate=0.0 \
  --max-epochs=12 \
  --seed=$SEED \
  --save-checkpoints
INNER
