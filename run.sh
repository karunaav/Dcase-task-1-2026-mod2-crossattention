#!/bin/bash
# Installs the cross-attention modification and submits both arms.
# Run from the Torch LOGIN NODE (prompt: [fk2496@torch-login-...]$).
#
#   cd /scratch/fk2496/myproject/dcase2026-task1
#   unzip -o xattn.zip
#   bash run.sh
#
# Re-running is safe: files are overwritten, the patch is idempotent.

set -euo pipefail

REPO="${REPO:-/scratch/fk2496/myproject/dcase2026-task1}"
TRAINING="$REPO/src/dcase2026_task1/experiments/training.py"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "== checks =="
[ -d "$REPO" ]     || { echo "FAIL: repo not found at $REPO"; exit 1; }
[ -f "$TRAINING" ] || { echo "FAIL: training.py not found at $TRAINING"; exit 1; }
[ -x "$REPO/../sing" ] || { echo "FAIL: ../sing not found next to the repo"; exit 1; }
command -v sbatch >/dev/null || {
  echo "FAIL: no sbatch. You are inside the container or on your Mac."
  echo "      Run this from the Torch login node."; exit 1; }
[ -d "$REPO/data/BSD10k/audio" ] || echo "WARN: data/BSD10k/audio missing - training will fail"
echo "ok"

echo "== installing files =="
mkdir -p "$REPO/modifications/tests" "$REPO/logs"
if [ "$(cd "$HERE" && pwd -P)" = "$(cd "$REPO" && pwd -P)" ]; then
  echo "unzipped in place; nothing to copy"
else
  cp "$HERE/modifications/co_attention.py"            "$REPO/modifications/"
  cp "$HERE/modifications/token_taps.py"              "$REPO/modifications/"
  cp "$HERE/modifications/tests/test_co_attention.py" "$REPO/modifications/tests/"
  cp "$HERE/apply_mod2.py"                            "$REPO/"
  cp "$HERE/xattn_coattention.sbatch" "$HERE/xattn_control.sbatch" "$REPO/"
  cp "$HERE/collect_results.sh" "$HERE/run_tests.sh"  "$REPO/"
fi
touch "$REPO/modifications/__init__.py" "$REPO/modifications/tests/__init__.py"
echo "ok"

echo "== patching training.py =="
cd "$REPO"
if command -v python3 >/dev/null; then
  python3 apply_mod2.py "$TRAINING"
else
  echo "no python3 here; patching inside the container"
  ../sing <<< "cd $REPO && python apply_mod2.py $TRAINING"
fi

echo "== submitting =="
A=$(sbatch --parsable xattn_coattention.sbatch)
B=$(sbatch --parsable xattn_control.sbatch)
echo "cross-attention arm : $A  (3 seeds)"
echo "matched control arm : $B  (3 seeds)"
echo
squeue -u "${USER:-$(id -un)}"
echo
echo "Watch:    squeue -u ${USER:-$(id -un)}"
echo "Progress: tail -5 logs/xattn.${A}_0.out"
echo "Results:  bash collect_results.sh"
