#!/bin/bash
# Runs the unit tests. Must be run INSIDE the container (prompt: Apptainer>).
#   cd /scratch/fk2496/myproject && ./sing
#   bash dcase2026-task1/run_tests.sh
set -euo pipefail
REPO="${REPO:-/scratch/fk2496/myproject/dcase2026-task1}"
cd "$REPO"
command -v python >/dev/null || { echo "Run this inside ./sing"; exit 1; }
python -c "import pytest" 2>/dev/null || pip install --no-cache-dir -q pytest
PYTHONPATH="$REPO" python -m pytest modifications/tests -q
