#!/bin/bash
# Summarises hierarchical F1 per run. Run from the repo on the login node.
set -uo pipefail
REPO="${REPO:-/scratch/fk2496/myproject/dcase2026-task1}"
cd "$REPO"
for label in xattn xattnctl; do
  echo "=== $label ==="
  for f in logs/${label}.*.out; do
    [ -e "$f" ] || { echo "  (no logs yet)"; break; }
    best=$(grep -oE "hierarchical_f1[^0-9]*[0-9]+\.[0-9]+" "$f" | grep -oE "[0-9]+\.[0-9]+" | sort -g | tail -1)
    printf "  %-34s %s\n" "$(basename "$f")" "${best:-no number yet}"
  done
done
echo
echo "Job states:"
sacct -u "${USER:-$(id -un)}" --starttime today -o JobID%16,JobName%12,State,Elapsed | grep -E "xattn|JobID|---" || true
