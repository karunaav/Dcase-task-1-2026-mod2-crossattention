#!/bin/bash
cd /scratch/fk2496/myproject/dcase2026-task1
for p in basenp xattn basenphi xattnhi xahi3 bnphi3 xa512 xa1e5; do
  ls logs/$p.*.out >/dev/null 2>&1 || continue
  echo "=== $p ==="
  for f in logs/$p.*.out; do
    best=$(grep -oE "hierarchical_f1[^0-9]*[0-9]+\.[0-9]+" "$f" | grep -oE "[0-9]+\.[0-9]+" | sort -g | tail -1)
    printf "  %-28s %s\n" "$(basename $f)" "${best:-running}"
  done
done
echo
squeue -u "$USER"
