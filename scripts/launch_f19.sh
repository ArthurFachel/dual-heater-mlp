#!/bin/bash
# F19 launcher: one detached CPU process, 20 confirmatory seeds x 4 arms.
# Protocol docs/protocols/confirmatory_f19_upgd_decomp.md. Usage:
#   PROTO_COMMIT=<hash of the protocol commit> bash scripts/launch_f19.sh
cd /mnt/B-SSD/fachel/dh-uniform-ctrl || exit 1
PY=/mnt/B-SSD/fachel/dual-heater-mlp/.venv/bin/python
OUT=results/f19_upgd_decomp
HEAD=$(git rev-parse HEAD)
if [ -z "$PROTO_COMMIT" ] || [ "$HEAD" != "$(git rev-parse "$PROTO_COMMIT" 2>/dev/null)" ]; then
  echo "REFUSE: HEAD $HEAD is not the protocol commit '$PROTO_COMMIT'"; exit 1
fi
# .hf-cache is a pre-existing untracked HF cache entry in this worktree (not code); anything else blocks.
DIRTY=$(git status --porcelain | grep -v '^?? .hf-cache$')
if [ -n "$DIRTY" ]; then
  echo "REFUSE: working tree not clean"; echo "$DIRTY"; exit 1
fi
if pgrep -f run_f19_upgd.py > /dev/null; then echo "REFUSE: run_f19_upgd.py already running"; exit 1; fi
mkdir -p "$OUT"
echo "launch $(date -Iseconds) commit $HEAD protocol docs/protocols/confirmatory_f19_upgd_decomp.md" >> "$OUT/launcher.log"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONPATH=.:src \
  nohup setsid bash -c "nice -n 10 $PY scripts/run_f19_upgd.py --lr 0.03 --sigma 0.001 --uniform-factor 0.499 --output-dir $OUT > $OUT/run.log 2>&1; echo \"F19 DONE exit=\$? \$(date -Iseconds)\" >> $OUT/launcher.log" \
  < /dev/null > /dev/null 2>&1 &
sleep 2
ps -eo pid,ppid,etime,args | grep run_f19_upgd | grep -v grep
