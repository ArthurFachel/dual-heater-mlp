#!/bin/bash
# SW1 launcher (exploratory budget x beta sweep). Design: docs/notes/sw1_budget_sweep_design.md
# Refuses unless the working tree is clean and
#   first launch : HEAD == the commit that last touched the design note
#   relaunch     : (pool_log.jsonl exists) code paths identical to that commit
# Then starts the load-aware CPU pool detached (nohup setsid). Extra args go to
# scripts/sw1_pool.py (e.g. --max-workers 6). Live control: echo N > $OUT/max_workers,
# touch $OUT/STOP.
set -euo pipefail
cd /mnt/B-SSD/fachel/dh-sweep-mlp
NOTE=docs/notes/sw1_budget_sweep_design.md
OUT=results/sw1_budget_sweep
PY=/mnt/B-SSD/fachel/dual-heater-mlp/.venv/bin/python
CODE="experiments src scripts/run_sw1_budget_sweep.py scripts/sw1_pool.py scripts/launch_sw1.sh"
DESIGN=$(git log -1 --format=%H -- "$NOTE")
HEAD=$(git rev-parse HEAD)
[ -n "$DESIGN" ] || { echo "REFUSE: $NOTE is not committed"; exit 1; }
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "REFUSE: working tree not clean"; git status --short --untracked-files=no; exit 1
fi
if [ -f "$OUT/pool_log.jsonl" ]; then
  git diff --quiet "$DESIGN" HEAD -- $CODE || { echo "REFUSE: code differs from design commit $DESIGN"; exit 1; }
  MODE=relaunch
else
  [ "$HEAD" = "$DESIGN" ] || { echo "REFUSE: HEAD $HEAD != design-note commit $DESIGN"; exit 1; }
  MODE=first
fi
if pgrep -f "[s]w1_pool.py --root $OUT" > /dev/null; then echo "REFUSE: a pool is already running"; exit 1; fi
mkdir -p "$OUT"
rm -f "$OUT/STOP"
echo "launch $(date -Iseconds) mode $MODE head $HEAD design $DESIGN args $*" >> "$OUT/launcher.log"
PYTHONPATH=.:src nohup setsid bash -c "$PY scripts/sw1_pool.py --root $OUT $* > $OUT/pool.out 2>&1; echo \"POOL EXIT \$? \$(date -Iseconds)\" >> $OUT/launcher.log" \
  < /dev/null > /dev/null 2>&1 &
sleep 3
pgrep -af "[s]w1_pool.py" || { echo "pool did not start"; exit 1; }
