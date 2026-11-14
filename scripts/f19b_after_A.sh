#!/bin/bash
# F19b: after Stage A finishes -> move dropped wd 1e-3 files, select Stage B configs (rules in
# the design note), sweep-runner equivalence check on F19 seed 23000011 (Part 1 scope), Stage B.
cd /mnt/B-SSD/fachel/dh-upgd-sweep || exit 1
PY=/mnt/B-SSD/fachel/dual-heater-mlp/.venv/bin/python
R=results/f19b_sweep
while ! grep -q "STAGEA DONE" $R/launcher.log; do sleep 60; done
grep -q "STAGEA DONE exit=0" $R/launcher.log || { echo "STAGEA failed, stop" >> $R/launcher.log; exit 1; }
for h in split_replay split_noreplay permuted_noreplay; do
  mkdir -p $R/stageA_dropped_wd/$h
  find $R/stageA/$h -name '*_wd0.001_*' -exec mv {} $R/stageA_dropped_wd/$h/ \;
done
$PY scripts/f19b_select.py > $R/selection.log 2>&1 || { echo "select failed" >> $R/launcher.log; exit 1; }
echo "selected $(date -Iseconds)" >> $R/launcher.log
C=results/f19b_part1_repro/sweep_runner_check
mkdir -p $C
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:src
for arms in V MRU; do
  nice -n 10 $PY scripts/run_f19b_job.py --host split_replay --lr 0.03 --sigma 0.001 --beta 0.999 --wd 0 \
    --scaling global --epochs 10 --seed 23000011 --arms $arms --uniform-factor 0.499 --out $C/$arms.json >> $C/run.log 2>&1
done
echo "launch stageB $(date -Iseconds) commit $(git rev-parse HEAD)" >> $R/launcher.log
$PY scripts/f19b_queue.py --stage B --workers 24 > $R/stageB_run.log 2>&1
echo "STAGEB DONE exit=$? $(date -Iseconds)" >> $R/launcher.log
