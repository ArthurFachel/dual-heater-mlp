#!/usr/bin/env bash
# T3b confirmatory BERT soft-30 (V, M, U, R) on the Lab GPUs: 5 pairs in parallel over GPUs 0 1 2
# (nvidia-smi order, PCI_BUS_ID), one process per pair, 4 CPU threads each.
# Commits the protocol first (set -e: no commit, no launch), then launches. Ends with "T3B DONE" in the log.
set -e
cd /mnt/B-SSD/fachel/dh-conc2x2
P=/mnt/B-SSD/fachel/dual-heater-mlp/.venv/bin/python
OUT=results/t3b_bert_random_soft
mkdir -p $OUT
git add experiments/split_clinc150.py tests/test_random_soft.py scripts/run_t3b_bert_random_soft.py \
        scripts/analyze_t3b.py scripts/launch_t3b_bert_random_soft.sh docs/protocols/confirmatory_t3b_bert_random_soft.md
git commit -q -m "protocol: confirmatory T3b BERT soft-30 random_soft + vanilla arms on 5 domain pairs (frozen before run)" || true
git log -1 --oneline
GPUS=(0 1 2 0 1)
i=0
for pair in "banking credit_cards" "auto_and_commute travel" "kitchen_and_dining home" "small_talk meta" "utility work"; do
  name=${pair// /__}
  gpu=${GPUS[$i]}; i=$((i+1))
  ( export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=.:src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
      HF_HOME=$PWD/.hf-cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
    nohup setsid $P scripts/run_t3b_bert_random_soft.py --pair $pair --device cuda > $OUT/${name}.log 2>&1 < /dev/null & )
  echo "pair $name -> GPU $gpu"
done
sleep 5
ps -u fachel -o pid,args | grep run_t3b_bert_random_soft | grep -v grep
echo "launched $(date -Is)"
# waiter: writes T3B DONE when the 5 pair processes are gone
( nohup setsid bash -c 'while pgrep -u fachel -f "[r]un_t3b_bert_random_soft.py" >/dev/null; do sleep 60; done; echo "T3B DONE $(date -Is)" >> /mnt/B-SSD/fachel/dh-conc2x2/results/t3b_bert_random_soft/launcher.log' > /dev/null 2>&1 < /dev/null & )
echo "launched $(date -Is)" >> $OUT/launcher.log
