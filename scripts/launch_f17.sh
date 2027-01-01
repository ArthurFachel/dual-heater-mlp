#!/bin/bash
set -euo pipefail
cd /mnt/B-SSD/fachel/dh-f17
[ "$(git rev-parse --short HEAD)" = "9820421" ] || { echo "HEAD is not the protocol commit"; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no -- experiments src scripts docs)" ] || { echo "dirty tree"; exit 1; }
rm -rf /tmp/f17_smoke
mkdir -p results
echo "launch $(date -Is) commit $(git rev-parse HEAD) protocol docs/protocols/confirmatory_qwen_hard_random_fixed_f17.md gpus 0 1 2" > results/f17_launch.log
GPUS="0 1 2" nohup setsid bash scripts/f17_confirm_qwen_hard_random_fixed.sh > results/f17_confirm_qwen_hard_random_fixed.log 2>&1 < /dev/null &
sleep 20
ps -eo pid,ppid,etime,args | grep "[q]wen_iso_plasticity" | cut -c1-120
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
