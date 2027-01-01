#!/bin/bash
set -euo pipefail
cd /mnt/B-SSD/fachel/dh-qwen-decomp
PROTO_COMMIT=${PROTO_COMMIT:?export PROTO_COMMIT=<short hash of the protocol commit>}
[ "$(git rev-parse --short HEAD)" = "$PROTO_COMMIT" ] || { echo "HEAD is not the protocol commit"; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no -- experiments src scripts docs)" ] || { echo "dirty tree"; exit 1; }
ps -eo args | grep -q "[q]wen_iso_plasticity" && { echo "another qwen_iso_plasticity is running"; exit 1; }
mkdir -p results
echo "launch $(date -Is) commit $(git rev-parse HEAD) protocol docs/protocols/confirmatory_qwen_decomp_4arms.md gpus 0 1 2" > results/f18_launch.log
GPUS="0 1 2" nohup setsid bash scripts/f18_qwen_decomp_4arms.sh > results/f18_qwen_decomp_4arms.log 2>&1 < /dev/null &
sleep 25
ps -eo pid,ppid,etime,args | grep "[q]wen_iso_plasticity" | cut -c1-140
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
