#!/usr/bin/env bash
# Varredura de rank do SlowHeat-em-LoRA no lora cru.
#
# Protocolo: goals/protocol_lora_rank_sweep.md
# Braços: vanilla, rank, leak, lr_control — nenhum congela A.
#
# Uma seed inteira por GPU, seeds em rodízio pelos três cartões. O rodízio é o
# MESMO em todos os ranks, então a mistura de modelos de cartão é idêntica em
# r=16, 32 e 64 e a leitura da interação com rank não fica confundida com o
# modelo de GPU.
#
# Ranks rodam em SEQUÊNCIA, não em paralelo: em paralelo cada rank ficaria
# preso a um cartão e comparar ranks compararia modelos de GPU.
#
# Retomável: pula as seeds que já têm manifest.json e reescreve o agregado no
# fim com as dez.
#
# Custo: medido no smoke test em r=64 (~35 s/seed em 2 tarefas minúsculas); a
# estimativa real entra no log da primeira seed da banda e é conferida antes de
# deixar a fila rodar.
set -euo pipefail
cd "$(dirname "$0")/.."

RANKS=(16 32 64)
GPUS=(0 1 2)
SEEDS=(
  10000003 10025011 10050017 10075037 10100043
  10125059 10150061 10175087 10200089 10225097
)

OUT=results/rank_sweep
export HF_HOME=/mnt/B-SSD/fachel/dual-heater-mlp/.hf-cache
export PYTHONPATH=.:src
export SWEEP_PYTHON=/mnt/B-SSD/fachel/dual-heater-mlp/.venv/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID

mkdir -p "$OUT"
PY="$SWEEP_PYTHON"

for K in "${RANKS[@]}"; do
  D="$OUT/rank_${K}"
  mkdir -p "$D"

  pending=()
  for s in "${SEEDS[@]}"; do
    [ -f "$D/seed_${s}/manifest.json" ] || pending+=("$s")
  done

  if [ "${#pending[@]}" -gt 0 ]; then
    echo "rank ${K}: ${#pending[@]} seeds pendentes -> ${pending[*]}"
    "$PY" -m experiments.qwen_lora_sweep \
      --output "$D" \
      --tasks 10 \
      --seeds "${pending[@]}" \
      --gpus "${GPUS[@]}" \
      --arms vanilla rank leak lr_control \
      --rank "$K" --alpha "$K" \
      --slow-strength 3.0 --plasticity-budget 0.5 \
      --target-plasticity 0.85 --learning-rate-scale 0.85 \
      >> "$D/launch.log" 2>&1
  else
    echo "rank ${K}: todas as seeds já feitas"
  fi

  # Agregado final sobre as dez, sempre, mesmo quando nada rodou agora.
  "$PY" -m experiments.qwen_lora_sweep \
    --output "$D" \
    --tasks 10 \
    --seeds "${SEEDS[@]}" \
    --gpus "${GPUS[@]}" \
    --arms vanilla rank leak lr_control \
    --rank "$K" --alpha "$K" \
    --slow-strength 3.0 --plasticity-budget 0.5 \
    --target-plasticity 0.85 --learning-rate-scale 0.85 \
    --summarize-only >> "$D/launch.log" 2>&1

  touch "$D/DONE"
  echo "rank ${K}: concluído $(date -Is)"
done

echo "rank sweep completo $(date -Is)" > "$OUT/DONE"
echo "rank sweep completo $(date -Is)"
