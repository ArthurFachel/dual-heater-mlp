#!/usr/bin/env bash
# Escala 1.5B do SlowHeat-em-LoRA: 5 bracos, 10 seeds da banda 24_.
#
# Protocolo: goals/protocol_lora_scale15b.md (congelado no commit ec986f2;
# emenda do gate B13 em 25/11, antes de qualquer seed da banda).
# Bracos: vanilla, frozen_a_control, exact, lr_control, rank. A seed 998 e
# calibracao de custo, fora da banda, e nao entra na analise.
#
# O par congelado (frozen_a_control, exact) e pareado por CAPACIDADE nominal
# (B5), nao por E: congelar A limita o E_sup a fracao de superficie que
# sobrevive (~0,62 em r=16), entao o gate de |dE_sup| < 0,01 nao se aplica a
# ele. Declarado em --gate-exempt para o log nao imprimir dois GATE FALHOU por
# seed; o gate do braco cru (rank <-> lr_control) segue valendo.
#
# Custo medido na calibracao (seed 998): 67,3 min por seed de 5 bracos.
# 10 seeds em 3 cartoes = ~3,7 h de parede (extrapolacao linear).
#
# Uma seed inteira por GPU, seeds em rodizio pelos tres cartoes, como na
# varredura de rank. Retomavel: pula seeds que ja tem manifest.json.
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=(
  24000003 24025014 24050025 24075036 24100047
  24125058 24150069 24175080 24200091 24250099
)
GPUS=(0 1 2)

OUT=results/scale15b
export HF_HOME=/mnt/B-SSD/fachel/dual-heater-mlp/.hf-cache
export PYTHONPATH=.:src
export SWEEP_PYTHON=/mnt/B-SSD/fachel/dual-heater-mlp/.venv/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID

mkdir -p "$OUT"
PY="$SWEEP_PYTHON"

pending=()
for s in "${SEEDS[@]}"; do
  [ -f "$OUT/seed_${s}/manifest.json" ] || pending+=("$s")
done

if [ "${#pending[@]}" -eq 0 ]; then
  echo "escala 1.5B: nada pendente"
  exit 0
fi

echo "escala 1.5B: ${#pending[@]} seeds pendentes -> ${pending[*]}"
"$PY" -m experiments.qwen_lora_sweep \
  --output "$OUT" \
  --tasks 10 \
  --seeds "${pending[@]}" \
  --gpus "${GPUS[@]}" \
  --arms vanilla frozen_a_control exact lr_control rank \
  --model Qwen/Qwen2.5-1.5B \
  --rank 16 --alpha 16 \
  --slow-strength 3.0 --plasticity-budget 0.5 \
  --target-plasticity 0.85 --learning-rate-scale 0.85 \
  --gate-exempt frozen_a_control exact \
  --gate-exempt-reason "B5: par congelado pareado por capacidade nominal, nao por E" \
  >> "$OUT/launcher.log" 2>&1

echo "escala 1.5B concluida $(date -Is)"
