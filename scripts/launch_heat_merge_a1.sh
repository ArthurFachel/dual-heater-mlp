#!/usr/bin/env bash
# Emenda A1 do caminho B: LoRA-FA pareado e merge por magnitude, Qwen2.5-1.5B.
#
# Protocolo: goals/protocol_heat_merge_a1.md.
# Uso:
#   scripts/launch_heat_merge_a1.sh calib   # seed 998, so os 2 bracos a calibrar, GPU 0
#   scripts/launch_heat_merge_a1.sh run     # 15 seeds da banda 28_, GPUs 0 1 2
#
# Uma seed inteira (6 bracos) por GPU em pool rolante, entao todo contraste
# pareado fica dentro de um cartao. Retomavel: so recebe seeds sem manifest.json.
# Sem lr_control: o gate de |dE_sup| nao se aplica; o pareamento dos merge_* e
# verificado pela analise (V2: merge_retained_mean).
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:?uso: $0 calib|run}"

SEEDS=(
  28000003 28025014 28050025 28075036 28100047
  28125058 28150069 28175080 28200091 28225102
  28250113 28275124 28300135 28325146 28350157
)
ARMS=(vanilla exact frozen_a_control merge_heat merge_magnitude)

export HF_HOME=/mnt/B-SSD/fachel/dual-heater-mlp/.hf-cache
export PYTHONPATH=.:src
export SWEEP_PYTHON=/mnt/B-SSD/fachel/dual-heater-mlp/.venv/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID
PY="$SWEEP_PYTHON"

sweep() {  # out arms_csv gpus... -- seeds...
  local out="$1"; local arms_csv="$2"; shift 2
  local arms; IFS=, read -r -a arms <<< "$arms_csv"
  local gpus=() seeds=()
  while [ "$1" != "--" ]; do gpus+=("$1"); shift; done; shift
  for s in "$@"; do
    [ -f "$out/seed_${s}/manifest.json" ] || seeds+=("$s")
  done
  if [ "${#seeds[@]}" -eq 0 ]; then echo "nada pendente em $out"; return 0; fi
  mkdir -p "$out"
  echo "${#seeds[@]} seeds pendentes -> ${seeds[*]} (GPUs ${gpus[*]}) $(date -Is)"
  "$PY" -m experiments.qwen_lora_sweep \
    --output "$out" \
    --tasks 10 \
    --seeds "${seeds[@]}" \
    --gpus "${gpus[@]}" \
    --arms "${arms[@]}" \
    --model Qwen/Qwen2.5-1.5B \
    --rank 16 --alpha 16 \
    --slow-strength 3.0 --plasticity-budget 0.5 \
    --target-plasticity 0.85 \
    --gate-exempt "${EXEMPT[@]}" \
    --gate-exempt-reason "exact e frozen_a_control: referencias; pareamento dos merge_* e pela fracao retida (V2)" \
    >> "$out/launcher.log" 2>&1
  echo "concluido $out $(date -Is)"
}

case "$MODE" in
  calib) EXEMPT=(frozen_a_control); sweep results/heat_merge_a1_calib frozen_a_control,merge_magnitude 0 -- 998; echo "A1 CALIB DONE" ;;
  run)   EXEMPT=(exact frozen_a_control); sweep results/heat_merge_a1 "$(IFS=,; echo "${ARMS[*]}")" 0 1 2 -- "${SEEDS[@]}"; echo "A1 DONE" ;;
  *) echo "modo invalido: $MODE" >&2; exit 2 ;;
esac
