#!/usr/bin/env bash
# Caminho B: heat na consolidacao do LoRA, Qwen2.5-1.5B, 6 bracos.
#
# Protocolo: goals/protocol_heat_merge.md.
# Uso:
#   scripts/launch_heat_merge.sh calib   # seed 998 (fora da banda), GPU 0 (1080 Ti, igual ao C15)
#   scripts/launch_heat_merge.sh run     # 15 seeds da banda 27_, GPUs 0 1 2
#
# Uma seed inteira (6 bracos) por GPU em pool rolante, entao todo contraste
# pareado fica dentro de um cartao. Retomavel: so recebe seeds sem manifest.json.
# Sem lr_control: o gate de |dE_sup| nao se aplica; o pareamento dos merge_* e
# verificado pela analise (V2: merge_retained_mean).
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:?uso: $0 calib|run}"

SEEDS=(
  27000003 27025014 27050025 27075036 27100047
  27125058 27150069 27175080 27200091 27225102
  27250113 27275124 27300135 27325146 27350157
)
ARMS=(vanilla exact merge_full merge_uniform merge_heat merge_random)

export HF_HOME=/mnt/B-SSD/fachel/dual-heater-mlp/.hf-cache
export PYTHONPATH=.:src
export SWEEP_PYTHON=/mnt/B-SSD/fachel/dual-heater-mlp/.venv/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID
PY="$SWEEP_PYTHON"

sweep() {  # out gpus... -- seeds...
  local out="$1"; shift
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
    --arms "${ARMS[@]}" \
    --model Qwen/Qwen2.5-1.5B \
    --rank 16 --alpha 16 \
    --slow-strength 3.0 --plasticity-budget 0.5 \
    --target-plasticity 0.85 \
    --gate-exempt exact \
    --gate-exempt-reason "exact: referencia obrigatoria, pareamento dos merge_* e pela fracao retida (V2)" \
    >> "$out/launcher.log" 2>&1
  echo "concluido $out $(date -Is)"
}

case "$MODE" in
  calib) sweep results/heat_merge_calib 0 -- 998; echo "HM CALIB DONE" ;;
  run)   sweep results/heat_merge 0 1 2 -- "${SEEDS[@]}"; echo "HM DONE" ;;
  *) echo "modo invalido: $MODE" >&2; exit 2 ;;
esac
