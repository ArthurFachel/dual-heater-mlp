#!/usr/bin/env bash
# Varredura de rank do exact em 1.5B: 3 bracos (vanilla, frozen_a_control,
# exact), ranks 16/32/64 com alpha = r, 15 seeds da banda 25_.
#
# Protocolo: goals/protocol_exact_rank15b.md.
# Uso:
#   scripts/launch_exact_rank15b.sh calib   # seed 999, r=64, GPU 0, fora da banda
#   scripts/launch_exact_rank15b.sh run     # 15 seeds x 3 ranks, GPUs 0 1 2
#
# Ranks em sequencia; dentro de um rank, uma seed inteira (3 bracos) por GPU em
# pool rolante, entao todo contraste pareado fica dentro de um cartao.
# Retomavel: o orquestrador so recebe as seeds sem manifest.json.
# Sem lr_control: o gate de |dE_sup| nao se aplica (o par congelado e pareado
# por capacidade nominal; B5 do protocolo de 1.5B) e o orquestrador devolve
# gate vazio quando o controle esta ausente.
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:?uso: $0 calib|run}"

SEEDS=(
  25000003 25025014 25050025 25075036 25100047
  25125058 25150069 25175080 25200091 25225102
  25250113 25275124 25300135 25325146 25350157
)
RANKS=(16 32 64)
GPUS=(0 1 2)

export HF_HOME=/mnt/B-SSD/fachel/dual-heater-mlp/.hf-cache
export PYTHONPATH=.:src
export SWEEP_PYTHON=/mnt/B-SSD/fachel/dual-heater-mlp/.venv/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID
PY="$SWEEP_PYTHON"

run_rank() {  # out rank gpus... -- seeds...
  local out="$1" r="$2"; shift 2
  local gpus=() seeds=()
  while [ "$1" != "--" ]; do gpus+=("$1"); shift; done; shift
  for s in "$@"; do
    [ -f "$out/seed_${s}/manifest.json" ] || seeds+=("$s")
  done
  if [ "${#seeds[@]}" -eq 0 ]; then
    echo "r=$r: nada pendente"; return 0
  fi
  mkdir -p "$out"
  echo "r=$r: ${#seeds[@]} seeds pendentes -> ${seeds[*]} (GPUs ${gpus[*]}) $(date -Is)"
  "$PY" -m experiments.qwen_lora_sweep \
    --output "$out" \
    --tasks 10 \
    --seeds "${seeds[@]}" \
    --gpus "${gpus[@]}" \
    --arms vanilla frozen_a_control exact \
    --model Qwen/Qwen2.5-1.5B \
    --rank "$r" --alpha "$r" \
    --slow-strength 3.0 --plasticity-budget 0.5 \
    --target-plasticity 0.85 \
    >> "$out/launcher.log" 2>&1
  echo "r=$r concluido $(date -Is)"
}

case "$MODE" in
  calib)
    run_rank results/calib_exactrank_r64 64 0 -- 999
    ;;
  run)
    for r in "${RANKS[@]}"; do
      run_rank "results/exact_rank15b/rank_${r}" "$r" "${GPUS[@]}" -- "${SEEDS[@]}"
    done
    touch results/exact_rank15b/DONE
    echo "varredura de rank do exact concluida $(date -Is)"
    ;;
  *) echo "modo invalido: $MODE"; exit 2 ;;
esac
