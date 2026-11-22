#!/usr/bin/env bash
# QLM amendment A1 (goals/protocol_qlm_exact_on_pm_seeds.md, section "Emenda A1"): card-pinned run.
# 1. Anchor on GPU 2 (TITAN Xp, the RC card): current code, RC command, seed 5000003, tol 5e-4.
# 2. If EXACT: each PM seed runs on the card MODEL its PM manifest ran on
#    (GPU 0/1 = GTX 1080 Ti, GPU 2 = TITAN Xp). Checked per seed before launch.
# 3. GPU 2 then adds the C3h lane (dh-c3h queue_3h.py --gpu 2: the 6 TITAN Xp jobs left),
#    whatever the QLM anchor result (independent experiments).
# Logs: results/qlm_pinned.log ; end markers "QLM DONE", "C3H LANE DONE", "ALL DONE".
# Usage: bash scripts/launch_qlm_pinned.sh   (detaches itself)
set -uo pipefail
QLM=/mnt/B-SSD/fachel/dh-qlm
C3H=/mnt/B-SSD/fachel/dh-c3h
P=/mnt/B-SSD/fachel/dual-heater-mlp/.venv/bin/python
NOVO=/home/fachel/novoenv/bin/python
PM=/mnt/B-SSD/fachel/dual-heater-mlp/results/plasticity_matched
RC=/mnt/B-SSD/fachel/dual-heater-mlp/results/exact_decomposition/seed_5000003/manifest.json
OUT=results/qlm_exact_pm_seeds
LOG=$QLM/results/qlm_pinned.log
if [ "${1:-}" != "--fg" ]; then
  nohup setsid bash "$0" --fg >> "$LOG" 2>&1 < /dev/null &
  echo "detached pid $!"; exit 0
fi
cd "$QLM"
log() { echo "$* $(date -Is)" >> "$LOG"; }
busy() { nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader | grep -c .; }
cardname() { nvidia-smi -i "$1" --query-gpu=name --format=csv,noheader; }
runenv() { local g=$1; shift
  env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$g" PYTHONPATH=.:src \
      HF_HOME=/mnt/B-SSD/fachel/dual-heater-mlp/.hf-cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
      OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$@"; }
log "launch head $(git rev-parse --short HEAD)"
[ "$(git status --porcelain --untracked-files=no | wc -l)" = 0 ] || { log "REFUSE: dh-qlm dirty"; exit 2; }
[ "$(git -C "$C3H" status --porcelain --untracked-files=no | wc -l)" = 0 ] || { log "REFUSE: dh-c3h dirty"; exit 2; }
for g in 0 1 2; do [ "$(busy $g)" = 0 ] || { log "REFUSE: GPU $g has compute apps"; exit 3; }; done
[ "$(cardname 2)" = "NVIDIA TITAN Xp" ] || { log "REFUSE: GPU 2 is $(cardname 2)"; exit 3; }
for g in 0 1; do [ "$(cardname $g)" = "NVIDIA GeForce GTX 1080 Ti" ] || { log "REFUSE: GPU $g is $(cardname $g)"; exit 3; }; done

# ---------- anchor on the TITAN Xp ----------
A=$OUT/anchor_titan/seed_5000003
if [ ! -f "$A/manifest.json" ]; then
  log "QLM anchor start (GPU 2, exact, seed 5000003, RC command)"
  runenv 2 "$P" scripts/run_qlm.py --seed 5000003 --output "$A" --no-lr-scale > "$OUT/anchor_titan.log" 2>&1
  log "QLM anchor rc=$?"
fi
chk=$("$P" - "$A/manifest.json" "$RC" <<'PY' 2>>"$LOG"
import json, sys
new = {r["method"]: r for r in json.load(open(sys.argv[1]))["results"]}["exact"]
old = {r["method"]: r for r in json.load(open(sys.argv[2]))["results"]}["exact"]
d1 = abs(new["final_average_accuracy"] - old["final_average_accuracy"])
d2 = abs(new["average_forgetting"] - old["average_forgetting"])
print(f"faa new={new['final_average_accuracy']!r} old={old['final_average_accuracy']!r} d={d1:.6g}; "
      f"fgt new={new['average_forgetting']!r} old={old['average_forgetting']!r} d={d2:.6g}", file=sys.stderr)
print("1" if d1 <= 5e-4 and d2 <= 5e-4 else "0")
PY
)
QLM_GO=0
if [ "$chk" = "1" ]; then log "QLM ANCHOR GATE PASSED (TITAN Xp)"; QLM_GO=1
else log "QLM ANCHOR FAILED -- QLM seeds NOT run"; fi

lane() {  # lane <gpu> <seeds...>
  local g=$1; shift; local want; want=$(cardname "$g"); local s pmcard d rc
  for s in "$@"; do
    d=$OUT/seed_$s
    if [ -f "$d/manifest.json" ]; then log "QLM seed $s already done"; continue; fi
    pmcard=$("$P" -c "import json;print(json.load(open('$PM/seed_$s/manifest.json'))['environment']['cuda_device'])")
    if [ "$pmcard" != "$want" ]; then log "QLM seed $s SKIPPED: PM card $pmcard != GPU $g $want"; echo 1 > "$OUT/lane_fail_$s"; continue; fi
    log "QLM seed $s start gpu=$g"
    runenv "$g" "$P" scripts/run_qlm.py --seed "$s" --output "$d" > "$OUT/seed_$s.log" 2>&1
    rc=$?; log "QLM seed $s end rc=$rc gpu=$g"
    [ $rc -ne 0 ] && echo $rc > "$OUT/lane_fail_$s"
  done
}

c3h_lane() {
  log "C3H lane start gpu=2"
  ( cd "$C3H" && "$P" scripts/queue_3h.py --gpu 2 --root results/3h_lora_a_init \
      >> results/3h_lora_a_init/worker_gpu2.log 2>&1 )
  local n f
  n=$(ls "$C3H"/results/3h_lora_a_init/*/s*/manifest.json 2>/dev/null | wc -l)
  f=$(grep -L '^0$' "$C3H"/results/3h_lora_a_init/status/* 2>/dev/null | wc -l)
  echo "3H DONE $(date -Is) manifests $n/20 nonzero_status $f (lane gpu2 added 22/11)" >> "$C3H/results/3h_lora_a_init/launcher.log"
  log "C3H LANE DONE manifests $n/20 nonzero_status $f"
  if [ "$n" = 20 ] && [ "$f" = 0 ]; then
    ( cd "$C3H" && "$NOVO" scripts/analyze_3h.py > results/3h_lora_a_init/analysis.txt 2>&1 ) \
      && log "C3H analysis written" || log "C3H analysis FAILED"
  fi
}

pids=""
if [ $QLM_GO = 1 ]; then
  lane 0 6025019 6100057 6175091 & pids="$pids $!"
  lane 1 6050029 6125069 6200107 & pids="$pids $!"
  ( lane 2 6000003 6075041 6150077 6225119; touch "$OUT/.titan_lane_done"; c3h_lane ) & p2=$!
else
  ( touch "$OUT/.titan_lane_done"; c3h_lane ) & p2=$!
fi
for p in $pids; do wait "$p"; done
while [ ! -f "$OUT/.titan_lane_done" ]; do sleep 30; done
if [ $QLM_GO = 1 ]; then
  if ls "$OUT"/lane_fail_* >/dev/null 2>&1; then log "QLM had failures, analysis NOT run"
  else "$P" scripts/analyze_qlm.py > "$OUT/analysis.json" 2>> "$LOG" && log "QLM analysis written" || log "QLM analysis FAILED"; fi
fi
log "QLM DONE go=$QLM_GO"
wait "$p2"
log "ALL DONE"
