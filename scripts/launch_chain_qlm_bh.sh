#!/usr/bin/env bash
# Chain on GPU 0 (nvidia-smi index, PCI order): QLM (dh-qlm) then BH (dh-bh).
#   goals/protocol_qlm_exact_on_pm_seeds.md  (this worktree)
#   /mnt/B-SSD/fachel/dh-bh/goals/protocol_bh_hard_confirm.md
# Each experiment has its own anchor gate; a failed QLM anchor skips QLM but BH
# still runs (independent experiments, Fachel asked for BH right after QLM).
# Resumable: seeds with an existing output are skipped.
# Usage: scripts/launch_chain_qlm_bh.sh            -> detaches itself
set -uo pipefail
QLM=/mnt/B-SSD/fachel/dh-qlm
BH=/mnt/B-SSD/fachel/dh-bh
P=/mnt/B-SSD/fachel/dual-heater-mlp/.venv/bin/python
GPU=0
LOG=$QLM/results/chain_qlm_bh.log
mkdir -p "$QLM/results/qlm_exact_pm_seeds" "$BH/results/bh_hard_confirm/jobs"

if [ "${1:-}" != "--body" ]; then
  # refuse if another process already holds the card or a chain is running
  if pgrep -u fachel -f "[l]aunch_chain_qlm_bh.sh --body" >/dev/null; then echo "chain already running"; exit 1; fi
  busy=$(nvidia-smi --id=$GPU --query-compute-apps=pid --format=csv,noheader | wc -l)
  if [ "$busy" -ne 0 ]; then echo "GPU $GPU busy ($busy procs), refusing"; exit 1; fi
  setsid nohup bash "$0" --body > /dev/null 2>&1 < /dev/null &
  disown || true
  echo "chain detached, log: $LOG"
  exit 0
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=.:src \
       HF_HOME=/mnt/B-SSD/fachel/dual-heater-mlp/.hf-cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
       OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
log() { echo "$* $(date -Is)" >> "$LOG"; }
log "chain start pid=$$ gpu=$GPU"

# ---------------- QLM ----------------
cd "$QLM"
OUT=results/qlm_exact_pm_seeds
A=$OUT/anchor/seed_5000003
QLM_OK=1
if [ ! -f "$A/manifest.json" ]; then
  log "QLM anchor start (exact, seed 5000003, RC command)"
  "$P" scripts/run_qlm.py --seed 5000003 --output "$A" --no-lr-scale > "$OUT/anchor.log" 2>&1
  log "QLM anchor rc=$?"
fi
chk=$("$P" - "$A/manifest.json" /mnt/B-SSD/fachel/dual-heater-mlp/results/exact_decomposition/seed_5000003/manifest.json <<'PY' 2>>"$LOG"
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
if [ "$chk" != "1" ]; then
  log "QLM ANCHOR FAILED -- QLM seeds NOT run"; QLM_OK=0
else
  log "QLM ANCHOR GATE PASSED"
  for s in 6000003 6025019 6050029 6075041 6100057 6125069 6150077 6175091 6200107 6225119; do
    d=$OUT/seed_$s
    if [ -f "$d/manifest.json" ]; then log "QLM seed $s already done"; continue; fi
    log "QLM seed $s start"
    "$P" scripts/run_qlm.py --seed $s --output "$d" > "$OUT/seed_$s.log" 2>&1
    rc=$?; log "QLM seed $s end rc=$rc"
    [ $rc -ne 0 ] && QLM_OK=0
  done
  if [ $QLM_OK -eq 1 ]; then
    "$P" scripts/analyze_qlm.py > "$OUT/analysis.json" 2>> "$LOG" && log "QLM analysis written" || log "QLM analysis FAILED"
  fi
fi
log "QLM DONE ok=$QLM_OK"

# ---------------- BH ----------------
cd "$BH"
OUT=results/bh_hard_confirm
A=$OUT/anchor/seed_13000003
if [ ! -f "$A/diagnostic_summary.json" ]; then
  log "BH anchor start (seed 13000003, 4 arms)"
  "$P" scripts/run_bh.py --seed 13000003 --output-dir "$A" > "$OUT/anchor.log" 2>&1
  log "BH anchor rc=$?"
fi
chk=$("$P" - "$A/diagnostic_summary.json" /mnt/B-SSD/fachel/dh-uniform-ctrl/results/uniform_lr_control/diagnostic_summary.json <<'PY' 2>>"$LOG"
import json, sys
new = json.load(open(sys.argv[1]))["raw_by_seed"]; new = new[list(new)[0]]
old = json.load(open(sys.argv[2]))["raw_by_seed"]["13000003"]
ok = True
for arm in ("vanilla", "slowheat_random_hard", "slowheat_uniform_hard", "slowheat_magnitude_hard"):
    d = abs(new[arm]["task1_retention"] - old[arm]["task1_retention"])
    print(f"{arm}: new={new[arm]['task1_retention']!r} old={old[arm]['task1_retention']!r} d={d:.6g}", file=sys.stderr)
    ok &= d <= 5e-4
print("1" if ok else "0")
PY
)
BH_OK=1
if [ "$chk" != "1" ]; then
  log "BH ANCHOR FAILED -- BH seeds NOT run"; BH_OK=0
else
  log "BH ANCHOR GATE PASSED"
  for s in $(cat scripts/bh_seeds.txt); do
    d=$OUT/jobs/seed_$s
    if [ -f "$d/diagnostic_summary.json" ]; then log "BH seed $s already done"; continue; fi
    log "BH seed $s start"
    "$P" scripts/run_bh.py --seed $s --output-dir "$d" > "$OUT/jobs_seed_$s.log" 2>&1
    rc=$?; log "BH seed $s end rc=$rc"
    [ $rc -ne 0 ] && BH_OK=0
  done
  if [ $BH_OK -eq 1 ]; then
    "$P" scripts/aggregate_bh.py >> "$LOG" 2>&1 \
      && "$P" scripts/analyze_bh.py > "$OUT/analysis.json" 2>> "$LOG" \
      && log "BH analysis written" || log "BH analysis FAILED"
  fi
fi
log "BH DONE ok=$BH_OK"
log "CHAIN DONE"
