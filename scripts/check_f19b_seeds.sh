#!/bin/bash
# F19b seed-band check: 31000007 + 6007k, k=0..9 (exploratory), must be unused everywhere.
# Same style as scripts/check_f19_seeds.sh: seed_<n> dirs, "seed": <n> in JSON, bare integers
# (word-boundary, not after a dot or digit) in code/docs/goals. Exclusions: this script and the
# F19b files that define the band.
cd /mnt/B-SSD/fachel || exit 1
SEEDS=$(python3 -c "print(' '.join(str(31000007+6007*k) for k in range(10)))")
ALT=$(echo $SEEDS | tr ' ' '|')
echo "band: $SEEDS"
echo "[1] seed_<n> directories anywhere under /mnt/B-SSD/fachel:"
find /mnt/B-SSD/fachel -maxdepth 7 -type d -regextype egrep -regex ".*/seed_($ALT)" 2>/dev/null | head
echo "[2] \"seed\": <n> in json/args files:"
grep -rlIE --include='*.json' "\"seed\"[^0-9]{0,4}($ALT)([^0-9]|$)" dh-*/results dual-heater-mlp/results ncp/runs concentration-law 2>/dev/null | head
echo "[3] bare integers (not after a dot or digit) in code/docs/goals (excluding F19b band files):"
grep -rnIE "(^|[^0-9.])($ALT)([^0-9]|$)" --include='*.py' --include='*.md' --include='*.sh' --include='*.yaml' --include='*.txt' --include='*.json' \
  dh-*/scripts dh-*/experiments dh-*/goals dh-*/docs dual-heater-mlp/scripts dual-heater-mlp/experiments dual-heater-mlp/goals dual-heater-mlp/docs ncp/scripts ncp/src ncp/docs dual-heat-direcoes 2>/dev/null \
  | grep -v "check_f19b_seeds.sh\|f19b_queue.py\|f19_upgd_sweep_design.md\|f19_upgd_sweep_results.md" | head
echo "[4] the 31000007 prefix as a bare integer anywhere in the same trees (band start):"
grep -rnIE "(^|[^0-9.])310000[0-9]{2}([^0-9]|$)" dh-*/scripts dh-*/experiments dh-*/docs dual-heater-mlp/scripts dual-heater-mlp/experiments dual-heater-mlp/docs dual-heat-direcoes 2>/dev/null \
  | grep -v "check_f19b_seeds.sh\|f19b_queue.py\|f19_upgd_sweep_design.md\|f19_upgd_sweep_results.md" | head
echo "seed check done"
