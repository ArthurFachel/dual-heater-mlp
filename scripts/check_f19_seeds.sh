#!/bin/bash
# F19 seed-band check: 23000011 + 8501k, k=0..19, must be unused everywhere.
cd /mnt/B-SSD/fachel || exit 1
SEEDS=$(python3 -c "print(' '.join(str(23000011+8501*k) for k in range(20)))")
ALT=$(echo $SEEDS | tr ' ' '|')
echo "[1] seed_<n> directories anywhere under /mnt/B-SSD/fachel:"
find /mnt/B-SSD/fachel -maxdepth 7 -type d -regextype egrep -regex ".*/seed_($ALT)" 2>/dev/null | head
echo "[2] \"seed\": <n> in json/args files:"
grep -rlIE --include='*.json' "\"seed\"[^0-9]{0,4}($ALT)([^0-9]|$)" dh-*/results dual-heater-mlp/results ncp/runs 2>/dev/null | head
echo "[3] bare integers (not after a dot or digit) in code/docs/goals (excluding run_f19_upgd.py):"
grep -rnIE "(^|[^0-9.])($ALT)([^0-9]|$)" --include='*.py' --include='*.md' --include='*.sh' --include='*.yaml' --include='*.txt' \
  dh-*/scripts dh-*/experiments dh-*/goals dh-*/docs dual-heater-mlp/scripts dual-heater-mlp/experiments dual-heater-mlp/goals dual-heater-mlp/docs ncp/scripts ncp/docs dual-heat-direcoes 2>/dev/null \
  | grep -v "run_f19_upgd.py\|confirmatory_f19_upgd_decomp.md\|analyze_f19.py" | head
echo "seed check done"
