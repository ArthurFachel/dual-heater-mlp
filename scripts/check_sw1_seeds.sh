#!/bin/bash
# SW1 seed-band check (docs/notes/sw1_budget_sweep_design.md).
# Split 33000013 + 6301k and permuted 33500017 + 6311k, k=0..9: each must be unused
# everywhere. Word-boundary matches only (no substring hits inside floats).
cd /mnt/B-SSD/fachel || exit 1
SEEDS=$(python3 -c "print(' '.join([str(33000013+6301*k) for k in range(10)]+[str(33500017+6311*k) for k in range(10)]))")
ALT=$(echo $SEEDS | tr ' ' '|')
echo "seeds: $SEEDS"
echo "[1] seed_<n> directories anywhere under /mnt/B-SSD/fachel:"
find /mnt/B-SSD/fachel -maxdepth 8 -type d -regextype egrep -regex ".*/seed_($ALT)" 2>/dev/null | grep -v "/dh-sweep-mlp/results/sw1_budget_sweep/" | head
echo "[2] \"seed\": <n> in json/args files:"
grep -rlIE --include='*.json' "\"seed\"[^0-9]{0,4}($ALT)([^0-9]|$)" dh-*/results dual-heater-mlp/results ncp/runs concentration-law 2>/dev/null | grep -v "^dh-sweep-mlp/results/sw1_budget_sweep/" | head
echo "[3] bare integers (not after a dot or digit) in code/docs/goals (excluding SW1 files):"
grep -rnIE "(^|[^0-9.])($ALT)([^0-9]|$)" --include='*.py' --include='*.md' --include='*.sh' --include='*.yaml' --include='*.txt' \
  dh-*/scripts dh-*/experiments dh-*/goals dh-*/docs dual-heater-mlp/scripts dual-heater-mlp/experiments dual-heater-mlp/goals dual-heater-mlp/docs ncp/scripts ncp/docs dual-heat-direcoes 2>/dev/null \
  | grep -v "run_sw1_budget_sweep.py\|sw1_budget_sweep_design.md\|check_sw1_seeds.sh\|analyze_sw1.py\|sw1_budget_sweep_results.md" | head
echo "[4] the base offsets themselves (33000013, 33500017) anywhere in code/docs:"
grep -rnIE "(^|[^0-9.])(33000013|33500017)([^0-9]|$)" --include='*.py' --include='*.md' --include='*.sh' --include='*.json' \
  dh-*/scripts dh-*/experiments dh-*/goals dh-*/docs dual-heater-mlp/scripts dual-heater-mlp/experiments dual-heater-mlp/goals dual-heater-mlp/docs dual-heat-direcoes 2>/dev/null \
  | grep -v "run_sw1_budget_sweep.py\|sw1_budget_sweep_design.md\|check_sw1_seeds.sh\|analyze_sw1.py\|sw1_budget_sweep_results.md\|dh-sweep-mlp/" | head
echo "seed check done"
