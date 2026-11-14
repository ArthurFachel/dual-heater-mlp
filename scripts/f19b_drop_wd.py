"""F19b budget rule, step 1 (pre-declared in the design note): drop weight_decay 1e-3.

Measured throughput under 24 workers (first 24 permuted jobs: ~625 s each vs 97.5 s solo;
16 physical cores with SMT) gives ~4 h for the full grid > 3 h, so wd 1e-3 is dropped.
The running queue checks for the output file when a job STARTS, so every not-yet-started
wd 1e-3 Stage A job gets a placeholder {"dropped_by_budget_rule": "wd"} and is skipped.
In-flight jobs finish normally. Placeholders and finished wd 1e-3 runs are moved out of the
selection path afterwards (results/f19b_sweep/stageA_dropped_wd/).
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/mnt/B-SSD/fachel/dh-upgd-sweep/scripts")
from f19b_queue import stage_a_jobs  # noqa: E402

ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
running = {line.split("--out ")[1].split()[0] for line in ps.splitlines()
           if "run_f19b_job.py" in line and "--out " in line}
made = kept = 0
for j in stage_a_jobs([]):
    if j["wd"] != 1e-3:
        continue
    p = Path(j["out"])
    if p.is_file() or j["out"] in running:
        kept += 1
        continue
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"dropped_by_budget_rule": "wd"}))
    made += 1
print(f"placeholders {made}, wd1e-3 already done or running {kept}, running now {len(running)}")
