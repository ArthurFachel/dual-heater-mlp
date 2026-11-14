#!/usr/bin/env python3
"""F19b Part 1 check: FAA per arm of the logging-on re-run == F19's frozen results.json.

Also compares the whole accuracy matrix, the training losses and the logged factor means
(bitwise via ==). Prints a JSON verdict; exit 1 on any mismatch.
"""
import json
import sys
from pathlib import Path

F19 = Path("/mnt/B-SSD/fachel/dh-uniform-ctrl/results/f19_upgd_decomp")
NEW = Path(sys.argv[1] if len(sys.argv) > 1 else "results/f19b_part1_repro")
SEEDS = [23000011, 23008512, 23017013]
rows, ok = [], True
for seed in SEEDS:
    old = json.loads((F19 / f"seed_{seed}" / "results.json").read_text())
    new = json.loads((NEW / f"seed_{seed}" / "results.json").read_text())
    for arm in sorted(old):
        fo = old[arm]["metrics"]["final_average_accuracy"]
        fn = new[arm]["metrics"]["final_average_accuracy"]
        same = {
            "faa": fo == fn,
            "accuracy_matrix": old[arm]["accuracy_matrix"] == new[arm]["accuracy_matrix"],
            "training_losses": old[arm]["training_losses"] == new[arm]["training_losses"],
            "factor_mean": [h["factor_mean"] for h in old[arm]["upgd_history"]]
            == [h["factor_mean"] for h in new[arm]["upgd_history"]],
        }
        ok &= all(same.values())
        rows.append({"seed": seed, "arm": arm, "faa_f19": fo, "faa_new": fn, **same})
print(json.dumps({"all_equal": ok, "rows": rows}, indent=1))
sys.exit(0 if ok else 1)
