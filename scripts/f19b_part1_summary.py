#!/usr/bin/env python3
"""F19b Part 1: dispersion of UPGD's factor at the F19 config (3 F19 seeds, logging on).

Reads results/f19b_part1_repro/seed_*/results.json; prints a markdown table per stage for
M (replay_upgd) and R, and writes results/f19b_part1_repro/dispersion_summary.json.
"""
import json
import sys
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else "results/f19b_part1_repro")
SEEDS = [23000011, 23008512, 23017013]
out = {}
for seed in SEEDS:
    r = json.loads((D / f"seed_{seed}" / "results.json").read_text())
    out[seed] = {}
    for arm in ("replay_upgd", "replay_upgd_random_fixed"):
        rows = []
        for h in r[arm]["upgd_history"]:
            d = h["dispersion"]
            sn, acc, arg = d["snapshot"], d["accumulated"], d["sigmoid_arg"]
            rows.append({
                "stage": h["stage"], "factor_mean_run": h["factor_mean"],
                "snap_mean": sn["mean"], "snap_std": sn["std"], "snap_min": sn["min"],
                "snap_max": sn["max"], "q": sn["quantiles"], "snap_fracs": sn["fractions"],
                "qn": sn["quantile_sample_size"], "numel": sn["numel"],
                "acc_steps": acc["steps"], "acc_mean": acc["mean"], "acc_std": acc["std"],
                "acc_fracs": acc["fractions"], "hist": acc["hist_counts"],
                "layers": [(l["shape"], l["mean"], l["std"]) for l in d["layers"]],
                "unit_row_std": d["units"]["row_mean_std"],
                "unit_frac_lt_0.25": d["units"]["frac_units_mean_lt_0.25"], "units": d["units"]["count"],
                "arg_q": arg["quantiles"], "arg_max": arg["max"], "arg_min": arg["min"],
                "arg_frac_abs_gt_0.1": arg["frac_abs_gt_0.1"], "arg_count_gt_1": arg["count_gt_1"],
                "max_raw_u": d["max_raw_u"],
            })
        out[seed][arm] = rows
(D / "dispersion_summary.json").write_text(json.dumps(out, indent=1))

f = lambda x: f"{x:.4f}"
print("### M (replay_upgd): factor snapshot at stage end (all elements; quantiles exact, sample = all)\n")
print("| seed | stage | mean | std | min | p1 | p5 | p10 | p25 | p50 | p75 | p90 | p95 | p99 | max | <0.1 | <0.25 | <0.4 | >0.6 |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for seed in SEEDS:
    for row in out[seed]["replay_upgd"]:
        q, fr = row["q"], row["snap_fracs"]
        print(f"| {seed} | {row['stage']} | {f(row['snap_mean'])} | {f(row['snap_std'])} | {f(row['snap_min'])} | "
              + " | ".join(f(q[k]) for k in ("p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99"))
              + f" | {f(row['snap_max'])} | " + " | ".join(f"{fr[k]:.2e}" for k in ("lt_0.1", "lt_0.25", "lt_0.4", "gt_0.6")) + " |")
print("\n### M: accumulated over every step of the stage\n")
print("| seed | stage | steps | mean | std | <0.1 | <0.25 | <0.4 | >0.6 | unit row-mean std | units <0.25 |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for seed in SEEDS:
    for row in out[seed]["replay_upgd"]:
        fr = row["acc_fracs"]
        print(f"| {seed} | {row['stage']} | {row['acc_steps']} | {f(row['acc_mean'])} | {row['acc_std']:.2e} | "
              + " | ".join(f"{fr[k]:.2e}" for k in ("lt_0.1", "lt_0.25", "lt_0.4", "gt_0.6"))
              + f" | {row['unit_row_std']:.2e} | {row['unit_frac_lt_0.25']:.3f} ({row['units']}) |")
print("\n### M: sigmoid argument u_hat / max_raw_u at stage end, and max_raw_u\n")
print("| seed | stage | min | p1 | p50 | p99 | max | frac abs>0.1 | count >1 | max_raw_u |")
print("|---|---|---|---|---|---|---|---|---|---|")
for seed in SEEDS:
    for row in out[seed]["replay_upgd"]:
        q = row["arg_q"]
        print(f"| {seed} | {row['stage']} | {row['arg_min']:.3e} | {q['p1']:.3e} | {q['p50']:.3e} | {q['p99']:.3e} | "
              f"{row['arg_max']:.3f} | {row['arg_frac_abs_gt_0.1']:.2e} | {row['arg_count_gt_1']} | {row['max_raw_u']:.3e} |")
print("\n### M: 20-bin histogram (accumulated, stage 4, seed 23000011): counts per bin [0,0.05)...[0.95,1]\n")
print(out[SEEDS[0]]["replay_upgd"][-1]["hist"])
