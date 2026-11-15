#!/usr/bin/env python3
"""Paired intervals for the BERT criterion ablation (magnitude vs random units,
functional vs magnitude), computed from the per-seed summary the appendix tables
also use. Writes docs/results/criterion_ablation_intervals.txt, which the
registry reads (family CRIT). Units: pp.
"""
from __future__ import annotations

import json
import math
import statistics as st

SRC = "/mnt/B-SSD/fachel/dual-heater-mlp/results/criterion_ablation/diagnostic_summary.json"
OUT = "docs/results/criterion_ablation_intervals.txt"
TCRIT9 = 2.262  # t(0.975, 9)

raw = json.load(open(SRC))["raw_by_seed"]
seeds = raw if isinstance(raw, list) else list(raw.values())
mag_minus_rand, func_minus_mag = [], []
for e in seeds:
    m = e["slowheat_magnitude_hard"]["task1_retention"]
    r = e["slowheat_random_hard"]["task1_retention"]
    f = e["slowheat_hard"]["task1_retention"]
    mag_minus_rand.append((m - r) * 100.0)
    func_minus_mag.append((f - m) * 100.0)


seeds = raw if isinstance(raw, list) else list(raw.values())
mag_minus_rand, func_minus_mag = [], []
for e in seeds:
    m = e["slowheat_magnitude_hard"]["task1_retention"]
    r = e["slowheat_random_hard"]["task1_retention"]
    f = e["slowheat_hard"]["task1_retention"]
    mag_minus_rand.append((m - r) * 100.0)
    func_minus_mag.append((f - m) * 100.0)


def paired(xs):
    n = len(xs)
    mean = st.mean(xs)
    sd = st.stdev(xs)
    se = sd / math.sqrt(n)
    return dict(n=n, mean=mean, sd=sd, lo=mean - TCRIT9 * se, hi=mean + TCRIT9 * se,
                fav=sum(1 for x in xs if x > 0))


a, b = paired(mag_minus_rand), paired(func_minus_mag)
lines = [
    f"CRIT mag_minus_random n {a['n']} mean_pp {a['mean']:.2f} lo_pp {a['lo']:.2f} hi_pp {a['hi']:.2f} "
    f"sd_pp {a['sd']:.2f} fav {a['fav']}",
    f"CRIT func_minus_mag n {b['n']} mean_pp {b['mean']:.2f} lo_pp {b['lo']:.2f} hi_pp {b['hi']:.2f} "
    f"sd_pp {b['sd']:.2f} fav {b['fav']}",
]
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines))
