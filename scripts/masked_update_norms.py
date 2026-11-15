#!/usr/bin/env python3
"""Recompute the pooled masked-update norms recorded by the Split-MNIST probe
(scripts/run_plasticity_norm_pilot.py in the MLP worktree) and write
article/icml/masked_update_norms.txt for the number registry (family NORM).

What it answers: at matched mean mask factor, does the masked arm apply an
update of the same size and in the same direction as the uniform control?
Units: none (fractions), except the correlations.
"""
from __future__ import annotations

import json
import statistics as st
from math import sqrt
from pathlib import Path

ROOT = "/mnt/B-SSD/fachel/dh-sweep-mlp/results/plasticity_norm_pilot"
OUT = "article/icml/masked_update_norms.txt"
ARMS = {
    "M": "slowheat_replay_hidden_beta_30_budget_0.25",
    "U": "uniform_replay_hidden_beta_30_budget_0.25",
    "R": "random_fixed_replay_hidden_beta_30_budget_0.25",
}
SEEDS = ["41424211", "41430313", "41436417"]


def corr(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den else float("nan")


data: dict[str, dict] = {}
for seed in SEEDS:
    res = json.load(open(f"{ROOT}/seed_{seed}/results.json"))
    for short, arm in ARMS.items():
        for entry in res[arm].get("update_norm_history") or []:
            data.setdefault(short, []).append((seed, entry))

lines = []
for short in ("M", "U", "R"):
    rows = data[short]
    esup = [e["e_sup"] for _, e in rows]
    ratio = [e["norm_ratio"] for _, e in rows]
    cos = [e["direction_cosine"] for _, e in rows]
    lines.append(f"NORM arm {short} n {len(rows)} esup {st.mean(esup):.4f} ratio {st.mean(ratio):.4f} "
                 f"cos {st.mean(cos):.4f} corr {corr(esup, ratio):.3f}")

# paired by (seed, step) between M and U
by_key = {short: {(s, e["step"]): e for s, e in data[short]} for short in data}
keys = sorted(set(by_key["M"]) & set(by_key["U"]))
d_esup = [by_key["M"][k]["e_sup"] - by_key["U"][k]["e_sup"] for k in keys]
d_ratio = [by_key["M"][k]["norm_ratio"] - by_key["U"][k]["norm_ratio"] for k in keys]
lines.append(f"NORM paired n {len(keys)} esup_diff {st.mean(d_esup):.4f} esup_sd {st.stdev(d_esup):.4f} "
             f"ratio_diff {st.mean(d_ratio):.4f} ratio_sd {st.stdev(d_ratio):.4f}")

text = "\n".join(lines) + "\n"
Path(OUT).write_text(text, encoding="utf-8")
print(text)
