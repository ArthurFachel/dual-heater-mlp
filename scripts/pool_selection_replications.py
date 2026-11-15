#!/usr/bin/env python3
"""Pooled analysis of the selection replications on the Qwen-FT host.

Reads the per-seed manifests of four pre-registered replications, each comparing
the masked arm with a random-set arm on first-task retention after the last task,
and writes the study-level and pooled estimates to
article/icml/pooled_selection.txt (the registry reads that file).

Contrasts: the first replication used a re-drawn random set, the other three a
fixed one. Units: percentage points, except the absolute retention columns, which
are fractions (0-1) as reported in the manifests.

Usage: python scripts/pool_selection_replications.py
"""
from __future__ import annotations

import json
import math
import os
import statistics as st
from math import exp, lgamma

L = "/mnt/B-SSD/fachel"
OUT = "article/icml/pooled_selection.txt"

STUDIES = [
    ("first", f"{L}/dh-qwen-f14/results/f15_confirm_qwen_hard_permuted", range(300, 310),
     "hard_b0.75", "hard_permuted_b0.75", "redrawn"),
    ("second", f"{L}/dh-qwen-f14/results/f16_confirm_qwen_hard_random_fixed", range(400, 410),
     "hard_b0.75", "hard_random_fixed_b0.75", "fixed"),
    ("third", f"{L}/dh-f17/results/f17_confirm_qwen_hard_random_fixed", range(600, 620),
     "hard_b0.75", "hard_random_fixed_b0.75", "fixed"),
    ("fourth", f"{L}/dh-qwen-decomp/results/f18_qwen_decomp_4arms", range(700, 712),
     "hard_b0.75", "hard_random_fixed_b0.75", "fixed"),
]
TCRIT = {9: 2.262, 11: 2.201, 19: 2.093, 41: 2.021}


def retention(path: str, arm: str) -> float:
    manifest = json.load(open(path))
    for block in manifest["families"].values():
        for entry in block["arms"]:
            if entry["arm"]["name"] == arm:
                return entry["accuracy_matrix"][-1][0]
    raise KeyError(arm)


def chi2_sf(x: float, k: float) -> float:
    if x <= 0:
        return 1.0
    a, xx = k / 2.0, x / 2.0
    if xx < a + 1:
        term = 1.0 / a
        s = term
        n = 0
        while term > 1e-12 * s and n < 500:
            n += 1
            term *= xx / (a + n)
            s += term
        return 1.0 - s * exp(-xx + a * math.log(xx) - lgamma(a))
    tiny = 1e-300
    b, c, d, h = xx + 1 - a, 1 / tiny, 1 / (xx + 1 - a), 1 / (xx + 1 - a)
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        de = d * c
        h *= de
        if abs(de - 1) < 1e-12:
            break
    return exp(-xx + a * math.log(xx) - lgamma(a)) * h


rows = []
for name, d, seeds, arm_m, arm_r, kind in STUDIES:
    deltas, ret_m, ret_r = [], [], []
    for s in seeds:
        p = os.path.join(d, f"seed{s}", "manifest.json")
        if not os.path.exists(p):
            continue
        vm, vr = retention(p, arm_m), retention(p, arm_r)
        deltas.append((vm - vr) * 100.0)
        ret_m.append(vm)
        ret_r.append(vr)
    n = len(deltas)
    mean = st.mean(deltas)
    sd = st.stdev(deltas)
    se = sd / math.sqrt(n)
    h = TCRIT.get(n - 1, 1.96)
    rows.append(dict(name=name, kind=kind, n=n, mean=mean, sd=sd, se=se,
                     lo=mean - h * se, hi=mean + h * se,
                     fav=sum(1 for x in deltas if x > 0), ret_m=st.mean(ret_m), ret_r=st.mean(ret_r)))


def pool(rs, tag):
    w = [1.0 / (r["se"] ** 2) for r in rs]
    mu = sum(wi * r["mean"] for wi, r in zip(w, rs)) / sum(w)
    se = math.sqrt(1.0 / sum(w))
    q = sum(wi * (r["mean"] - mu) ** 2 for wi, r in zip(w, rs))
    df = len(rs) - 1
    p_q = chi2_sf(q, df) if df > 0 else 1.0
    i2 = max(0.0, (q - df) / q) * 100 if q > 0 and df > 0 else 0.0
    c = sum(w) - sum(wi ** 2 for wi in w) / sum(w)
    tau2 = max(0.0, (q - df) / c) if c > 0 and df > 0 else 0.0
    w2 = [1.0 / (r["se"] ** 2 + tau2) for r in rs]
    mu_re = sum(wi * r["mean"] for wi, r in zip(w2, rs)) / sum(w2)
    se_re = math.sqrt(1.0 / sum(w2))
    return dict(mu_fixed=mu, lo_fixed=mu - 1.96 * se, hi_fixed=mu + 1.96 * se,
                mu_random=mu_re, lo_random=mu_re - 1.96 * se_re, hi_random=mu_re + 1.96 * se_re,
                q=q, df=df, p_q=p_q, i2=i2, n_seeds=sum(r["n"] for r in rs))


fixed = [r for r in rows if r["kind"] == "fixed"]
pf = pool(fixed, "fixed")
pa = pool(rows, "all")

lines = []
for r in rows:
    lines.append(f"STUDY {r['name']} n {r['n']} kind {r['kind']} mean_pp {r['mean']:.2f} "
                 f"sd_pp {r['sd']:.2f} lo_pp {r['lo']:.2f} hi_pp {r['hi']:.2f} "
                 f"fav {r['fav']} ret_m_pct {r['ret_m'] * 100:.2f} ret_r_pct {r['ret_r'] * 100:.2f}")
lines.append(f"POOL fixed n_seeds {pf['n_seeds']} mean_pp {pf['mu_fixed']:.2f} lo_pp {pf['lo_fixed']:.2f} "
             f"hi_pp {pf['hi_fixed']:.2f} random_pp {pf['mu_random']:.2f} random_lo_pp {pf['lo_random']:.2f} "
             f"random_hi_pp {pf['hi_random']:.2f} q {pf['q']:.2f} df {pf['df']} p {pf['p_q']:.3f} i2 {pf['i2']:.0f}")
lines.append(f"POOL all n_seeds {pa['n_seeds']} mean_pp {pa['mu_fixed']:.2f} lo_pp {pa['lo_fixed']:.2f} "
             f"hi_pp {pa['hi_fixed']:.2f} random_pp {pa['mu_random']:.2f} q {pa['q']:.2f} df {pa['df']} "
             f"p {pa['p_q']:.3f} i2 {pa['i2']:.0f}")

text = "\n".join(lines) + "\n"
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write(text)
print(text)
