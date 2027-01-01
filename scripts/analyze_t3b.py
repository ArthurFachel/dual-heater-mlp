#!/usr/bin/env python3
"""Pre-declared analysis for docs/protocols/confirmatory_t3b_bert_random_soft.md (T3b).

Usage: analyze_t3b.py [ROOT]   -> ROOT/<T1>__<T2>/budget_0.5/diagnostic_summary.json
       analyze_t3b.py --validate -> F12 data (results/confirm_bert_soft30): no random arm there,
                                     so only M - U and U - V are computed; must reproduce F12.
Needs scipy (/home/fachel/novoenv/bin/python).

Primary (frozen): task1_retention(M) - task1_retention(R) per seed, per pair; t paired two-sided,
Holm over the 5 pairs, alpha 0.05. CONFIRMED (per pair) if mean > 0 and p_Holm < 0.05; REFUTED if
IC95 includes 0 or mean <= 0. Overall reading: >= 4 of 5 pairs confirmed.
Integrity (read before the primary, fails = invalid): every seed has the 4 arms; R and M have the
same protected_fraction in capacity_history (same count); the R protocol says random_soft.
Secondary (descriptive): shape R - U, plasticity U - V, M - U (F12 replica), M - V, FAA and
task2_acquisition for the same contrasts.
"""
import json, math, statistics as st, sys
from scipy import stats

PAIRS = [("banking", "credit_cards"), ("auto_and_commute", "travel"), ("kitchen_and_dining", "home"),
         ("small_talk", "meta"), ("utility", "work")]
M, U, R, V = "slowheat_magnitude_soft_b30", "slowheat_uniform_soft_b30", "slowheat_random_soft_b30", "vanilla"
PRIMARY = "task1_retention"
SECONDARY = ("final_average_accuracy", "task2_acquisition")
VALIDATE = "--validate" in sys.argv
root = next((x for x in sys.argv[1:] if not x.startswith("--")),
            "results/confirm_bert_soft30" if VALIDATE else "results/t3b_bert_random_soft")
path = lambda a, b: f"{root}/{a}__{b}/budget_0.5"


def sign_p(d):
    pos, n = sum(x > 0 for x in d), sum(x != 0 for x in d)
    return stats.binomtest(pos, n).pvalue if n else 1.0


def ci(d):
    m = st.mean(d); h = stats.t.ppf(0.975, len(d) - 1) * st.stdev(d) / math.sqrt(len(d))
    return m, m - h, m + h


def contrast(raw, seeds, a, b, k):
    d = [raw[s][a][k] - raw[s][b][k] for s in seeds]
    m, lo, hi = ci(d)
    x = [raw[s][a][k] for s in seeds]; y = [raw[s][b][k] for s in seeds]
    return m, lo, hi, stats.ttest_rel(x, y).pvalue, sum(v > 0 for v in d), d


def fmt(m, lo, hi, p, pos, n):
    return f"{100*m:+.2f} pp [{100*lo:+.2f}; {100*hi:+.2f}] p {p:.1e} {pos}/{n}"


data = {}
problems = []
for a, b in PAIRS:
    summary = json.load(open(f"{path(a, b)}/diagnostic_summary.json"))
    raw = summary["raw_by_seed"]; seeds = sorted(raw); data[(a, b)] = (raw, seeds)
    arms = (M, U, V) if VALIDATE else (M, U, R, V)
    for s in seeds:
        missing = [x for x in arms if x not in raw[s]]
        if missing:
            problems.append(f"{a}->{b} seed {s} missing arms {missing}")
    if not VALIDATE:
        for s in seeds:
            try:
                pm = json.load(open(f"{path(a, b)}/seed_{s}/{M}/protocol.json"))["config"]
                pr = json.load(open(f"{path(a, b)}/seed_{s}/{R}/protocol.json"))["config"]
                if pr.get("plasticity_mask_mode") != "random_soft":
                    problems.append(f"{a}->{b} seed {s}: R mode {pr.get('plasticity_mask_mode')}")
                if pm.get("slow_strength") != pr.get("slow_strength"):
                    problems.append(f"{a}->{b} seed {s}: strength differs")
                rm = json.load(open(f"{path(a, b)}/seed_{s}/{M}/slowheat_ffn_attention/results.json"))
                rr = json.load(open(f"{path(a, b)}/seed_{s}/{R}/slowheat_ffn_attention/results.json"))
                cm = [round(x["protected_fraction"], 6) for x in rm["capacity_history"][0]]
                cr = [round(x["protected_fraction"], 6) for x in rr["capacity_history"][0]]
                if cm != cr:
                    problems.append(f"{a}->{b} seed {s}: protected_fraction at boundary 0 differs between M and R")
            except FileNotFoundError as e:
                problems.append(f"{a}->{b} seed {s}: {e}")

print("INTEGRITY (before the primary)")
if problems:
    for p in problems: print("  FAIL:", p)
    print("  -> INVALID RUN, primary not read")
    sys.exit(1)
print("  OK: all seeds have every arm" + ("" if VALIDATE else "; R is random_soft with the same strength and protected count as M"))

if not VALIDATE:
    res = []
    for a, b in PAIRS:
        raw, seeds = data[(a, b)]
        m, lo, hi, p, pos, d = contrast(raw, seeds, M, R, PRIMARY)
        res.append([f"{a} -> {b}", len(seeds), m, lo, hi, p, pos, d])
    order = sorted(range(len(res)), key=lambda i: res[i][5])
    adj, run = [0.0] * len(res), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(res) - rank) * res[i][5])); adj[i] = run
    print(f"\nPRIMARY: {PRIMARY}, selection M - R (t paired, Holm over {len(res)} pairs)")
    nconf = 0
    for (name, n, m, lo, hi, p, pos, d), pa in zip(res, adj):
        verdict = "CONFIRMED" if (m > 0 and pa < 0.05) else ("REFUTED" if lo <= 0 <= hi or m <= 0 else "inconclusive")
        nconf += verdict == "CONFIRMED"
        print(f"  {name:32s} n {n:2d}  {100*m:+.2f} pp IC95 [{100*lo:+.2f}; {100*hi:+.2f}] p {p:.2e} Holm {pa:.2e} "
              f"in favour {pos}/{n} sign p {sign_p(d):.4f} -> {verdict}")
    print(f"  Pairs confirmed: {nconf}/{len(res)}. Overall (>= 4 of 5): {'CONFIRMED' if nconf >= 4 else 'NOT CONFIRMED'}")

print("\nSECONDARY (descriptive, no correction; positive = first arm better)")
pairs_c = [("shape R - U", R, U), ("plasticity U - V", U, V), ("M - U (F12 replica)", M, U), ("M - V", M, V)]
if VALIDATE:
    pairs_c = [c for c in pairs_c if R not in c]
for (a, b), (raw, seeds) in data.items():
    n = len(seeds)
    print(f"  {a} -> {b} (n {n})")
    for k in (PRIMARY,) + SECONDARY:
        line = f"    {k:24s}"
        for label, x, y in pairs_c:
            m, lo, hi, p, pos, d = contrast(raw, seeds, x, y, k)
            line += f" | {label}: {fmt(m, lo, hi, p, pos, n)}"
        print(line)
    means = {arm: st.mean(raw[s][arm][PRIMARY] for s in seeds) for arm in ((M, U, V) if VALIDATE else (M, U, R, V))}
    print("    mean ret T1: " + "  ".join(f"{k.split('_')[1] if '_' in k else k} {v:.4f}" for k, v in means.items()))
