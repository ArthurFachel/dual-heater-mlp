#!/usr/bin/env python3
"""Pre-declared analysis for docs/protocols/confirmatory_f19_upgd_decomp.md (F19).

Written and validated (on the exploratory calibration output) BEFORE the confirmatory run.
Usage:
  analyze_f19.py [results/f19_upgd_decomp]
Reads seed_*/summary.csv (endpoints), seed_*/results.json (upgd_history) and
seed_*/config.json (frozen hyperparameters). Integrity is printed before the primary.
"""
import csv
import glob
import json
import math
import statistics as st
import sys

from scipy import stats

ROOT = sys.argv[1] if len(sys.argv) > 1 and __name__ == "__main__" else "results/f19_upgd_decomp"
V, M, U, R = "replay_upgd_vanilla", "replay_upgd", "replay_upgd_uniform", "replay_upgd_random_fixed"
ARMS = (V, M, U, R)
SEEDS = [23000011 + 8501 * k for k in range(20)]
FROZEN = {"upgd_lr": 0.03, "upgd_sigma": 0.001, "upgd_beta_utility": 0.999, "upgd_uniform_factor": 0.499}
E_CAL = 0.499
U_TOL = 1e-6      # U factor is a float32 tensor: float32(0.499) = 0.49900001287
ER_TOL = 0.01      # |E_M - E_R| above this invalidates (calibration spread ~3e-4)
EM_REPORT = 0.05   # |E_M - E_cal| above this is reported, not a failure
TASKS = 5
FAA = "final_average_accuracy"


def load(root):
    rows, raw, cfg = {}, {}, {}
    for f in sorted(glob.glob(f"{root}/seed_*/summary.csv")):
        seed = int(f.split("seed_")[1].split("/")[0])
        for r in csv.DictReader(open(f)):
            rows[(seed, r["method"])] = r
        for name, store in (("results.json", raw), ("config.json", cfg)):
            try:
                store[seed] = json.load(open(f.replace("summary.csv", name)))
            except FileNotFoundError:
                store[seed] = None
    return rows, raw, cfg


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    m = st.mean(d)
    se = st.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
    h = stats.t.ppf(0.975, len(d) - 1) * se if len(d) > 1 else float("nan")
    p = stats.ttest_rel(a, b).pvalue if len(d) > 1 else float("nan")
    return m, m - h, m + h, p, sum(x > 0 for x in d), len(d), d


def e_final(raw, seed, arm):
    return raw[seed][arm]["upgd_history"][-1]["factor_mean"]


def integrity(rows, raw, cfg, seeds):
    problems, notes = [], []
    if seeds != SEEDS:
        problems.append(f"G1 seeds: {len(seeds)} found, {len(set(SEEDS) - set(seeds))} protocol seeds "
                        f"missing, {len(set(seeds) - set(SEEDS))} extra")
    for s in seeds:
        miss = [a for a in ARMS if (s, a) not in rows]
        if miss or raw.get(s) is None or any(a not in raw[s] for a in ARMS):
            problems.append(f"G1 seed {s}: arms missing {miss or 'in results.json'}")
            continue
        c = cfg.get(s) or {}
        for k, want in FROZEN.items():
            if c.get(k) != want:
                problems.append(f"G2 seed {s}: {k} = {c.get(k)} (frozen {want})")
        if tuple(c.get("methods", ())) != ARMS:
            problems.append(f"G2 seed {s}: methods {c.get('methods')}")
        h = {a: raw[s][a].get("upgd_history", []) for a in ARMS}
        if any(len(h[a]) != TASKS or any(x["factor_mean"] is None for x in h[a]) for a in ARMS):
            problems.append(f"G1 seed {s}: upgd_history incomplete {[len(h[a]) for a in ARMS]}")
            continue
        if any(abs(x["factor_mean"] - 1.0) > 1e-12 for x in h[V]):
            problems.append(f"G3 seed {s}: V factor_mean {h[V][-1]['factor_mean']!r} != 1")
        if abs(h[U][-1]["factor_mean"] - E_CAL) >= U_TOL:
            problems.append(f"G4 seed {s}: U factor_mean {h[U][-1]['factor_mean']!r} vs E_cal {E_CAL}")
        dig = [x["perm_digest"] for x in h[R]]
        if dig[0] is None or len(set(dig)) != 1:
            problems.append(f"G5 seed {s}: R permutation not fixed {dig}")
        if any(x["perm_digest"] is not None for a in (V, M, U) for x in h[a]):
            problems.append(f"G5 seed {s}: a non-R arm carries a permutation")
        em, er = h[M][-1]["factor_mean"], h[R][-1]["factor_mean"]
        if not (0.0 < em < 1.0 and 0.0 < er < 1.0) or abs(em - er) > ER_TOL:
            problems.append(f"G6 seed {s}: E_M {em:.6f} E_R {er:.6f}")
        if abs(em - E_CAL) > EM_REPORT:
            notes.append(f"seed {s}: |E_M - E_cal| = {abs(em - E_CAL):.4f} > {EM_REPORT} (reported, not a failure)")
    return problems, notes


def main():
    rows, raw, cfg = load(ROOT)
    seeds = sorted({s for s, _ in rows})
    print(f"{ROOT}: n seeds = {len(seeds)} {seeds}")
    problems, notes = integrity(rows, raw, cfg, seeds)
    have = [s for s in seeds if all((s, a) in rows for a in ARMS) and raw.get(s)
            and all(len(raw[s][a].get("upgd_history", [])) == TASKS for a in ARMS)]
    v = lambda s, a, k=FAA: float(rows[(s, a)][k])

    print("\nINTEGRITY (checked before reading the primary)")
    if problems:
        for x in problems:
            print("  FAIL", x)
        print("VERDICT: INVALID (protocol section Integridade)")
    else:
        print(f"  OK: {len(SEEDS)}/{len(SEEDS)} seeds x 4 arms, frozen lr/sigma/beta/E_cal in every config, V factor 1, "
              f"|U - E_cal| < {U_TOL}, R permutation fixed, |E_M - E_R| <= {ER_TOL}")
    print(f"  E_M - E_cal per seed: " + " ".join(f"{e_final(raw, s, M) - E_CAL:+.4f}" for s in have))
    print(f"  |E_M - E_R| per seed: max {max(abs(e_final(raw, s, M) - e_final(raw, s, R)) for s in have):.6f}")
    print(f"  mean E_M {st.mean(e_final(raw, s, M) for s in have):.6f}  mean E_R "
          f"{st.mean(e_final(raw, s, R) for s in have):.6f}")
    for x in notes:
        print("  NOTE", x)

    m, lo, hi, p, pos, n, d = paired([v(s, M) for s in have], [v(s, R) for s in have])
    if m > 0 and p < 0.05:
        verdict = "CONFIRMED"
    elif lo <= 0 <= hi or m <= 0:
        verdict = "REFUTED"
    else:
        verdict = "inconclusive"
    bounded = " (null bounded within +-0.5 pp)" if verdict == "REFUTED" and -0.005 < lo and hi < 0.005 else ""
    nz = sum(x != 0 for x in d)
    sp = stats.binomtest(pos, nz).pvalue if nz else 1.0
    print("\nPRIMARY: selection = FAA(M) - FAA(R), paired t two-sided, alpha 0.05 (single test, no correction)")
    print(f"  UPGD M - R: {100*m:+.2f} pp IC95 [{100*lo:+.2f}; {100*hi:+.2f}] p {p:.2e} "
          f"{pos}/{n} sign p {sp:.4f} -> {verdict}{bounded}")

    print("\nSECONDARY (descriptive, no correction)")
    for name, a1, a2, k in (("plasticity U - V", U, V, FAA), ("shape R - U", R, U, FAA),
                            ("M - U", M, U, FAA), ("M - V", M, V, FAA),
                            ("forgetting M - R", M, R, "average_forgetting")):
        sm, slo, shi, sp_, spos, sn, _ = paired([v(s, a1, k) for s in have], [v(s, a2, k) for s in have])
        print(f"  {name}: {100*sm:+.2f} pp [{100*slo:+.2f}; {100*shi:+.2f}] {spos}/{sn} p {sp_:.2e}")
    print("  means FAA: " + "  ".join(f"{a} {st.mean(v(s, a) for s in have):.4f}" for a in ARMS))

    print("\nPER SEED (FAA; E = run-mean UPGD factor)")
    print("  seed      V       M       U       R       M-R      E_M      E_R")
    for s in have:
        print(f"  {s} {v(s, V):.4f}  {v(s, M):.4f}  {v(s, U):.4f}  {v(s, R):.4f}  "
              f"{100*(v(s, M) - v(s, R)):+6.2f}  {e_final(raw, s, M):.5f}  {e_final(raw, s, R):.5f}")


if __name__ == "__main__":
    main()
