#!/usr/bin/env python3
"""F19b: Stage A summary table + Stage B config selection (rules fixed in the design note).

  python scripts/f19b_select.py            -> results/f19b_sweep/stageA_table.json/.csv
                                              and results/f19b_sweep/stageB_configs.json
Only reads Stage A JSONs. Rules: docs/notes/f19_upgd_sweep_design.md, section Stage B.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "f19b_sweep"
HOSTS = ("split_replay", "split_noreplay", "permuted_noreplay")
NONTRIVIAL_STD, NONTRIVIAL_FRAC = 0.05, 0.05
# Budget rule step 1 (design note) applied at launch: weight_decay 1e-3 dropped from Stage A
# for every host. Placeholders and the few wd 1e-3 runs that finished are ignored here.
DROPPED_WD = (1e-3,)
README = dict(lr=1e-5, sigma=1e-3, beta=0.999, wd=1e-3, scaling="global", epochs=10)
F19 = dict(lr=0.03, sigma=1e-3, beta=0.999, wd=0.0, scaling="global", epochs=10)


def pooled(history):
    s = ss = n = 0.0
    fr = {}
    for h in history:
        acc = h["dispersion"]["accumulated"]
        s += acc["sum"]; ss += acc["sumsq"]; n += acc["elements"]
        for k, v in acc["fraction_counts"].items():
            fr[k] = fr.get(k, 0) + v
    mean = s / n
    return {"mean": mean, "std": max(ss / n - mean * mean, 0.0) ** 0.5,
            **{f"frac_{k}": v / n for k, v in fr.items()}}


def faa(arm):
    return arm["metrics"]["final_average_accuracy"]


def stage_a_rows(host):
    d = OUT / "stageA" / host
    vs = {}
    for f in d.glob("V_*.json"):
        j = json.loads(f.read_text())
        if "job" not in j or j["job"]["wd"] in DROPPED_WD:
            continue
        k = (j["job"]["lr"], j["job"]["sigma"], j["job"]["wd"])
        vs[k] = faa(j["arms"]["V"])
    rows = []
    for f in sorted(d.glob("M_*.json")):
        j = json.loads(f.read_text())
        if "job" not in j or j["job"]["wd"] in DROPPED_WD:
            continue
        jb, m = j["job"], j["arms"]["M"]
        k = (jb["lr"], jb["sigma"], jb["wd"])
        hist = m["upgd_history"]
        p = pooled(hist)
        last = hist[-1]["dispersion"]
        rows.append({
            "host": host, "lr": jb["lr"], "sigma": jb["sigma"], "beta": jb["beta"], "wd": jb["wd"],
            "scaling": jb["scaling"], "epochs": jb["epochs"],
            "faa_v": vs.get(k), "faa_m": faa(m), "e_m": hist[-1]["factor_mean"],
            "acc_std": p["std"], "acc_frac_lt_0.25": p["frac_lt_0.25"],
            "acc_frac_lt_0.1": p["frac_lt_0.1"], "acc_frac_gt_0.6": p["frac_gt_0.6"],
            "final_snapshot_std": last["snapshot"]["std"],
            "final_max_raw_u": last["max_raw_u"],
            "final_arg_p99": last["sigmoid_arg"]["quantiles"]["p99"],
            "final_arg_max": last["sigmoid_arg"]["max"],
            "final_unit_frac_lt_0.25": last["units"]["frac_units_mean_lt_0.25"],
        })
        rows[-1]["nontrivial"] = (rows[-1]["acc_std"] >= NONTRIVIAL_STD
                                  or rows[-1]["acc_frac_lt_0.25"] >= NONTRIVIAL_FRAC)
    return rows


def cfg(r, **over):
    c = {k: r[k] for k in ("lr", "sigma", "beta", "wd", "scaling", "epochs")}
    c.update(over)
    return c


def cid(c):
    return (f"lr{c['lr']:g}_s{c['sigma']:g}_wd{c['wd']:g}_b{c['beta']:g}_{c['scaling']}"
            f"_e{c['epochs']}")


def select(rows):
    vrows = [r for r in rows if r["faa_v"] is not None]
    best_v = max(round(r["faa_v"], 4) for r in vrows)
    # (a) best FAA(V); UPGD knobs at paper defaults (beta 0.999, global); ties smaller lr/sigma, wd 0
    a_cands = sorted({(r["lr"], r["sigma"], r["wd"]) for r in vrows if round(r["faa_v"], 4) == best_v})
    lr, s, wd = a_cands[0]
    a = dict(lr=lr, sigma=s, beta=0.999, wd=wd, scaling="global", epochs=10)
    # (b) best FAA(M); ties smaller lr, sigma, wd 0, global, smaller beta
    best_m = max(round(r["faa_m"], 4) for r in rows)
    b_r = sorted((r for r in rows if round(r["faa_m"], 4) == best_m),
                 key=lambda r: (r["lr"], r["sigma"], r["wd"], r["scaling"] != "global", r["beta"]))[0]
    b = cfg(b_r)
    # (c) top-3 dispersion among FAA(V) >= best_v - 0.05; ties frac<0.25, then FAA(M)
    elig = [r for r in vrows if r["faa_v"] >= best_v - 0.05]
    nz = lambda x: -1.0 if x != x else x  # NaN (diverged M) never wins a dispersion pick
    c_r = sorted(elig, key=lambda r: (-nz(r["acc_std"]), -nz(r["acc_frac_lt_0.25"]), -r["faa_m"]))[:3]
    picks = [("a", a), ("b", b)] + [(f"c{i + 1}", cfg(r)) for i, r in enumerate(c_r)]
    picks += [("d", dict(README)), ("e", dict(F19)),
              ("a1", dict(a, epochs=1)), ("b1", dict(b, epochs=1))]
    merged = {}
    for label, c in picks:
        k = cid(c)
        if k in merged:
            merged[k]["labels"].append(label)
        else:
            merged[k] = dict(c, id=k, labels=[label])
    return list(merged.values()), {"best_faa_v": best_v, "best_faa_m": best_m,
                                   "eligible_for_c": len(elig)}


def main():
    table, sel, meta = [], {}, {}
    for host in HOSTS:
        rows = stage_a_rows(host)
        table += rows
        if rows:
            sel[host], meta[host] = select(rows)
    (OUT / "stageA_table.json").write_text(json.dumps(table, indent=1))
    if table:
        with open(OUT / "stageA_table.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    (OUT / "stageB_configs.json").write_text(json.dumps(sel, indent=1))
    (OUT / "stageB_selection_meta.json").write_text(json.dumps(meta, indent=1))
    for host in sel:
        print(host, meta[host], len(sel[host]), "configs")
        for c in sel[host]:
            print("  ", c["labels"], c["id"])


if __name__ == "__main__":
    main()
