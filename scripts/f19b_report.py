#!/usr/bin/env python3
"""F19b report: Stage A tables and Stage B contrasts as markdown (numbers only from result files).

  python scripts/f19b_report.py A   -> results/f19b_sweep/report_stageA.md (needs stageA_table.json)
  python scripts/f19b_report.py B   -> results/f19b_sweep/report_stageB.md (+ stageB_summary.json)
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "f19b_sweep"
HOSTS = ("split_replay", "split_noreplay", "permuted_noreplay")
sys.path.insert(0, str(ROOT / "scripts"))
from f19b_select import pooled, NONTRIVIAL_FRAC, NONTRIVIAL_STD  # noqa: E402
from f19b_queue import SEEDS_B  # noqa: E402


def fmt_cfg(r):
    return f"{r['lr']:g} | {r['sigma']:g} | {r['beta']:g} | {r['wd']:g} | {r['scaling']}"


def stage_a():
    rows = json.loads((OUT / "stageA_table.json").read_text())
    meta = json.loads((OUT / "stageB_selection_meta.json").read_text())
    L = ["# F19b Stage A (screen, seed 31000007, 10 epochs/task, arms V and M)\n",
         f"Non-trivial dispersion: pooled std >= {NONTRIVIAL_STD} or pooled fraction<0.25 >= {NONTRIVIAL_FRAC}"
         " (pooled = every step of every stage, all weights).\n"]
    head = ("| lr | sigma | beta | wd | scaling | FAA V | FAA M | M-V pp | E_M | std | frac<0.25 | "
            "max_raw_u (final) | arg p99 / max (final) |")
    sep = "|" + "---|" * 13
    for host in HOSTS:
        hr = [r for r in rows if r["host"] == host]
        if not hr:
            continue
        nt = [r for r in hr if r["nontrivial"]]
        L.append(f"\n## {host}: {len(hr)} M configs, {len({(r['lr'], r['sigma'], r['wd']) for r in hr})} V configs\n")
        L.append(f"- best FAA(V) {meta[host]['best_faa_v']:.4f}; best FAA(M) {meta[host]['best_faa_m']:.4f}; "
                 f"configs eligible for rule (c): {meta[host]['eligible_for_c']}")
        L.append(f"- non-trivial dispersion: {len(nt)}/{len(hr)} configs")
        mv = sum(1 for r in hr if r["faa_m"] > r["faa_v"])
        L.append(f"- FAA(M) > FAA(V) (1 seed): {mv}/{len(hr)} configs")
        stds = sorted(r["acc_std"] for r in hr)
        L.append(f"- pooled std of M's factor: min {stds[0]:.4f}, median {stds[len(stds) // 2]:.4f}, max {stds[-1]:.4f}")
        emv = sorted(r["e_m"] for r in hr)
        L.append(f"- E_M (run mean factor): min {emv[0]:.4f}, median {emv[len(emv) // 2]:.4f}, max {emv[-1]:.4f}")
        if nt:
            for key in ("scaling", "beta", "lr", "sigma", "wd"):
                c = Counter(r[key] for r in nt)
                tot = Counter(r[key] for r in hr)
                L.append(f"- non-trivial by {key}: " + ", ".join(f"{k:g}: {c[k]}/{tot[k]}" if not isinstance(k, str)
                                                                  else f"{k}: {c[k]}/{tot[k]}" for k in sorted(tot)))
        for title, key in (("Top 8 by FAA(M)", lambda r: -r["faa_m"]),
                           ("Top 8 by dispersion (pooled std)", lambda r: (-r["acc_std"], -r["acc_frac_lt_0.25"]))):
            L.append(f"\n### {host}: {title}\n")
            L.append(head)
            L.append(sep)
            for r in sorted(hr, key=key)[:8]:
                L.append(f"| {fmt_cfg(r)} | {r['faa_v']:.4f} | {r['faa_m']:.4f} | {100 * (r['faa_m'] - r['faa_v']):+.2f} | "
                         f"{r['e_m']:.4f} | {r['acc_std']:.4f} | {r['acc_frac_lt_0.25']:.4f} | "
                         f"{r['final_max_raw_u']:.3e} | {r['final_arg_p99']:.3g} / {r['final_arg_max']:.3g} |")
        L.append(f"\n### {host}: V by (lr, sigma, wd)\n")
        vs = sorted({(r['lr'], r['sigma'], r['wd'], r['faa_v']) for r in hr}, key=lambda t: -t[3])
        L.append("| lr | sigma | wd | FAA V |\n|---|---|---|---|")
        for lr, s, wd, v in vs[:10]:
            L.append(f"| {lr:g} | {s:g} | {wd:g} | {v:.4f} |")
        L.append(f"(top 10 of {len(vs)})")
    (OUT / "report_stageA.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def stats(xs):
    pos = sum(1 for x in xs if x > 0)
    neg = sum(1 for x in xs if x < 0)
    return {"mean_pp": 100 * sum(xs) / len(xs), "min_pp": 100 * min(xs), "max_pp": 100 * max(xs),
            "pos": pos, "neg": neg, "zero": len(xs) - pos - neg, "n": len(xs)}


def stage_b():
    sel = json.loads((OUT / "stageB_configs.json").read_text())
    summary = {}
    L = ["# F19b Stage B (decomposition, seeds 31006014/31012021/31018028, arms V M R U; U chained to E_M)\n",
         "FAA contrasts in pp: mean [min; max] (signs +/-/0). Descriptive only, 3 seeds, no p-values.\n"]
    for host in HOSTS:
        if host not in sel:
            continue
        L.append(f"\n## {host}\n")
        L.append("| config (labels) | lr | sigma | beta | wd | scaling | ep | n | FAA V | FAA M | M-R | U-V | R-U | M-U | M-V | "
                 "M std | M frac<0.25 | max_raw_u | max abs(E_M-E_U) |")
        L.append("|" + "---|" * 20)
        summary[host] = []
        for c in sel[host]:
            runs = []
            for seed in SEEDS_B:
                parts = [OUT / "stageB" / host / f"{c['id']}__seed{seed}__{a}.json" for a in ("MU", "V", "R")]
                if all(p.is_file() for p in parts):
                    merged = {"job": {"seed": seed}, "arms": {}}
                    for p in parts:
                        merged["arms"].update(json.loads(p.read_text())["arms"])
                    runs.append(merged)
            if not runs:
                L.append(f"| {','.join(c['labels'])} | (not run) |")
                continue
            fa = defaultdict(list)
            stds, fr, mru, de = [], [], [], []
            for r in runs:
                for k in "VMRU":
                    fa[k].append(r["arms"][k]["metrics"]["final_average_accuracy"])
                p = pooled(r["arms"]["M"]["upgd_history"])
                stds.append(p["std"]); fr.append(p["frac_lt_0.25"])
                mru.append(r["arms"]["M"]["upgd_history"][-1]["dispersion"]["max_raw_u"])
                de.append(abs(r["arms"]["M"]["upgd_history"][-1]["factor_mean"]
                              - r["arms"]["U"]["upgd_history"][-1]["factor_mean"]))
            n = len(runs)
            con = {name: stats([fa[a][i] - fa[b][i] for i in range(n)])
                   for name, a, b in (("M-R", "M", "R"), ("U-V", "U", "V"), ("R-U", "R", "U"),
                                      ("M-U", "M", "U"), ("M-V", "M", "V"))}
            entry = {"config": c, "n": n, "faa": dict(fa), "contrasts": con,
                     "m_pooled_std": stds, "m_frac_lt_0.25": fr, "max_raw_u": mru, "abs_e_m_minus_e_u": de,
                     "seeds": [r["job"]["seed"] for r in runs],
                     "nontrivial": (sum(stds) / n >= NONTRIVIAL_STD) or (sum(fr) / n >= NONTRIVIAL_FRAC)}
            summary[host].append(entry)
            cs = " | ".join(f"{v['mean_pp']:+.2f} [{v['min_pp']:+.2f}; {v['max_pp']:+.2f}] ({v['pos']}/{v['neg']}/{v['zero']})"
                            for v in con.values())
            L.append(f"| {','.join(c['labels'])} | {c['lr']:g} | {c['sigma']:g} | {c['beta']:g} | {c['wd']:g} | "
                     f"{c['scaling']} | {c['epochs']} | {n} | {sum(fa['V']) / n:.4f} | {sum(fa['M']) / n:.4f} | {cs} | "
                     f"{sum(stds) / n:.4f} | {sum(fr) / n:.4f} | {sum(mru) / n:.3e} | {max(de):.1e} |")
    (OUT / "stageB_summary.json").write_text(json.dumps(summary, indent=1))
    (OUT / "report_stageB.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"A": stage_a, "B": stage_b}[sys.argv[1]]()
