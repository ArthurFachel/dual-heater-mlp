#!/usr/bin/env python3
"""SW1 analysis (exploratory, descriptive). Design: docs/notes/sw1_budget_sweep_design.md.

Usage
  analyze_sw1.py [--root results/sw1_budget_sweep]
      writes <root>/analysis.txt, <root>/tables.md, <root>/sw1_terms.{pdf,png}
  analyze_sw1.py --validate-t3c <anchor_root> <t3c_split_dir> <t3c_permuted_dir>
      anchor reproduction + analysis validation: every arm's FAA in the anchor run
      must equal T3c's saved results.json exactly, and the terms computed here from
      the anchor run must equal the same terms computed from T3c's files.

Per (host, baseline, cell): FAA paired differences U-B, R-U, M-R, M-U, M-B (mean,
95% t CI, k/n = seeds with a positive difference), realized mean plasticity E of M,
U, R (surface_plasticity_history, boundaries that precede a training task), the
plastic unit fraction from capacity_history, and the selection share (M-R)/(M-B)
only when |M-B| > 0.5 pp (else n/a). No p-values, no promotion of any cell.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import statistics as st
import sys
from pathlib import Path

from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_sw1_budget_sweep import (  # noqa: E402
    BASELINES,
    BETAS,
    BUDGETS,
    arm_names,
    permuted_cell,
    split_cell,
)

FAA = "final_average_accuracy"
TERMS = (("U-B", "U", "B"), ("R-U", "R", "U"), ("M-R", "M", "R"), ("M-U", "M", "U"),
         ("M-B", "M", "B"))
SHARE_MIN = 0.005  # |M-B| threshold for the selection share (0.5 pp)
PERM_ROLES = {"B": "vanilla", "M": "hard_freeze", "U": "uniform_hard_freeze",
              "R": "random_fixed_hard_freeze"}


def load_cell(root: Path, setting: str, cell: str) -> dict[int, dict]:
    out = {}
    pattern = str(root / setting / cell / "run_*" / "seed_*" / "results.json")
    for f in sorted(glob.glob(pattern)):
        seed = int(f.split("seed_")[-1].split("/")[0])
        out[seed] = json.load(open(f))
    return out


def ci(d: list[float]) -> tuple[float, float, float, int, int]:
    m = st.mean(d)
    if len(d) > 1:
        h = stats.t.ppf(0.975, len(d) - 1) * st.stdev(d) / math.sqrt(len(d))
    else:
        h = float("nan")
    return m, m - h, m + h, sum(x > 0 for x in d), len(d)


def realized(result: dict) -> tuple[float | None, float | None]:
    """(E, plastic unit fraction), averaged over the boundaries before a training task."""
    sp = result.get("surface_plasticity_history") or []
    cap = result.get("capacity_history") or []
    e = st.mean(sp[:-1]) if len(sp) > 1 else None
    u = (st.mean(st.mean(x["plastic_fraction"] for x in b) for b in cap[:-1])
         if len(cap) > 1 else None)
    return e, u


def families():
    """(host label, setting, baseline key, cells: [(beta, budget, arm-cell)])."""
    fam = []
    for b in BASELINES:
        cells = [(beta, p, split_cell(beta, p)) for beta in BETAS for p in BUDGETS]
        fam.append((f"MLP-S {b}", "split", b, cells))
    fam.append(("MLP-P hard", "permuted", "vanilla",
                [("-", p, permuted_cell(p)) for p in BUDGETS]))
    return fam


def roles(setting: str, base: str, beta: str, budget: str) -> dict[str, str]:
    return arm_names(base, beta, budget) if setting == "split" else dict(PERM_ROLES)


def cell_stats(base_runs: dict, arm_runs: dict, names: dict[str, str]) -> dict | None:
    seeds = sorted(s for s in arm_runs if s in base_runs
                   and all(names[r] in arm_runs[s] for r in "MUR")
                   and names["B"] in base_runs[s])
    if not seeds:
        return None
    faa = {r: [(base_runs if r == "B" else arm_runs)[s][names[r]]["metrics"][FAA]
               for s in seeds] for r in "BMUR"}
    out = {"n": len(seeds), "seeds": seeds,
           "mean": {r: st.mean(v) for r, v in faa.items()}, "terms": {}}
    for label, a, b in TERMS:
        out["terms"][label] = ci([x - y for x, y in zip(faa[a], faa[b])])
    for r in "MUR":
        es, us = zip(*(realized(arm_runs[s][names[r]]) for s in seeds))
        out[f"E_{r}"] = st.mean(es) if all(e is not None for e in es) else None
        out[f"units_{r}"] = st.mean(us) if all(u is not None for u in us) else None
    mb, mr = out["terms"]["M-B"][0], out["terms"]["M-R"][0]
    out["share"] = (mr / mb) if abs(mb) > SHARE_MIN else None
    return out


def pp(x: float) -> str:
    return f"{100 * x:+.2f}"


def fmt_term(t) -> str:
    m, lo, hi, k, n = t
    return f"{pp(m)} [{pp(lo)};{pp(hi)}] {k}/{n}"


def analyze(root: Path) -> dict:
    table = {}
    for label, setting, base, cells in families():
        base_runs = load_cell(root, setting, "base")
        for beta, budget, cell in cells:
            names = roles(setting, base, beta, budget)
            res = cell_stats(base_runs, load_cell(root, setting, cell), names)
            if res is not None:
                table[(label, beta, budget)] = res
    return table


def report(table: dict, planned_cells: int) -> tuple[str, str]:
    lines, md = [], []
    lines.append("SW1 budget x beta sweep, four-arm decomposition (EXPLORATORY, descriptive)")
    lines.append("FAA paired differences in pp: mean [95% t CI] k/n (k = seeds with diff > 0)")
    lines.append(f"cells with data: {len(table)} / {planned_cells} planned (host x baseline x cell)")
    lines.append("E = realized mean surface plasticity (mask mean over covered entries, "
                 "boundaries before a training task); units = plastic unit fraction")
    lines.append("share = (M-R)/(M-B), only when |M-B| > 0.5 pp")
    for label, setting, base, cells in families():
        rows = [(beta, budget, table.get((label, beta, budget))) for beta, budget, _ in cells]
        if not any(r for *_, r in rows):
            continue
        lines.append("")
        lines.append(f"== {label}")
        md.append(f"\n**{label}** (FAA differences in pp, mean [95% CI] k/n)\n")
        md.append("| beta | p | n | U-B | R-U | M-R | M-U | M-B | share | E_M | E_U | E_R |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for beta, budget, r in rows:
            if r is None:
                lines.append(f"  beta {beta:>2s} p {budget:<4s}: no data")
                md.append(f"| {beta} | {budget} | 0 | | | | | | | | | |")
                continue
            t = r["terms"]
            share = "n/a" if r["share"] is None else f"{r['share']:.2f}"
            e = {x: ("-" if r[f"E_{x}"] is None else f"{r[f'E_{x}']:.3f}") for x in "MUR"}
            un = {x: ("-" if r[f"units_{x}"] is None else f"{r[f'units_{x}']:.3f}") for x in "MUR"}
            lines.append(
                f"  beta {beta:>2s} p {budget:<4s} n={r['n']:2d} FAA B {100*r['mean']['B']:.2f} "
                f"M {100*r['mean']['M']:.2f} U {100*r['mean']['U']:.2f} R {100*r['mean']['R']:.2f}")
            for name in ("U-B", "R-U", "M-R", "M-U", "M-B"):
                lines.append(f"      {name:4s} {fmt_term(t[name])}")
            lines.append(f"      share {share}   E M/U/R {e['M']}/{e['U']}/{e['R']}   "
                         f"units M/U/R {un['M']}/{un['U']}/{un['R']}")
            md.append(f"| {beta} | {budget} | {r['n']} | " + " | ".join(
                fmt_term(t[n]) for n in ("U-B", "R-U", "M-R", "M-U", "M-B"))
                + f" | {share} | {e['M']} | {e['U']} | {e['R']} |")
    lines.append("")
    lines.append("== Derived summaries (descriptive)")
    md.append("\n**Derived summaries**\n")
    for label, setting, base, cells in families():
        betas = sorted({b for b, _, _ in cells}, key=lambda x: (x == "-", x))
        for beta in betas:
            rs = [(p, table.get((label, beta, p))) for p in BUDGETS]
            rs = [(p, r) for p, r in rs if r is not None]
            if not rs:
                continue
            shares = [(p, r["share"]) for p, r in rs]
            s_txt = ", ".join(f"p{p}: {'n/a' if s is None else f'{s:.2f}'}" for p, s in shares)
            num = [s for _, s in shares if s is not None]
            rng = f"range {min(num):.2f} to {max(num):.2f}" if len(num) >= 2 else "range n/a"
            flips = []
            for name in ("U-B", "R-U", "M-R", "M-B"):
                signs = {math.copysign(1, r["terms"][name][0]) for _, r in rs
                         if r["terms"][name][0] != 0}
                ci_pos = [p for p, r in rs if r["terms"][name][1] > 0]
                ci_neg = [p for p, r in rs if r["terms"][name][2] < 0]
                # a flip counts as CI-backed when at least one endpoint's 95% CI
                # excludes zero (the other endpoint may be a near-zero opposite sign)
                if len(signs) > 1 and (ci_pos or ci_neg):
                    flips.append(f"{name} (CI-backed; CI>0 at {ci_pos or '-'}, "
                                 f"CI<0 at {ci_neg or '-'})")
            line = (f"  {label} beta {beta}: share {s_txt} ({rng}); sign changes across budgets: "
                    + ("; ".join(flips) if flips else "none"))
            lines.append(line)
            md.append(f"- {line.strip()}")
    for label, setting, base, cells in families():
        if setting != "split":
            continue
        diffs = []
        for p in BUDGETS:
            a, b = table.get((label, "3", p)), table.get((label, "30", p))
            if a and b:
                diffs.append(f"p{p}: " + ", ".join(
                    f"{n} {pp(a['terms'][n][0] - b['terms'][n][0])}" for n in ("U-B", "R-U", "M-R", "M-B")))
        if diffs:
            line = f"  {label} beta3 - beta30 (means, pp): " + "; ".join(diffs)
            lines.append(line)
            md.append(f"- {line.strip()}")
    for label, setting, base, cells in families():
        anchor_key = (label, "30" if setting == "split" else "-", "0.25")
        if anchor_key not in table:
            continue
        others = [table[(label, b, p)] for b, p, _ in cells if (label, b, p) in table]
        parts = []
        for name in ("U-B", "R-U", "M-R", "M-B"):
            vals = sorted(r["terms"][name][0] for r in others)
            v = table[anchor_key]["terms"][name][0]
            rank = vals.index(v) + 1
            parts.append(f"{name} {pp(v)} rank {rank}/{len(vals)} (range {pp(vals[0])} to {pp(vals[-1])})")
        line = f"  {label} anchor (T3c point) among its cells: " + "; ".join(parts)
        lines.append(line)
        md.append(f"- {line.strip()}")
    return "\n".join(lines) + "\n", "\n".join(md) + "\n"


def figure(table: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fams = families()
    fig, axes = plt.subplots(1, len(fams), figsize=(4.2 * len(fams), 3.6), sharey=False)
    colors = {"U-B": "tab:blue", "R-U": "tab:orange", "M-R": "tab:green", "M-B": "tab:gray"}
    for ax, (label, setting, base, cells) in zip(axes, fams):
        betas = sorted({b for b, _, _ in cells}, key=lambda x: (x == "-", x))
        for beta in betas:
            style = {"30": "-", "-": "-", "3": "--"}[beta]
            for name, color in colors.items():
                pts = [(float(p), table[(label, beta, p)]["terms"][name]) for p in BUDGETS
                       if (label, beta, p) in table]
                if not pts:
                    continue
                x = [a for a, _ in pts]
                y = [100 * t[0] for _, t in pts]
                lo = [100 * (t[0] - t[1]) for _, t in pts]
                hi = [100 * (t[2] - t[0]) for _, t in pts]
                lab = name if beta in ("30", "-") else None
                ax.errorbar(x, y, yerr=[lo, hi], color=color, linestyle=style, marker="o",
                            markersize=3, capsize=2, linewidth=1.2, label=lab)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("plasticity budget p")
        ax.set_xticks([float(p) for p in BUDGETS])
    axes[0].set_ylabel("FAA difference (pp)")
    handles, labels = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D

    handles += [Line2D([], [], color="black", linestyle="-"), Line2D([], [], color="black", linestyle="--")]
    labels += ["beta 30 (hard: n/a)", "beta 3"]
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.suptitle("SW1 (exploratory): four-arm decomposition vs plasticity budget, 95% t CI", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=150)


def validate_t3c(anchor: Path, t3c_split: Path, t3c_perm: Path, present_only: bool = False) -> int:
    """Anchor reproduction: exact FAA equality per arm and seed, then the terms."""
    bad = 0
    print("ANCHOR REPRODUCTION: FAA(anchor run, new code) vs FAA(T3c results.json)")
    for setting, t3c_dir, cells in (("split", t3c_split, ("base", "beta30_p0.25")),
                                    ("permuted", t3c_perm, ("base", "p0.25"))):
        runs = {}
        for cell in cells:
            for seed, res in load_cell(anchor, setting, cell).items():
                runs.setdefault(seed, {}).update(res)
        for seed in sorted(runs):
            ref = json.load(open(t3c_dir / f"seed_{seed}" / "results.json"))
            for arm in sorted(ref):
                if arm not in runs[seed]:
                    if not present_only:
                        print(f"  MISSING {setting} seed {seed} {arm}")
                        bad += 1
                    continue
                a, b = runs[seed][arm]["metrics"][FAA], ref[arm]["metrics"][FAA]
                ok = a == b
                bad += not ok
                print(f"  {'OK  ' if ok else 'DIFF'} {setting:8s} seed {seed} {arm:58s} "
                      f"new {a!r} t3c {b!r}")
    # terms from T3c files restricted to the anchor seeds, same code path
    print("\nTERMS on the anchor seeds: this script on the anchor run vs on T3c's files")
    table_new = analyze(anchor)
    for label, setting, base, cells in families():
        key = (label, "30" if setting == "split" else "-", "0.25")
        t3c_dir = t3c_split if setting == "split" else t3c_perm
        r_new = table_new.get(key)
        if r_new is None:
            print(f"  {label}: no seed with both the base and the anchor cell")
            bad += not present_only
            continue
        names = roles(setting, base, key[1], "0.25")
        t3c_runs = {s: json.load(open(t3c_dir / f"seed_{s}" / "results.json")) for s in r_new["seeds"]}
        r_old = cell_stats(t3c_runs, t3c_runs, names)
        for name in ("U-B", "R-U", "M-R", "M-U", "M-B"):
            same = all(abs(x - y) < 1e-12 for x, y in zip(r_new["terms"][name][:3], r_old["terms"][name][:3]))
            same &= r_new["terms"][name][3:] == r_old["terms"][name][3:]
            bad += not same
            print(f"  {'OK  ' if same else 'DIFF'} {label:22s} {name}: new {fmt_term(r_new['terms'][name])}"
                  f" | t3c {fmt_term(r_old['terms'][name])}")
    print(f"\nVERDICT: {'REPRODUCED (exact)' if bad == 0 else f'NOT REPRODUCED ({bad} mismatches)'}")
    return bad


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/sw1_budget_sweep")
    p.add_argument("--validate-t3c", nargs=3, metavar=("ANCHOR", "T3C_SPLIT", "T3C_PERM"))
    p.add_argument("--present-only", action="store_true",
                   help="with --validate-t3c: compare only the arms present in ANCHOR")
    a = p.parse_args()
    if a.validate_t3c:
        sys.exit(1 if validate_t3c(*map(Path, a.validate_t3c), present_only=a.present_only) else 0)
    root = Path(a.root)
    table = analyze(root)
    planned = len(BASELINES) * len(BETAS) * len(BUDGETS) + len(BUDGETS)
    text, md = report(table, planned)
    (root / "analysis.txt").write_text(text)
    (root / "tables.md").write_text(md)
    if table:
        figure(table, root / "sw1_terms")
    print(text)


if __name__ == "__main__":
    main()
