#!/usr/bin/env python3
"""SW1 result questions: answers computed from the results files (no hand numbers).

Usage: answer_sw1_questions.py [--root results/sw1_budget_sweep]
Prints (and writes <root>/answers.md) the four declared questions of
docs/notes/sw1_budget_sweep_design.md, each answer computed from the per-cell table
(analyze_sw1.cell_stats) with its own criterion:
  Q1 selection share vs budget: spread (max-min) of the share over the p values of the
     cell family; only |M-B| > 0.5 pp cells enter (the share is n/a otherwise).
  Q2 sign change: a term is called a sign change when the sign of the mean flips
     between two budgets of the same family and each side's 95% CI excludes 0.
  Q3 beta effect: beta 3 minus beta 30 at the same p, per term and baseline.
  Q4 anchor: where the T3c point (p 0.25, beta 30) sits among that family's cells
     (rank and value range per term), i.e. typical or extreme.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analyze_sw1 import BUDGETS, families, load_cell, roles, cell_stats, pp  # noqa: E402


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--root", default="results/sw1_budget_sweep")
    args = a.parse_args()
    root = Path(args.root)
    table = {}
    for label, setting, base, cells in families():
        base_runs = load_cell(root, setting, "base")
        for beta, budget, cell in cells:
            res = cell_stats(base_runs, load_cell(root, setting, cell), roles(setting, base, beta, budget))
            if res:
                table[(label, beta, budget)] = res
    out = ["# SW1: answers to the four declared questions (computed from the results files)", ""]
    # Q1
    out.append("## Q1: does the selection share move with the budget?")
    for label, setting, base, cells in families():
        for beta in sorted({b for b, _, _ in cells}, key=lambda x: (x == "-", x)):
            pts = [(p, table[(label, beta, p)]) for p in BUDGETS if (label, beta, p) in table]
            na = [p for p, r in pts if r["share"] is None]
            vals = [(p, r["share"]) for p, r in pts if r["share"] is not None]
            if len(vals) >= 2:
                lo, hi = min(v for _, v in vals), max(v for _, v in vals)
                out.append(f"- {label} beta {beta}: share {', '.join(f'p{p} {v:.2f}' for p, v in vals)}; "
                           f"spread {hi - lo:.2f}; n/a at {na or 'none'}")
            elif vals:
                out.append(f"- {label} beta {beta}: only p{vals[0][0]} has a share ({vals[0][1]:.2f}); "
                           f"spread not measurable; n/a at {na or 'none'}")
            elif pts:
                out.append(f"- {label} beta {beta}: share n/a in every measured cell (|M-B| <= 0.5 pp); "
                           f"n/a at {na}")
    # Q2
    out.append("\n## Q2: does any term change sign across budgets?")
    for label, setting, base, cells in families():
        for beta in sorted({b for b, _, _ in cells}, key=lambda x: (x == "-", x)):
            for name in ("U-B", "R-U", "M-R", "M-U", "M-B"):
                signs, backed = {}, []
                for p in BUDGETS:
                    r = table.get((label, beta, p))
                    if r is None:
                        continue
                    m, lo, hi, k, n = r["terms"][name]
                    if m > 0:
                        signs[p] = "+"
                    elif m < 0:
                        signs[p] = "-"
                    if lo > 0 or hi < 0:
                        backed.append(p)
                if len(set(signs.values())) > 1:
                    tag = ("CI-backed" if len(backed) >= 2
                           else "means only (CI includes 0 on the near-zero side)")
                    out.append(f"- SIGN CHANGE ({tag}): {label} beta {beta} {name}: "
                               + ", ".join(f"p{p} {s}" for p, s in signs.items())
                               + f" (CI excludes 0 at {backed if backed else "none"})")
    out.append("(the hard-mask host has no beta; lines marked means only are directional, "
               "not CI-backed)")
    # Q3
    out.append("\n## Q3: does beta change the picture?")
    for label, setting, base, cells in families():
        if setting != "split":
            continue
        for p in BUDGETS:
            a3, a30 = table.get((label, "3", p)), table.get((label, "30", p))
            if not (a3 and a30):
                continue
            parts = []
            for name in ("U-B", "R-U", "M-R", "M-U", "M-B"):
                d = a3["terms"][name][0] - a30["terms"][name][0]
                flip = ""
                if a3["terms"][name][1] > 0 > a30["terms"][name][2]:
                    flip = " (sign flip, CI-backed)"
                elif a30["terms"][name][1] > 0 > a3["terms"][name][2]:
                    flip = " (sign flip, CI-backed)"
                parts.append(f"{name} {pp(d)}{flip}")
            s3, s30 = a3["share"], a30["share"]
            out.append(f"- {label} p{p}: beta3 minus beta30: " + ", ".join(parts)
                       + f"; share beta3 {'n/a' if s3 is None else f'{s3:.2f}'} "
                         f"beta30 {'n/a' if s30 is None else f'{s30:.2f}'}")
    # Q4
    out.append("\n## Q4: is the T3c point (p 0.25) typical or extreme?")
    for label, setting, base, cells in families():
        key = (label, "30" if setting == "split" else "-", "0.25")
        if key not in table:
            continue
        others = [table[(label, b, p)] for b, p, _ in cells if (label, b, p) in table]
        parts = []
        for name in ("U-B", "R-U", "M-R", "M-U", "M-B"):
            vals = sorted(r["terms"][name][0] for r in others)
            v = table[key]["terms"][name][0]
            rank = vals.index(v) + 1
            parts.append(f"{name} {pp(v)} rank {rank}/{len(vals)} "
                         f"(range {pp(vals[0])} to {pp(vals[-1])})")
        out.append(f"- {label} (p 0.25, beta 30): " + "; ".join(parts))
    text = "\n".join(out) + "\n"
    (root / "answers.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
