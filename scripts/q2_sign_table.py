import sys
from pathlib import Path

sys.path.insert(0, "/mnt/B-SSD/fachel/dh-sweep-mlp")
from scripts.analyze_sw1 import families, load_cell, roles, cell_stats, BUDGETS, pp

root = Path("/mnt/B-SSD/fachel/dh-sweep-mlp/results/sw1_budget_sweep")
table = {}
for label, setting, base, cells in families():
    br = load_cell(root, setting, "base")
    for beta, budget, cell in cells:
        r = cell_stats(br, load_cell(root, setting, cell), roles(setting, base, beta, budget))
        if r:
            table[(label, beta, budget)] = r

out = ["## Q2 (part 2): full sign table of the per-budget means (all 36 cells, no filter)", ""]
out.append("Each row: term, mean at p=0.1/0.25/0.5/0.75, and the budget pairs where the")
out.append("mean changes sign; (CI) marks a pair where the 95% t CI excludes zero on the")
out.append("negative side and (0-now) where it does not (so the flip is directional only).")
for label, setting, base, cells in families():
    for beta in sorted({b for b, _, _ in cells}, key=lambda x: (x == "-", x)):
        out.append(f"\n**{label} beta {beta}**")
        for name in ("U-B", "R-U", "M-R", "M-U", "M-B"):
            pts = [(p, table[(label, beta, p)]["terms"][name])
                   for p in BUDGETS if (label, beta, p) in table]
            means = ", ".join(f"p{p} {pp(m)}" for p, (m, lo, hi, k, n) in pts)
            flips = []
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    pi, mi = pts[i][0], pts[i][1][0]
                    pj, mj = pts[j][0], pts[j][1][0]
                    if mi == 0 or mj == 0 or (mi > 0) == (mj > 0):
                        continue
                    neg = pts[i][1] if mi < 0 else pts[j][1]
                    pos = pts[i][1] if mi > 0 else pts[j][1]
                    tag = "CI" if neg[2] < 0 else "0-now"
                    pneg, ppos = (pts[i][0], pts[j][0]) if mi < 0 else (pts[j][0], pts[i][0])
                    flips.append(f"{pp(mi)} (p{pi}) vs {pp(mj)} (p{pj}) neg side p{pneg} {tag}")
            out.append(f"- {name}: {means}" + (f"; flips: {'; '.join(flips)}" if flips else "; no flip"))
out.append("\n(CG: this table lists every sign change of the means; the strict Q2 criterion")
out.append("requires the CI of the negative side to exclude zero at both endpoints. The")
out.append("summary below marks the pairs where at least one endpoint's CI excludes zero.)")
text = "\n".join(out) + "\n"
(root / "answers_q2_sign_table.md").write_text(text)
print(text)
