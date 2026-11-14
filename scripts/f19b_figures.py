#!/usr/bin/env python3
"""F19b figure (novoenv python: matplotlib). Numbers come only from result files.

Left: UPGD factor histogram at the F19 config (Part 1, arm M, accumulated over every step,
summed over the 3 seeds), one line per stage, log y.
Right: Stage A dispersion (M's pooled factor std) vs (lr, beta) per host and scaling, at
sigma = 1e-3, wd = 0 (F19's slice), seed 31000007.
  python scripts/f19b_figures.py  -> docs/notes/figures/f19b_dispersion.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT / "results" / "f19b_part1_repro"
A = ROOT / "results" / "f19b_sweep" / "stageA_table.json"
OUTP = ROOT / "docs" / "notes" / "figures" / "f19b_dispersion.png"
HOSTS = ("split_replay", "split_noreplay", "permuted_noreplay")
LRS = (0.003, 0.01, 0.03, 0.1, 0.3)
BETAS = (0.0, 0.9, 0.99, 0.999, 0.9999)

fig = plt.figure(figsize=(17, 7.5))
gs = fig.add_gridspec(2, 4, width_ratios=[1.4, 1, 1, 1])
ax = fig.add_subplot(gs[:, 0])
hist = None
for seed in (23000011, 23008512, 23017013):
    r = json.loads((P1 / f"seed_{seed}" / "results.json").read_text())
    h = np.array([s["dispersion"]["accumulated"]["hist_counts"] for s in r["replay_upgd"]["upgd_history"]],
                 dtype=float)
    hist = h if hist is None else hist + h
centers = (np.arange(20) + 0.5) / 20
for s in range(hist.shape[0]):
    ax.semilogy(centers, hist[s] / hist[s].sum(), marker="o", ms=3, label=f"stage {s}")
ax.set_xlabel("UPGD factor 1 - sigmoid(u_hat / max_raw_u)  (20 bins on [0,1])")
ax.set_ylabel("fraction of (weight, step) pairs")
ax.set_title("F19 config (lr .03, sigma 1e-3, beta .999, global)\narm M, 3 F19 seeds, every step")
ax.legend(fontsize=8)
ax.set_ylim(1e-9, 1.5)

rows = json.loads(A.read_text())
vmax = max(r["acc_std"] for r in rows)
for j, host in enumerate(HOSTS):
    for i, sc in enumerate(("global", "local")):
        axh = fig.add_subplot(gs[i, j + 1])
        M = np.full((len(BETAS), len(LRS)), np.nan)
        for r in rows:
            if r["host"] == host and r["scaling"] == sc and r["sigma"] == 1e-3 and r["wd"] == 0.0:
                M[BETAS.index(r["beta"]), LRS.index(r["lr"])] = r["acc_std"]
        im = axh.imshow(M, origin="lower", cmap="viridis", vmin=0, vmax=vmax, aspect="auto")
        for (bi, li), v in np.ndenumerate(M):
            if not np.isnan(v):
                axh.text(li, bi, f"{v:.3f}", ha="center", va="center", fontsize=7,
                         color="white" if v < vmax / 2 else "black")
        axh.set_xticks(range(len(LRS)), [f"{x:g}" for x in LRS], fontsize=8)
        axh.set_yticks(range(len(BETAS)), [f"{x:g}" for x in BETAS], fontsize=8)
        axh.set_title(f"{host}, {sc}", fontsize=9)
        if i == 1:
            axh.set_xlabel("lr")
        if j == 0:
            axh.set_ylabel("beta_utility")
fig.colorbar(im, ax=fig.axes[1:], shrink=0.8, label="M factor std (pooled over all steps), sigma 1e-3, wd 0")
fig.suptitle("F19b (exploratory): UPGD factor dispersion", fontsize=12)
OUTP.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTP, dpi=110, bbox_inches="tight")
print("wrote", OUTP)
