#!/usr/bin/env python3
"""Budget-sweep figure of the ICML appendix (exploratory MLP budget x strength sweep).

Reads the sweep results through the sweep's own analysis module (analyze(), the same
statistics as its analysis.txt) and re-draws the figure with plain-word titles: no run
IDs or code names reach the PDF.

Output: article/icml/latex/figures/budget_sweep.pdf
Usage (repo root):  python scripts/build_icml_sweep_figure.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SWEEP = Path("/mnt/B-SSD/fachel/dh-sweep-mlp")
OUT = Path("article/icml/latex/figures/budget_sweep.pdf")
PLAIN = {"replay": "replay", "derpp": "DER++", "replay_calibrated": "calibrated replay", "er_ace": "ER-ACE"}
TERMS = {"U-B": ("U $-$ B", "tab:blue"), "R-U": ("R $-$ U", "tab:orange"), "M-R": ("M $-$ R", "tab:green"),
         "M-B": ("M $-$ B", "tab:gray")}


def plain_title(label: str) -> str:
    if label.startswith("MLP-S "):
        return "MLP-S, " + PLAIN.get(label[6:], label[6:].replace("_", " "))
    if label == "MLP-P hard":
        return "MLP-P, hard mask"
    return label.replace("_", " ")


def main() -> int:
    spec = importlib.util.spec_from_file_location("analyze_sw1", SWEEP / "scripts/analyze_sw1.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(SWEEP / "scripts"))
    spec.loader.exec_module(mod)
    table = mod.analyze(SWEEP / "results/sw1_budget_sweep")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fams = mod.families()
    fig, axes = plt.subplots(1, len(fams), figsize=(4.2 * len(fams), 3.6), sharey=False)
    for ax, (label, _setting, _base, cells) in zip(axes, fams):
        betas = sorted({b for b, _, _ in cells}, key=lambda x: (x == "-", x))
        for beta in betas:
            style = {"30": "-", "-": "-", "3": "--"}[beta]
            for name, (lab, color) in TERMS.items():
                pts = [(float(p), table[(label, beta, p)]["terms"][name]) for p in mod.BUDGETS
                       if (label, beta, p) in table]
                if not pts:
                    continue
                x = [a for a, _ in pts]
                y = [100 * t[0] for _, t in pts]
                lo = [100 * (t[0] - t[1]) for _, t in pts]
                hi = [100 * (t[2] - t[0]) for _, t in pts]
                ax.errorbar(x, y, yerr=[lo, hi], color=color, linestyle=style, marker="o", markersize=3, capsize=2,
                            linewidth=1.2, label=lab if beta in ("30", "-") else None)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_title(plain_title(label), fontsize=10)
        ax.set_xlabel("protection budget")
        ax.set_xticks([float(p) for p in mod.BUDGETS])
    axes[0].set_ylabel("FAA difference (pp)")
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [Line2D([], [], color="black", linestyle="-"), Line2D([], [], color="black", linestyle="--")]
    labels += ["strength 30 (hard mask: no strength)", "strength 3"]
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.suptitle("Four-arm decomposition against the protection budget (exploratory), 95% t intervals", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print("wrote", OUT, "cells", len(table))
    return 0


if __name__ == "__main__":
    sys.exit(main())
