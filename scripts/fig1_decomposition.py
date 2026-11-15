#!/usr/bin/env python3
"""Figure 1: plasticity / shape / selection per setting, from article/icml/numbers.json only.

Only rows whose three terms come from the same seeds. Positive = better for the first arm.
Selection is drawn first from 0 so green bars share a baseline.
Hatched = not the confirmatory primary (S/c/E); solid = C. Black diamond = sum of the three
terms (= M - V on shared seeds; derived). Generative LoRA AP and LM losses are converted
(x100 to pp; nats negated so that lower loss = positive). Run from the dh-paper root:
  /home/fachel/novoenv/bin/python scripts/fig1_decomposition.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = json.loads(Path("article/icml/numbers.json").read_text())
PAIRS = ["banking", "auto", "kitchen", "small talk", "utility"]

# (label, [(term, key, scale)]) ; scale converts the registry value to the plotted unit
PP_ROWS = [(f"MLP-S + {name}", [("plasticity", f"t3c.UB.{b}", 1), ("shape", f"t3c.RU.{b}", 1),
                               ("selection", f"t3c.MR.{b}", 1)])
           for name, b in [("DER++", "derpp"), ("replay cal.", "replay_calibrated"),
                           ("replay", "replay"), ("ER-ACE", "er_ace")]]
PP_ROWS.append(("MLP-P, hard", [("plasticity", "t3c.UB.mlpp", 1), ("shape", "t3c.RU.mlpp", 1),
                                ("selection", "t3c.MR.mlpp", 1)]))
PP_ROWS += [(f"BERT-soft, {p}", [("plasticity", f"t3b.UV.ret.{i}", 1), ("shape", f"t3b.RU.ret.{i}", 1),
                                 ("selection", f"t3b.MR.{i}", 1)]) for i, p in enumerate(PAIRS)]
PP_ROWS.append(("Qwen-FFN, hard", [("plasticity", "f18.UV.ret", 1), ("shape", "f18.RU.ret", 1),
                                  ("selection", "f18.MR.ret", 1)]))
PP_ROWS.append(("Qwen-LoRA-Gen", [("plasticity", "3b.UV.exact", 100), ("shape", "3c.S1", 100),
                                  ("selection", "3c.MR", 100)]))
LM_ROWS = [("LM-410M, soft", [("plasticity", "t3a.UV", -1), ("shape", "t3a.RU", -1),
                              ("selection", "t3a.MR", -1)])]
COL = {"plasticity": "#9e9e9e", "shape": "#4c72b0", "selection": "#2ca02c"}


def draw(ax, rows, xlabel):
    for y, (label, terms) in enumerate(rows):
        pos = neg = total = 0.0
        # selection first, so every green bar starts at 0 and the rows compare directly
        for term, key, scale in sorted(terms, key=lambda t: ["selection", "shape", "plasticity"].index(t[0])):
            entry = N[key]
            v = entry["value"] * scale
            start = pos if v >= 0 else neg
            ax.barh(y, v, left=start, height=0.7, color=COL[term], edgecolor="white", linewidth=0.4,
                    hatch=None if entry["tag"] == "C" else "////", label=term if y == 0 else None)
            if v >= 0:
                pos += v
            else:
                neg += v
            total += v
        ax.plot(total, y, marker="D", color="black", markersize=2.5, linestyle="none")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=6)
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_xlabel(xlabel, fontsize=6)
    ax.tick_params(axis="x", labelsize=6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main():
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.35, 3.6), gridspec_kw={"height_ratios": [len(PP_ROWS), 1.6]})
    draw(a, PP_ROWS, "gain over vanilla (pp)")
    draw(b, LM_ROWS, "forgetting avoided (nats, MiniPile)")
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, fontsize=5.5, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.6, 1.0))
    fig.tight_layout(h_pad=0.6, rect=(0, 0, 1, 0.96))
    out = Path("article/icml/latex/figures")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig1.pdf")
    fig.savefig(out / "fig1_preview.png", dpi=200)
    print(f"fig1.pdf written ({len(PP_ROWS) + len(LM_ROWS)} rows)")


if __name__ == "__main__":
    main()
