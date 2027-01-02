#!/usr/bin/env python3
"""Build the figure of the IJCNN paper and check its numbers.

Both steps read article/icml/numbers.json, the registry shared with the ICML draft.
The check reuses scripts/check_tex_numbers.py with the extra tokens declared below.

Usage (repository root): python article/ijcnn/build_assets.py
Exit code 1 if a number in main.tex has no source.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
PAPER = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

import check_tex_numbers as checker  # noqa: E402

MLP_ROWS = [
    ("DER++", "derpp"),
    ("Calibrated replay", "replay_calibrated"),
    ("Replay", "replay"),
    ("ER-ACE", "er_ace"),
]
BERT_ROWS = ["banking", "auto", "kitchen", "small talk", "utility"]
TERMS = [
    ("plasticity", "#7f7f7f", "o"),
    ("shape", "#1f77b4", "s"),
    ("selection", "#d55e00", "D"),
]

# Tokens of main.tex that are arithmetic on registry entries or settings of a protocol.
EXTRA_TOKENS = """
60  # derived: min(v(f't3b.UV.ret.{i}') / v(f't3b.MV.ret.{i}') for i in range(5)) * 100
68  # derived: max(v(f't3b.UV.ret.{i}') / v(f't3b.MV.ret.{i}') for i in range(5)) * 100
6.04  # derived: (v('pm.abs.V.faa') - v('pm.abs.L.faa')) * 100
"""


def draw_rows(ax, rows: list[tuple[str, list[dict]]], xlabel: str) -> None:
    """Draw one marker with its interval per term and row."""
    for y, (_, entries) in enumerate(rows):
        for offset, (name, color, marker), entry in zip(
            (-0.24, 0.0, 0.24), TERMS, entries
        ):
            value = entry["value"]
            error = [[value - entry["lo"]], [entry["hi"] - value]]
            ax.errorbar(
                value,
                y + offset,
                xerr=error,
                fmt=marker,
                color=color,
                markersize=3.2,
                linewidth=1.0,
                label=name if y == 0 else None,
            )
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_yticks(range(len(rows)), [label for label, _ in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel(xlabel, labelpad=1)
    ax.grid(axis="x", linewidth=0.3, alpha=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def build_figure(registry: dict, output: Path) -> None:
    """Plot the three terms of the decomposition for Split-MNIST and BERT."""
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "pdf.fonttype": 42})
    mlp = [
        (label, [registry[f"t3c.{term}.{key}"] for term in ("UB", "RU", "MR")])
        for label, key in MLP_ROWS
    ]
    bert = [
        (
            label,
            [
                registry[f"t3b.UV.ret.{i}"],
                registry[f"t3b.RU.ret.{i}"],
                registry[f"t3b.MR.{i}"],
            ],
        )
        for i, label in enumerate(BERT_ROWS)
    ]
    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(3.45, 3.0), gridspec_kw={"height_ratios": [4, 5]}
    )
    draw_rows(top, mlp, "final accuracy (pp)")
    draw_rows(bottom, bert, "first-task retention (pp)")
    handles, labels = top.get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.92), h_pad=0.6, pad=0.2)
    figure.savefig(output, metadata={"CreationDate": None})
    plt.close(figure)


def check_numbers(registry: dict) -> int:
    """Return the number of unsourced numbers, after printing them."""
    allow = checker.load_allowlist(ROOT / checker.ALLOWLIST)
    for entry in checker.parse_allowlist(EXTRA_TOKENS):
        if not checker.derived_ok(entry, registry):
            raise ValueError(f"derived token does not match its formula: {entry.token}")
        allow[entry.token] = entry
    result = checker.check(PAPER, registry, allow)
    for hit in result.misses:
        print(f"{hit.path.name}:{hit.line}: {hit.token} ({hit.role}) {hit.hint}")
    print(f"checked {result.checked} numbers, {len(result.misses)} without a source")
    return len(result.misses)


def main() -> int:
    registry = json.loads((ROOT / checker.NUMBERS).read_text(encoding="utf-8"))
    build_figure(registry, PAPER / "figures" / "decomposition.pdf")
    return 1 if check_numbers(registry) else 0


if __name__ == "__main__":
    sys.exit(main())
