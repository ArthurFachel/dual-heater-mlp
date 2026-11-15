"""Constants for the SW2 budget x strength sweep of the BERT-soft decomposition.

Design note: docs/notes/sw2_budget_sweep_design.md. Exploratory: every cell is
reported, nothing is promoted. The seed band is new and pinned in
tests/test_sw2_budget_sweep_seeds.py, which also proves it is disjoint from every
other band in the project.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SW2_ROOTS = "results/sw2_budget_sweep"

#: New band, verified disjoint from every other band in the project. k = 0..9.
SW2_SEED_BASE = 36_000_017
SW2_SEED_STRIDE = 6_101
SW2_SEED_COUNT = 10
SW2_SEEDS = tuple(SW2_SEED_BASE + SW2_SEED_STRIDE * k for k in range(SW2_SEED_COUNT))

SW2_PAIRS = (("banking", "credit_cards"), ("utility", "work"))
SW2_BUDGETS = (0.25, 0.5, 0.75)
SW2_STRENGTHS = (3.0, 30.0)
#: T3b's cell, re-run as the anchor of the sweep.
SW2_ANCHOR_BUDGET = 0.5
SW2_ANCHOR_STRENGTH = 30.0


@dataclass(frozen=True)
class Cell:
    first: str
    second: str
    budget: float
    strength: float

    @property
    def pair(self) -> str:
        return f"{self.first}__{self.second}"

    @property
    def label(self) -> str:
        return f"{self.pair} budget {self.budget:g} strength {self.strength:g}"

    def directory(self, root: str | Path = SW2_ROOTS) -> Path:
        return (
            Path(root)
            / self.pair
            / f"budget_{self.budget:g}"
            / f"strength_{self.strength:g}"
        )


def cells() -> tuple[Cell, ...]:
    return tuple(
        Cell(first, second, budget, strength)
        for (first, second) in SW2_PAIRS
        for budget in SW2_BUDGETS
        for strength in SW2_STRENGTHS
    )


def anchor_cell() -> Cell:
    return Cell(*SW2_PAIRS[0], SW2_ANCHOR_BUDGET, SW2_ANCHOR_STRENGTH)


def seed_directory(cell: Cell, seed: int, root: str | Path = SW2_ROOTS) -> Path:
    return cell.directory(root) / f"seed_{seed}"
