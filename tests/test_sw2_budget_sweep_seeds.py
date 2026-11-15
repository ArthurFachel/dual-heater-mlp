"""Seed band and design guards for the SW2 budget x strength sweep.

docs/notes/sw2_budget_sweep_design.md. A seed reused from a band already spent
couples the new pass to the particular noise of a published run, and a cell that
silently drifts would make the sweep incomparable with the T3b anchor it re-runs.
When this goes red, the fix is never to update the expected value: the design is
frozen and the code is what moved.
"""

from __future__ import annotations

from pathlib import Path

from experiments.sw2_budget_sweep import (
    SW2_ANCHOR_BUDGET,
    SW2_ANCHOR_STRENGTH,
    SW2_BUDGETS,
    SW2_PAIRS,
    SW2_ROOTS,
    SW2_SEEDS,
    SW2_STRENGTHS,
    anchor_cell,
    cells,
)


def test_seed_band_has_ten_distinct_seeds():
    assert len(SW2_SEEDS) == 10
    assert len(set(SW2_SEEDS)) == 10


def test_seed_band_matches_the_frozen_values():
    assert SW2_SEEDS == tuple(36_000_017 + 6_101 * k for k in range(10))


def test_seed_band_is_disjoint_from_every_importable_band():
    from experiments.bert_slowheat_diagnostic import (
        IMPORTANCE_CRITERION_ABLATION_SEEDS,
        LONG_SEQUENCE_CRITERION_SEEDS,
    )
    from experiments.confirmatory_split_mnist import (
        CONFIRMATORY_SEEDS,
        DERPP_CONFIRMATORY_SEEDS,
        LAMBDA_SWEEP_SEEDS,
        PENALTY_PASS2_SEEDS,
        PENALTY_REEVALUATION_SEEDS,
        SGD_PLASTICITY_SEEDS,
    )
    from experiments.qwen_lora_slowheat import (
        EXACT_DECOMPOSITION_SEEDS,
        PLASTICITY_MATCHED_SEEDS,
    )
    from experiments.replay_selection_sweep import (
        REPLAY_SELECTOR_CONFIRMATORY_SEEDS,
    )

    seeds = set(SW2_SEEDS)
    for name, other in (
        ("confirmatory split-mnist", CONFIRMATORY_SEEDS),
        ("derpp", DERPP_CONFIRMATORY_SEEDS),
        ("penalty reevaluation", PENALTY_REEVALUATION_SEEDS),
        ("sgd plasticity", SGD_PLASTICITY_SEEDS),
        ("lambda sweep", LAMBDA_SWEEP_SEEDS),
        ("penalty pass 2", PENALTY_PASS2_SEEDS),
        ("replay selector", REPLAY_SELECTOR_CONFIRMATORY_SEEDS),
        ("exact decomposition", EXACT_DECOMPOSITION_SEEDS),
        ("plasticity matched", PLASTICITY_MATCHED_SEEDS),
        ("importance-criterion ablation", IMPORTANCE_CRITERION_ABLATION_SEEDS),
        ("long-sequence criterion", LONG_SEQUENCE_CRITERION_SEEDS),
    ):
        overlap = seeds & set(other)
        assert not overlap, f"reusa seeds de {name}: {sorted(overlap)}"


def test_seed_band_is_disjoint_from_the_unimported_sweep_bands():
    """Bands that live in sibling worktrees, pinned from their runners."""

    spent = set(21_000_037 + 8_111 * k for k in range(20))  # T3b (BERT soft)
    spent |= set(33_000_013 + 6_301 * k for k in range(10))  # SW1 split (MLP)
    spent |= set(33_500_017 + 6_311 * k for k in range(10))  # SW1 permuted (MLP)
    spent |= set(31_000_007 + 6_007 * k for k in range(10))  # F19 UPGD
    overlap = set(SW2_SEEDS) & spent
    assert not overlap, f"reusa seeds de bandas em worktrees irmãos: {sorted(overlap)}"


def test_grid_matches_the_frozen_design():
    assert SW2_PAIRS == (("banking", "credit_cards"), ("utility", "work"))
    assert SW2_BUDGETS == (0.25, 0.5, 0.75)
    assert SW2_STRENGTHS == (3.0, 30.0)
    assert (SW2_ANCHOR_BUDGET, SW2_ANCHOR_STRENGTH) == (0.5, 30.0)
    assert SW2_ROOTS == "results/sw2_budget_sweep"


def test_the_grid_covers_every_cell_once():
    every = cells()
    assert len(every) == 2 * 3 * 2 == 12
    assert len({cell.directory() for cell in every}) == 12
    assert anchor_cell() in every


def test_the_anchor_cell_is_exactly_the_t3b_cell():
    anchor = anchor_cell()
    assert (anchor.first, anchor.second) == ("banking", "credit_cards")
    assert anchor.budget == 0.5
    assert anchor.strength == 30.0
    assert anchor.directory() == (
        Path("results/sw2_budget_sweep") / "banking__credit_cards" / "budget_0.5" / "strength_30"
    )
