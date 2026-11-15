"""SW2 CPU tests: the four-arm SOFT decomposition at any strength / budget.

Design note: docs/notes/sw2_budget_sweep_design.md. The V, M, U, R soft arms of
T3b used to exist only as literals at strength 30, budget 0.5, re-declared inline
by every runner. They now resolve programmatically for any strength and budget
through ``soft_decomposition_conditions``. Hard constraint: every historical T3b
name resolves to EXACTLY the DiagnosticCondition it had.
"""

from __future__ import annotations

import pytest

from experiments.bert_slowheat_diagnostic import (
    DEFAULT_SOFT_BUDGET,
    DEFAULT_SOFT_STRENGTH,
    SOFT_DECOMPOSITION_KINDS,
    SOFT_DECOMPOSITION_METHOD,
    SOFT_MASK_MODES,
    DiagnosticCondition,
    parse_soft_arm_name,
    soft_arm_name,
    soft_decomposition_conditions,
)
from experiments.split_clinc150 import SUPPORTED_METHODS, SplitCLINC150Config

# Literal snapshot of the T3b arm matrix on main (before SW2): the exact
# DiagnosticCondition tuple built inline by scripts/run_t3b_bert_random_soft.py.
T3B_SNAPSHOT = (
    DiagnosticCondition("vanilla", "vanilla", 3.0, "soft"),
    DiagnosticCondition(
        "slowheat_magnitude_soft_b30",
        "slowheat_ffn_attention",
        30.0,
        "soft",
        importance_criterion="magnitude",
    ),
    DiagnosticCondition(
        "slowheat_uniform_soft_b30",
        "slowheat_ffn_attention",
        30.0,
        "uniform_soft",
        importance_criterion="magnitude",
    ),
    DiagnosticCondition(
        "slowheat_random_soft_b30",
        "slowheat_ffn_attention",
        30.0,
        "random_soft",
        importance_criterion="magnitude",
    ),
)
assert len(T3B_SNAPSHOT) == 4  # V + M, U, R


def test_default_cell_reproduces_the_t3b_literal_snapshot():
    assert soft_decomposition_conditions() == T3B_SNAPSHOT
    assert (
        soft_decomposition_conditions(strength=DEFAULT_SOFT_STRENGTH, budget=DEFAULT_SOFT_BUDGET)
        == T3B_SNAPSHOT
    )


def test_default_cell_reconstructs_the_historical_names():
    names = [condition.name for condition in soft_decomposition_conditions(strength=30.0, budget=0.5)]
    assert names == [
        "vanilla",
        "slowheat_magnitude_soft_b30",
        "slowheat_uniform_soft_b30",
        "slowheat_random_soft_b30",
    ]


GRID = [
    (strength, budget)
    for strength in (3.0, 30.0)
    for budget in (0.25, 0.5, 0.75)
]


@pytest.mark.parametrize("strength,budget", GRID)
def test_every_cell_resolves_to_the_four_declared_arms(strength, budget):
    conditions = soft_decomposition_conditions(strength=strength, budget=budget)
    assert conditions[0].name == "vanilla"

    for kind, condition in zip(SOFT_DECOMPOSITION_KINDS, conditions[1:]):
        assert condition.method == SOFT_DECOMPOSITION_METHOD
        assert condition.method in SUPPORTED_METHODS
        assert condition.slow_strength == pytest.approx(strength)
        assert condition.mask_mode == SOFT_MASK_MODES[kind]
        assert condition.importance_criterion == "magnitude"
        assert parse_soft_arm_name(condition.name) == (kind, strength, budget)

    modes = {condition.mask_mode for condition in conditions[1:]}
    assert modes == {"soft", "uniform_soft", "random_soft"}
    for mode in modes:
        SplitCLINC150Config(plasticity_mask_mode=mode).validate()


def test_generalized_names_carry_both_knobs_and_stay_disjoint_from_the_default():
    default = {
        c.name for c in soft_decomposition_conditions(strength=30.0, budget=0.5)
    }
    for strength, budget in [(3.0, 0.5), (30.0, 0.25), (30.0, 0.75), (3.0, 0.25)]:
        names = {c.name for c in soft_decomposition_conditions(strength=strength, budget=budget)}
        assert names.isdisjoint(default - {"vanilla"})
        for name in names - {"vanilla"}:
            assert name.endswith(f"_budget_{budget:g}")


def test_soft_arm_name_round_trips_and_rejects_unknown_kind():
    assert soft_arm_name("random", 3.0, 0.75) == "slowheat_random_soft_b3_budget_0.75"
    assert parse_soft_arm_name("slowheat_random_soft_b3_budget_0.75") == ("random", 3.0, 0.75)
    # A bare name is the T3b default budget.
    assert parse_soft_arm_name("slowheat_uniform_soft_b30") == ("uniform", 30.0, 0.5)
    with pytest.raises(ValueError):
        soft_arm_name("bogus", 3.0, 0.5)


@pytest.mark.parametrize(
    "bad",
    [
        "slowheat_soft_b30",
        "slowheat_magnitude_soft",
        "slowheat_magnitude_hard_b30_budget_0.5",
        "slowheat_magnitude_soft_b30_budget",
        "uniform_replay_hidden_beta_30_budget_0.5",
        "vanilla",
        "",
    ],
)
def test_malformed_names_do_not_parse(bad):
    assert parse_soft_arm_name(bad) is None
