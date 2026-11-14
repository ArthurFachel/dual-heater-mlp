"""SW1 runner wiring tests (no training): grid, arm names, configs, anchor identity."""
from dataclasses import replace

import pytest

from experiments.split_mnist import SplitMNISTConfig, _method_spec
from scripts import run_sw1_budget_sweep as sw1
from scripts import run_t3c_random_mlp as t3c


def test_grid_size_and_order():
    jobs = sw1.planned_jobs()
    assert len(jobs) == len(set(jobs)) == 10 * (1 + 8) + 10 * (1 + 4)
    cells = sw1.ordered_cells()
    assert cells[:2] == [("split", "base"), ("permuted", "base")]
    # stopping rule: budget 0.1 cells last, beta 3 right before them
    tail = [c for _, c in cells[-3:]]
    assert tail == ["beta30_p0.1", "p0.1", "beta3_p0.1"]
    assert all(c.startswith("beta3_") for s, c in cells[-6:-3])


def test_seed_bands_are_new_and_disjoint_from_t3c():
    assert sw1.SPLIT_SEEDS == [33000013 + 6301 * k for k in range(10)]
    assert sw1.PERMUTED_SEEDS == [33500017 + 6311 * k for k in range(10)]
    assert not set(sw1.SPLIT_SEEDS) & set(t3c.SPLIT_SEEDS)
    assert not set(sw1.PERMUTED_SEEDS) & set(t3c.PERMUTED_SEEDS)
    assert set(sw1.ANCHOR_SPLIT_SEEDS) <= set(t3c.SPLIT_SEEDS)
    assert set(sw1.ANCHOR_PERMUTED_SEEDS) <= set(t3c.PERMUTED_SEEDS)


def test_anchor_cell_plus_base_is_exactly_the_t3c_arm_set():
    split = set(sw1.cell_arms("split", "base")) | set(sw1.cell_arms("split", "beta30_p0.25"))
    assert split == set(t3c.SPLIT_ARMS)
    perm = set(sw1.cell_arms("permuted", "base")) | set(sw1.cell_arms("permuted", "p0.25"))
    assert perm == set(t3c.PERMUTED_ARMS)


@pytest.mark.parametrize("setting,cell", sw1.ordered_cells())
def test_every_cell_validates_and_budget_matches(setting, cell):
    config, refs, _ = sw1.build_config(setting, cell)
    config.validate()
    budget = sw1.cell_budget(setting, cell)
    for arm in config.methods:
        spec = _method_spec(arm)
        if budget is None or spec is None or not spec.slowheat:
            continue
        effective = config.plasticity_budget if spec.budget is None else spec.budget
        assert effective == budget
    if setting == "split" and cell != "base":
        beta = float(cell.removeprefix("beta").split("_p")[0])
        assert all(_method_spec(a).strength == beta for a in config.methods)
        assert len(config.methods) == 12


def test_configs_match_t3c_except_methods_and_budget():
    from experiments.confirmatory_split_mnist import FROZEN_CONFIG
    from experiments.hard_vs_soft import suite_config

    config, _, _ = sw1.build_config("split", "beta3_p0.75")
    assert replace(config, methods=FROZEN_CONFIG.methods) == replace(FROZEN_CONFIG, device="cpu")
    t3c_perm = replace(suite_config("permuted_mnist", "mlp", "cpu"), methods=t3c.PERMUTED_ARMS)
    anchor, _, _ = sw1.build_config("permuted", "p0.25")
    assert replace(anchor, methods=t3c.PERMUTED_ARMS) == t3c_perm
    other, _, _ = sw1.build_config("permuted", "p0.5")
    assert replace(other, methods=t3c.PERMUTED_ARMS) == replace(t3c_perm, plasticity_budget=0.5)
    base, _, _ = sw1.build_config("permuted", "base")
    assert base.plasticity_budget == 0.25 and base.methods == ("vanilla",)


def test_results_path_layout(tmp_path):
    path = sw1.results_path(tmp_path, "split", "beta3_p0.1", 33000013)
    assert path == tmp_path / "split" / "beta3_p0.1" / "run_33000013" / "seed_33000013" / "results.json"


def test_arm_names_roles():
    names = sw1.arm_names("replay_calibrated", "3", "0.5")
    assert names == {
        "B": "replay_calibrated",
        "M": "slowheat_replay_hidden_beta_3_budget_0.5_calibrated",
        "U": "uniform_replay_hidden_beta_3_budget_0.5_calibrated",
        "R": "random_fixed_replay_hidden_beta_3_budget_0.5_calibrated",
    }
    SplitMNISTConfig(methods=tuple(names.values())).validate()
