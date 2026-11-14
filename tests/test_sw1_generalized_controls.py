"""SW1 CPU tests: the four-arm MLP decomposition at any beta / budget.

Design note: docs/notes/sw1_budget_sweep_design.md. The uniform (U) and
random_fixed (R) control arms, and the SlowHeat (M) arms on DER++ / ER-ACE /
calibrated replay, used to exist only as explicit registry entries at beta 30,
budget 0.25. They now resolve programmatically for any beta and budget. Hard
constraint: every existing T3c arm name resolves to EXACTLY the MethodSpec it had.
"""
from dataclasses import replace

import pytest
import torch

from experiments.hard_vs_soft import suite_config
from experiments.method_specs import MethodSpec
from experiments.split_mnist import (
    HARD_MASK_METHODS,
    RANDOM_FIXED_METHODS,
    UNIFORM_PLASTICITY_METHODS,
    SplitMNISTConfig,
    _build_optimizer,
    _decomposition_match,
    _decomposition_spec,
    _is_random_fixed_control,
    _is_uniform_control,
    _method_spec,
    build_paired_models,
    run_split_mnist,
    surface_plasticity,
)
from tests.test_split_mnist import _tiny_tasks

# Literal snapshot of the MethodSpec of every T3c arm on main 650ee58 (before SW1).
_HIDDEN = dict(slowheat=True, replay=True, strength=30.0, budget=0.25, protect_output=False)
T3C_SNAPSHOT = {
    "replay": MethodSpec(replay=True),
    "derpp": MethodSpec(replay=True, derpp=True),
    "replay_calibrated": MethodSpec(replay=True, calibrated=True),
    "er_ace": MethodSpec(replay=True, er_ace=True),
    **{
        f"{family}_replay_hidden_beta_30_budget_0.25": MethodSpec(**_HIDDEN)
        for family in ("slowheat", "uniform", "random_fixed")
    },
    **{
        f"{family}_derpp_hidden_beta_30_budget_0.25": MethodSpec(**_HIDDEN, derpp=True)
        for family in ("slowheat", "uniform", "random_fixed")
    },
    **{
        f"{family}_replay_hidden_beta_30_budget_0.25_calibrated": MethodSpec(
            **_HIDDEN, calibrated=True
        )
        for family in ("slowheat", "uniform", "random_fixed")
    },
    **{
        f"{family}_er_ace_hidden_beta_30_budget_0.25": MethodSpec(**_HIDDEN, er_ace=True)
        for family in ("slowheat", "uniform", "random_fixed")
    },
    "vanilla": MethodSpec(),
    "hard_freeze": MethodSpec(slowheat=True),
    "uniform_hard_freeze": MethodSpec(slowheat=True),
    "random_fixed_hard_freeze": MethodSpec(slowheat=True),
}
assert len(T3C_SNAPSHOT) == 20  # 16 split arms + 4 permuted arms


@pytest.mark.parametrize("name", sorted(T3C_SNAPSHOT))
def test_every_t3c_arm_resolves_to_the_same_spec(name):
    assert _method_spec(name) == T3C_SNAPSHOT[name]


@pytest.mark.parametrize("name", sorted(T3C_SNAPSHOT))
def test_every_t3c_arm_keeps_its_control_family_and_hardness(name):
    assert _is_uniform_control(name) == (name in UNIFORM_PLASTICITY_METHODS)
    assert _is_random_fixed_control(name) == (name in RANDOM_FIXED_METHODS)
    assert (name in HARD_MASK_METHODS) == name.endswith("hard_freeze")


@pytest.mark.parametrize(
    "name", [n for n in sorted(T3C_SNAPSHOT) if "_hidden_beta_" in n]
)
def test_programmatic_path_agrees_with_explicit_registry(name):
    match = _decomposition_match(name)
    assert match is not None
    assert _decomposition_spec(match) == T3C_SNAPSHOT[name]


GRID = [(beta, budget) for beta in ("3", "30") for budget in ("0.1", "0.25", "0.5", "0.75")]
TAILS = {
    "replay": lambda b, p: f"replay_hidden_beta_{b}_budget_{p}",
    "derpp": lambda b, p: f"derpp_hidden_beta_{b}_budget_{p}",
    "replay_calibrated": lambda b, p: f"replay_hidden_beta_{b}_budget_{p}_calibrated",
    "er_ace": lambda b, p: f"er_ace_hidden_beta_{b}_budget_{p}",
}


@pytest.mark.parametrize("beta,budget", GRID)
@pytest.mark.parametrize("base", sorted(TAILS))
def test_generalized_arms_mirror_their_slowheat_arm(base, beta, budget):
    tail = TAILS[base](beta, budget)
    m, u, r = (_method_spec(f"{f}_{tail}") for f in ("slowheat", "uniform", "random_fixed"))
    assert m is not None and m == u == r
    assert m.slowheat and m.replay and not m.protect_output
    assert m.strength == float(beta) and m.budget == float(budget)
    assert m.derpp == (base == "derpp") and m.er_ace == (base == "er_ace")
    assert m.calibrated == (base == "replay_calibrated")
    assert _is_uniform_control(f"uniform_{tail}") and not _is_random_fixed_control(f"uniform_{tail}")
    assert _is_random_fixed_control(f"random_fixed_{tail}") and not _is_uniform_control(f"random_fixed_{tail}")
    assert not _is_uniform_control(f"slowheat_{tail}") and not _is_random_fixed_control(f"slowheat_{tail}")
    for name in (f"slowheat_{tail}", f"uniform_{tail}", f"random_fixed_{tail}"):
        assert name not in HARD_MASK_METHODS


@pytest.mark.parametrize("bad", [
    "uniform_derpp_hidden_beta_3_budget_0.1_calibrated",
    "random_fixed_er_ace_hidden_beta_3_budget_0.5_calibrated",
    "uniform_replay_beta_3_budget_0.1",
    "uniform_replay_hidden_beta_3",
    "uniform_lpr_hidden_beta_3_budget_0.1",
])
def test_malformed_names_do_not_resolve(bad):
    assert _method_spec(bad) is None
    with pytest.raises(ValueError):
        SplitMNISTConfig(methods=(bad,)).validate()


def test_full_sweep_cell_validates():
    arms = tuple(
        a for base, tail in TAILS.items() for a in
        (base, *(f"{f}_{tail('3', '0.75')}" for f in ("slowheat", "uniform", "random_fixed")))
    )
    SplitMNISTConfig(methods=arms).validate()


def _cfg(*methods, budget=0.25):
    return SplitMNISTConfig(
        hidden_dims=(32, 16), train_per_class=20, validation_per_class=5,
        test_per_class=5, slow_strength=30.0, plasticity_budget=budget,
        methods=("vanilla", *methods), device="cpu",
    )


def _heat_up(model, seed=0):
    g = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(3):
        model(torch.randn(16, 784, generator=g)).pow(2).mean().backward()
        model.zero_grad(set_to_none=True)
    model.consolidate(strategy="max")


@pytest.mark.parametrize("family", ["slowheat", "uniform", "random_fixed"])
def test_budget_from_name_sets_protected_count(family):
    budgets = ("0.1", "0.5", "0.75")
    names = [f"{family}_derpp_hidden_beta_3_budget_{p}" for p in budgets]
    models = build_paired_models(_cfg(*names))
    counts = []
    for name, budget in zip(names, budgets):
        _heat_up(models[name], seed=3)  # byte-identical init, same inputs
        per_layer = []
        for layer in models[name].get_slow_layers():
            n = layer.slow_heat.numel()
            protected = int((layer.slow_heat > 0).sum())
            assert layer.plasticity_budget == pytest.approx(float(budget))
            assert 0 < protected <= int((1.0 - float(budget)) * n + 1e-9)
            per_layer.append(protected)
        counts.append(per_layer)
    for layer in range(len(counts[0])):
        assert counts[0][layer] > counts[1][layer] > counts[2][layer]


def test_generalized_uniform_arm_gets_uniform_level_and_r_does_not():
    u = "uniform_er_ace_hidden_beta_3_budget_0.5"
    r = "random_fixed_er_ace_hidden_beta_3_budget_0.5"
    cfg = _cfg(u, r)
    models = build_paired_models(cfg)
    assert getattr(_build_optimizer(u, models[u], cfg), "uniform_plasticity", None) is not None
    assert getattr(_build_optimizer(r, models[r], cfg), "uniform_plasticity", None) is None


def test_generalized_random_fixed_arm_is_reassigned_and_e_is_logged():
    tail = "replay_hidden_beta_3_budget_0.5"
    m, u, r = (f"{f}_{tail}" for f in ("slowheat", "uniform", "random_fixed"))
    config = _cfg(m, u, r)
    results = run_split_mnist(config, _tiny_tasks(config))
    assert len(results[r]["random_fixed_history"]) == len(results[r]["capacity_history"]) >= 2
    assert results[m]["random_fixed_history"] == [] and results[u]["random_fixed_history"] == []
    for name in (m, u, r):
        history = results[name]["surface_plasticity_history"]
        assert len(history) == len(results[name]["capacity_history"])
        assert all(0.0 < e <= 1.0 for e in history)
    assert results["vanilla"]["surface_plasticity_history"] == []


def test_surface_plasticity_of_uniform_arm_equals_its_level():
    u = "uniform_replay_hidden_beta_3_budget_0.5"
    cfg = _cfg(u)
    model = build_paired_models(cfg)[u]
    _heat_up(model)
    optimizer = _build_optimizer(u, model, cfg)
    level = optimizer.uniform_plasticity.refresh()
    assert surface_plasticity(optimizer) == pytest.approx(level, abs=1e-12)
    assert level < 1.0


def test_surface_plasticity_is_read_only_and_matches_mask_mean():
    m = "slowheat_replay_hidden_beta_3_budget_0.5"
    cfg = _cfg(m)
    model = build_paired_models(cfg)[m]
    _heat_up(model)
    optimizer = _build_optimizer(m, model, cfg)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    kept, total = 0.0, 0
    for parameter, source, _ in optimizer._plasticity_masks.values():
        mask = torch.broadcast_to(source().detach().float(), parameter.shape)
        kept += float(mask.sum())
        total += parameter.numel()
    assert surface_plasticity(optimizer) == pytest.approx(kept / total)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert surface_plasticity(torch.optim.AdamW(model.parameters())) is None


def test_suite_config_budget_default_is_unchanged():
    assert suite_config("permuted_mnist", "mlp", "cpu") == suite_config(
        "permuted_mnist", "mlp", "cpu", plasticity_budget=0.25
    )
    assert suite_config("permuted_mnist", "mlp", "cpu").plasticity_budget == 0.25


@pytest.mark.parametrize("budget", [0.1, 0.5, 0.75])
def test_suite_config_budget_reaches_every_hard_arm(budget):
    base = suite_config("permuted_mnist", "mlp", "cpu", plasticity_budget=budget)
    assert base == replace(suite_config("permuted_mnist", "mlp", "cpu"), plasticity_budget=budget)
    arms = ("hard_freeze", "uniform_hard_freeze", "random_fixed_hard_freeze")
    cfg = replace(base, methods=("vanilla", *arms), hidden_dims=(32, 16))
    models = build_paired_models(cfg)
    for arm in arms:
        _heat_up(models[arm])
        for layer in models[arm].get_slow_layers():
            assert layer.plasticity_budget == pytest.approx(budget)
