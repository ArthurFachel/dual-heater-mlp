"""F19 CPU smoke test: the four UPGD arms run through the real Split-MNIST pipeline.

V factor 1, U the configured constant, M and R UPGD's utility factor (R permuted per
parameter by a permutation fixed for the whole run). The permutation keeps the
multiset of each step's factor, but R's factors come from R's own trajectory, so the
run means of M and R are close, not identical (checked loosely here; the frozen
protocol reports |E_M - E_R| per seed).
"""
import pytest
import torch

from experiments.split_mnist import (
    RANDOM_FIXED_METHODS,
    UNIFORM_PLASTICITY_METHODS,
    UPGD_METHODS,
    SplitMNISTConfig,
    _METHOD_SPECS,
    _build_optimizer,
    build_paired_models,
    config_payload,
    run_split_mnist,
)
from dual_heater.upgd import UPGD
from tests.test_split_mnist import _tiny_tasks

ARMS = ("replay_upgd_vanilla", "replay_upgd", "replay_upgd_uniform", "replay_upgd_random_fixed")
MODES = ("vanilla", "utility", "uniform", "random_fixed")


def _config(**kw):
    return SplitMNISTConfig(
        hidden_dims=(32, 16), train_per_class=20, validation_per_class=5,
        test_per_class=5, methods=ARMS, device="cpu", upgd_uniform_factor=0.5, **kw,
    )


@pytest.mark.parametrize("arm,mode", list(zip(ARMS, MODES)))
def test_specs_are_the_replay_baseline_with_an_upgd_mode(arm, mode):
    spec = _METHOD_SPECS[arm]
    assert spec.upgd == mode
    assert spec.replay and not spec.slowheat and not spec.derpp and not spec.er_ace
    assert arm in UPGD_METHODS
    assert arm not in RANDOM_FIXED_METHODS and arm not in UNIFORM_PLASTICITY_METHODS


def test_build_optimizer_returns_upgd_with_the_config_values():
    config = _config(upgd_lr=0.03, upgd_sigma=1e-4)
    for arm, mode in zip(ARMS, MODES):
        model = build_paired_models(config)[arm]
        opt = _build_optimizer(arm, model, config)
        assert isinstance(opt, UPGD) and opt.mode == mode
        g = opt.param_groups[0]
        assert (g["lr"], g["sigma"], g["beta_utility"], g["weight_decay"]) == (0.03, 1e-4, 0.999, 0.0)
    assert not isinstance(_build_optimizer("replay", build_paired_models(_config())["replay_upgd"], _config()), UPGD)


def test_upgd_fields_only_enter_the_payload_for_upgd_runs():
    assert "upgd_lr" in config_payload(_config())
    plain = SplitMNISTConfig(methods=("replay",))
    assert not any(k.startswith("upgd_") for k in config_payload(plain))


def test_four_arms_run_and_log_the_factor():
    config = _config()
    results = run_split_mnist(config, _tiny_tasks(config))
    hist = {arm: results[arm]["upgd_history"] for arm in ARMS}
    for arm in ARMS:
        assert len(hist[arm]) == config.task_count
        assert all(h["factor_mean"] is not None for h in hist[arm])
    e = {arm: hist[arm][-1]["factor_mean"] for arm in ARMS}
    assert e["replay_upgd_vanilla"] == pytest.approx(1.0, abs=1e-12)
    assert e["replay_upgd_uniform"] == pytest.approx(0.5, abs=1e-9)
    assert 0.0 < e["replay_upgd"] < 1.0
    assert 0.0 < e["replay_upgd_random_fixed"] < 1.0
    assert abs(e["replay_upgd"] - e["replay_upgd_random_fixed"]) < 0.1
    digests = [h["perm_digest"] for h in hist["replay_upgd_random_fixed"]]
    assert digests[0] is not None and len(set(digests)) == 1
    assert all(h["perm_digest"] is None for h in hist["replay_upgd"])
    assert results["replay_upgd"].get("random_fixed_history", []) == []
    losses = {arm: results[arm]["training_losses"] for arm in ARMS}
    assert losses["replay_upgd_vanilla"] != losses["replay_upgd_uniform"]
    assert losses["replay_upgd"] != losses["replay_upgd_random_fixed"]


def test_first_step_factor_multiset_is_shared_by_m_and_r():
    config = _config()
    models = build_paired_models(config)
    m, r = models["replay_upgd"], models["replay_upgd_random_fixed"]
    r.load_state_dict(m.state_dict())
    x = torch.randn(8, 784, generator=torch.Generator().manual_seed(0))
    opts = {}
    for name, model in (("replay_upgd", m), ("replay_upgd_random_fixed", r)):
        opts[name] = _build_optimizer(name, model, config)
        model(x).pow(2).mean().backward()
        opts[name].step()
    fm = torch.cat([f.flatten() for f in opts["replay_upgd"].last_factors])
    fr = torch.cat([f.flatten() for f in opts["replay_upgd_random_fixed"].last_factors])
    assert torch.allclose(fm.sort().values, fr.sort().values)
    assert not torch.allclose(fm, fr)
