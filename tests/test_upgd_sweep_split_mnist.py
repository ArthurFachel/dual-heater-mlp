"""F19b: no-replay UPGD arms, sweep config fields and dispersion logging in the pipeline."""
from dataclasses import replace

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

PLAIN = ("upgd_vanilla", "upgd", "upgd_uniform", "upgd_random_fixed")
REPLAY = ("replay_upgd_vanilla", "replay_upgd", "replay_upgd_uniform", "replay_upgd_random_fixed")
MODES = ("vanilla", "utility", "uniform", "random_fixed")


def _config(methods=PLAIN, **kw):
    return SplitMNISTConfig(
        hidden_dims=(32, 16), train_per_class=20, validation_per_class=5,
        test_per_class=5, methods=methods, device="cpu", upgd_uniform_factor=0.5, **kw,
    )


@pytest.mark.parametrize("arm,mode", list(zip(PLAIN, MODES)))
def test_plain_specs_are_the_vanilla_baseline_with_an_upgd_mode(arm, mode):
    spec = _METHOD_SPECS[arm]
    assert spec.upgd == mode
    assert not spec.replay and not spec.slowheat and not spec.derpp and not spec.er_ace
    assert not spec.distillation
    assert arm in UPGD_METHODS
    assert arm not in RANDOM_FIXED_METHODS and arm not in UNIFORM_PLASTICITY_METHODS
    replay_arm = REPLAY[PLAIN.index(arm)]
    assert _METHOD_SPECS[replay_arm] == replace(spec, replay=True)


def test_build_optimizer_passes_the_sweep_fields():
    config = _config(upgd_lr=0.1, upgd_sigma=1e-2, upgd_beta_utility=0.9,
                     upgd_weight_decay=1e-3, upgd_scaling="local", upgd_log_dispersion=True)
    for arm, mode in zip(PLAIN, MODES):
        opt = _build_optimizer(arm, build_paired_models(config)[arm], config)
        assert isinstance(opt, UPGD) and opt.mode == mode
        g = opt.param_groups[0]
        assert (g["lr"], g["sigma"], g["beta_utility"], g["weight_decay"]) == (0.1, 1e-2, 0.9, 1e-3)
        assert opt.scaling == "local" and opt.log_dispersion
    default = _build_optimizer("upgd", build_paired_models(_config())["upgd"], _config())
    assert default.scaling == "global" and not default.log_dispersion
    assert default.param_groups[0]["weight_decay"] == 0.0


def test_sweep_fields_stay_out_of_the_payload_at_their_defaults():
    payload = config_payload(_config(methods=REPLAY))
    for field in ("upgd_weight_decay", "upgd_scaling", "upgd_log_dispersion"):
        assert field not in payload
    assert "upgd_lr" in payload
    swept = config_payload(_config(upgd_weight_decay=1e-3, upgd_scaling="local",
                                   upgd_log_dispersion=True))
    assert swept["upgd_weight_decay"] == 1e-3 and swept["upgd_scaling"] == "local"
    assert swept["upgd_log_dispersion"] is True
    plain = SplitMNISTConfig(methods=("replay",))
    assert not any(k.startswith("upgd_") for k in config_payload(plain))


def test_plain_arms_run_and_dispersion_is_logged_per_stage():
    config = _config(upgd_log_dispersion=True)
    results = run_split_mnist(config, _tiny_tasks(config))
    for arm in PLAIN:
        hist = results[arm]["upgd_history"]
        assert len(hist) == config.task_count
        previous = 0
        for h in hist:
            d = h["dispersion"]
            acc = d["accumulated"]
            assert sum(acc["hist_counts"]) == acc["steps"] * d["snapshot"]["numel"]
            assert acc["steps"] > 0
            # the histogram covers exactly this stage's steps (reset at every stage end)
            assert acc["elements"] == h["factor_count"] - previous
            previous = h["factor_count"]
    m = results["upgd"]["upgd_history"][-1]["dispersion"]
    assert 0.0 < m["snapshot"]["mean"] < 1.0 and m["max_raw_u"] is not None
    assert results["upgd_vanilla"]["upgd_history"][-1]["dispersion"]["snapshot"]["std"] == 0.0


def test_pipeline_logging_does_not_change_results():
    off = _config(methods=("upgd", "replay_upgd_random_fixed"))
    on = replace(off, upgd_log_dispersion=True)
    r_off = run_split_mnist(off, _tiny_tasks(off))
    r_on = run_split_mnist(on, _tiny_tasks(on))
    for arm in off.methods:
        assert r_off[arm]["training_losses"] == r_on[arm]["training_losses"]
        assert r_off[arm]["accuracy_matrix"] == r_on[arm]["accuracy_matrix"]
        assert "dispersion" not in r_off[arm]["upgd_history"][-1]
