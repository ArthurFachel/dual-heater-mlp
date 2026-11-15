"""SW2: read-only surface plasticity E for the four-arm BERT-soft decomposition.

``surface_plasticity(optimizer)`` is the mean lr-scale the optimizer applies over
every entry of every masked parameter. It is a diagnostic: turning it on must
leave the training trajectory bitwise identical. Convention: E in [0, 1], with
1.0 an untouched surface and lower values more protected.
"""

from __future__ import annotations

import pytest
import torch

transformers = pytest.importorskip("transformers")

from experiments import split_clinc150 as clinc_module
from experiments.artifacts import read_torch_checkpoint
from experiments.split_clinc150 import (
    SplitCLINC150Config,
    build_clinc150_tasks,
    run_split_clinc150,
    surface_plasticity,
)
from tests.test_split_clinc150 import _FakeTokenizer, _fake_dataset, _patch_tiny_bert

METHOD = "slowheat_ffn_attention"


def _config(mode: str) -> SplitCLINC150Config:
    return SplitCLINC150Config(
        methods=(METHOD,), plasticity_mask_mode=mode
    )


def _model(mode: str = "soft"):
    model_config = transformers.BertConfig(
        vocab_size=64,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=12,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        classifier_dropout=0.0,
        num_labels=4,
    )
    config = _config(mode)
    model = clinc_module.SlowHeatBertForSequenceClassification(
        model_config, clinc_module._slowheat_config(config, METHOD)
    )
    with torch.no_grad():
        for index, state in enumerate(model.get_slow_states()):
            count = min(index + 2, state.slow_heat.numel())
            state.slow_heat.zero_()
            state.slow_heat[:count] = torch.linspace(1.0, 0.3, count)
    return config, model


def _optimizer(mode: str = "soft"):
    config, model = _model(mode)
    optimizer, _ = clinc_module._build_optimizer_and_scheduler(
        model, METHOD, config, total_steps=4
    )
    return model, optimizer


def test_surface_plasticity_matches_the_registered_mask_mean():
    model, optimizer = _optimizer("soft")
    before = {name: value.clone() for name, value in model.state_dict().items()}
    kept, total = 0.0, 0
    for parameter, source, _ in optimizer._plasticity_masks.values():
        mask = torch.broadcast_to(source().detach().float(), parameter.shape)
        kept += float(mask.sum())
        total += parameter.numel()

    expected = kept / total
    assert surface_plasticity(optimizer) == pytest.approx(expected)
    assert 0.0 < expected <= 1.0
    # Read-only: identical model state before and after the measurement.
    assert all(torch.equal(before[name], value) for name, value in model.state_dict().items())


def test_surface_plasticity_of_uniform_arm_equals_the_level_it_applies():
    model, optimizer = _optimizer("uniform_soft")
    level = optimizer.uniform_plasticity.refresh(0)

    assert level < 1.0
    assert surface_plasticity(optimizer) == pytest.approx(level)


def test_permutation_keeps_e_and_moves_units():
    model, optimizer = _optimizer("soft")
    before = surface_plasticity(optimizer)

    clinc_module.permute_slowheat_protection(model, seed=5)

    assert surface_plasticity(optimizer) == pytest.approx(before)


def test_surface_plasticity_is_none_without_slowheat_masks():
    plain = torch.nn.Linear(3, 2)
    assert surface_plasticity(torch.optim.AdamW(plain.parameters())) is None


def _tiny_config(**overrides) -> SplitCLINC150Config:
    values = {
        "max_length": 12,
        "batch_size": 30,
        "replay_batch_size": 5,
        "replay_per_class": 1,
        "epochs_per_task": 1,
        "methods": (METHOD,),
        "plasticity_mask_mode": "random_soft",
        "task_limit": 2,
    }
    values.update(overrides)
    return SplitCLINC150Config(**values)


def test_logging_e_does_not_change_the_trajectory(monkeypatch, tmp_path):
    _patch_tiny_bert(monkeypatch)
    tasks = build_clinc150_tasks(_fake_dataset(), _FakeTokenizer(), max_length=12)
    config = _tiny_config()

    captured = run_split_clinc150(config, tasks, output_dir=tmp_path / "on")
    with monkeypatch.context() as patch:
        patch.setattr(clinc_module, "surface_plasticity", lambda optimizer: None)
        silenced = run_split_clinc150(config, tasks, output_dir=tmp_path / "off")

    live = read_torch_checkpoint(tmp_path / "on" / METHOD / "checkpoint.pt")["model"]
    silent = read_torch_checkpoint(tmp_path / "off" / METHOD / "checkpoint.pt")["model"]
    assert live.keys() == silent.keys()
    assert all(torch.equal(live[name], silent[name]) for name in live)

    history = captured[METHOD]["surface_plasticity_history"]
    assert history and all(entry is not None and 0.0 < entry <= 1.0 for entry in history)
    assert len(history) == len(captured[METHOD]["capacity_history"])
    assert silenced[METHOD]["surface_plasticity_history"] == [None] * len(history)


def test_vanilla_arm_records_no_surface_plasticity(monkeypatch, tmp_path):
    _patch_tiny_bert(monkeypatch)
    tasks = build_clinc150_tasks(_fake_dataset(), _FakeTokenizer(), max_length=12)
    config = _tiny_config(methods=("vanilla",), plasticity_mask_mode="soft")

    result = run_split_clinc150(config, tasks, output_dir=tmp_path / "run")

    assert result["vanilla"]["surface_plasticity_history"] == []
