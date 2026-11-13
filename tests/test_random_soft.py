"""random_soft: random control for the SOFT mask (T3b, BERT CLINC150).

Same multiset of slow_heat values per state as the selected arm (same count, same
lr-scale values, same mean plasticity), on units drawn at random. Mirrors the
random_hard control, but keeps the soft factors instead of binarizing them.
"""

from __future__ import annotations

import pytest
import torch
import transformers

from experiments import split_clinc150 as clinc_module
from experiments.split_clinc150 import SplitCLINC150Config


def _model(mode: str = "random_soft"):
    model_config = transformers.BertConfig(
        vocab_size=64,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=12,
        num_labels=4,
    )
    config = SplitCLINC150Config(
        methods=("slowheat_ffn_attention",),
        plasticity_mask_mode=mode,
    )
    model = clinc_module.SlowHeatBertForSequenceClassification(
        model_config,
        clinc_module._slowheat_config(config, "slowheat_ffn_attention"),
    )
    with torch.no_grad():
        for index, state in enumerate(model.get_slow_states()):
            count = min(index + 2, state.slow_heat.numel())
            state.slow_heat.zero_()
            state.slow_heat[:count] = torch.linspace(1.0, 0.3, count)
    return config, model


def test_config_accepts_random_soft():
    SplitCLINC150Config(plasticity_mask_mode="random_soft").validate()


def test_random_soft_registers_a_soft_mask(monkeypatch):
    config, model = _model()
    received = []
    monkeypatch.setattr(
        model,
        "register_plasticity_masks",
        lambda optimizer, *, hard=False: received.append(hard),
    )
    clinc_module._build_optimizer_and_scheduler(
        model, "slowheat_ffn_attention", config, total_steps=4
    )
    assert received == [False]


def test_permute_preserves_multiset_moves_units_and_is_deterministic():
    _, first = _model()
    _, second = _model()
    before = [state.slow_heat.detach().clone() for state in first.get_slow_states()]

    clinc_module.permute_slowheat_protection(first, seed=123)
    clinc_module.permute_slowheat_protection(second, seed=123)

    moved = False
    for original, state_a, state_b in zip(before, first.get_slow_states(), second.get_slow_states()):
        assert torch.equal(state_a.slow_heat, state_b.slow_heat)
        assert torch.equal(
            torch.sort(original).values, torch.sort(state_a.slow_heat).values
        )
        assert int(torch.count_nonzero(original)) == int(torch.count_nonzero(state_a.slow_heat))
        # soft values kept, not binarized
        assert not set(torch.unique(state_a.slow_heat).tolist()) <= {0.0, 1.0}
        if not torch.equal(original, state_a.slow_heat):
            moved = True
    assert moved

    _, third = _model()
    clinc_module.permute_slowheat_protection(third, seed=124)
    assert any(
        not torch.equal(a.slow_heat, b.slow_heat)
        for a, b in zip(first.get_slow_states(), third.get_slow_states())
    )


def test_permute_changes_which_units_get_the_small_lr_scale():
    _, model = _model()
    scales_before = [state.get_lr_scales().clone() for state in model.get_slow_states()]
    clinc_module.permute_slowheat_protection(model, seed=7)
    scales_after = [state.get_lr_scales() for state in model.get_slow_states()]
    for a, b in zip(scales_before, scales_after):
        assert torch.allclose(a.mean(), b.mean())
        assert torch.allclose(torch.sort(a).values, torch.sort(b).values)
    assert any(not torch.allclose(a, b) for a, b in zip(scales_before, scales_after))
