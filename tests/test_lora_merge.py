"""Contract tests for the merge_* arms (caminho B: heat at consolidation).

Each test measures the property the arm claims (exact bank, row factor,
pairing quantity) on a real forward/optimizer step of a tiny Qwen, instead of
inspecting internal flags.
"""

from __future__ import annotations

import pytest
import torch
from transformers import AutoConfig, Qwen2ForSequenceClassification

from dual_heater.lora_slowheat import (
    MERGE_METHODS,
    LoRASlowHeatConfig,
    build_lora_slowheat,
)
from dual_heater.optim import SlowHeatAdamW

RANK = 4
LABELS = 6


def _tiny_qwen() -> Qwen2ForSequenceClassification:
    config = AutoConfig.from_pretrained("Qwen/Qwen2.5-0.5B")
    config.num_labels = LABELS
    config.num_hidden_layers = 2
    config.hidden_size = 32
    config.intermediate_size = 64
    config.num_attention_heads = 4
    config.num_key_value_heads = 2
    config.pad_token_id = 0
    config.vocab_size = 128
    config.torch_dtype = torch.float32
    if getattr(config, "layer_types", None):
        # Needed for save/reload: the published config lists 24 layers.
        config.layer_types = config.layer_types[:2]
    torch.manual_seed(0)
    return Qwen2ForSequenceClassification(config)


def _build(method: str, **overrides):
    config = LoRASlowHeatConfig(method=method, rank=RANK, **overrides)
    return build_lora_slowheat(_tiny_qwen(), config)


def _batch(seed: int = 1):
    generator = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(1, 128, (3, 7), generator=generator)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[:, -2:] = 0
    labels = torch.randint(0, LABELS, (3,), generator=generator)
    return input_ids, attention_mask, labels


def _optimizer(model, instrumentation, lr: float = 0.05):
    optimizer = SlowHeatAdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    instrumentation.register_plasticity_masks(optimizer)
    return optimizer


def _train(model, instrumentation, optimizer, steps: int = 3, seed: int = 1):
    model.train()
    instrumentation.train()
    for step in range(steps):
        input_ids, attention_mask, labels = _batch(seed + step)
        with instrumentation.validity(attention_mask):
            loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)


@torch.no_grad()
def _logits(model, instrumentation):
    model.eval()
    instrumentation.eval()
    input_ids, attention_mask, _ = _batch(99)
    with instrumentation.validity(attention_mask):
        return model(input_ids=input_ids, attention_mask=attention_mask).logits.clone()


def _module_delta(adapted, scaling):
    return scaling * adapted.lora_b.weight.detach() @ adapted.lora_a.weight.detach()


def test_merge_arms_train_both_factors_and_carry_no_training_mask():
    for method in MERGE_METHODS:
        model, instrumentation = _build(method)
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        assert any(".lora_A." in n for n in names), method
        assert any(".lora_B." in n for n in names), method
        assert instrumentation.mask_bindings() == [], method


def test_merge_full_bank_reproduces_the_trained_function_exactly():
    model, instrumentation = _build("merge_full")
    optimizer = _optimizer(model, instrumentation)
    _train(model, instrumentation, optimizer)
    before = _logits(model, instrumentation)
    stats = instrumentation.merge_and_reset(optimizer)
    after = _logits(model, instrumentation)
    assert stats["merge_retained"] == pytest.approx(1.0)
    torch.testing.assert_close(after, before, rtol=1e-5, atol=1e-5)
    for adapted in instrumentation.modules:
        assert torch.count_nonzero(adapted.lora_b.weight) == 0
        assert adapted.bank_a.shape[0] == RANK


def test_merge_resets_adapter_optimizer_state_but_keeps_the_head():
    model, instrumentation = _build("merge_full")
    optimizer = _optimizer(model, instrumentation)
    _train(model, instrumentation, optimizer)
    head = [p for n, p in model.named_parameters() if p.requires_grad and "score" in n]
    assert head and all(p in optimizer.state for p in head)
    instrumentation.merge_and_reset(optimizer)
    for adapted in instrumentation.modules:
        assert adapted.lora_a.weight not in optimizer.state
        assert adapted.lora_b.weight not in optimizer.state
    assert all(p in optimizer.state for p in head)


def test_second_merge_stacks_the_bank_and_stays_exact():
    model, instrumentation = _build("merge_full")
    optimizer = _optimizer(model, instrumentation)
    _train(model, instrumentation, optimizer, seed=1)
    instrumentation.merge_and_reset(optimizer)
    _train(model, instrumentation, optimizer, seed=7)
    before = _logits(model, instrumentation)
    instrumentation.merge_and_reset(optimizer)
    after = _logits(model, instrumentation)
    torch.testing.assert_close(after, before, rtol=1e-5, atol=1e-5)
    assert instrumentation.modules[0].bank_a.shape[0] == 2 * RANK


def test_merge_heat_first_boundary_keeps_everything():
    """No previous task, no heat: the first delta is merged whole."""

    model, instrumentation = _build("merge_heat")
    optimizer = _optimizer(model, instrumentation)
    _train(model, instrumentation, optimizer)
    stats = instrumentation.merge_and_reset(optimizer)
    assert stats["merge_retained"] == pytest.approx(1.0)


def test_merge_heat_scales_each_output_row_of_the_delta_by_its_factor():
    model, instrumentation = _build("merge_heat", slow_strength=5.0)
    optimizer = _optimizer(model, instrumentation)
    _train(model, instrumentation, optimizer, seed=1)
    instrumentation.merge_and_reset(optimizer)
    instrumentation.consolidate()  # heat of task 0 now exists
    _train(model, instrumentation, optimizer, seed=11)
    adapted = instrumentation.modules[0]
    scaling = instrumentation._scaling(adapted)
    delta = _module_delta(adapted, scaling)
    factor = instrumentation.merge_factor(adapted)
    assert (factor < 1.0).any() and (factor == 1.0).any()
    bank_before = (adapted.bank_b @ adapted.bank_a).clone()
    instrumentation.merge_and_reset(optimizer)
    added = adapted.bank_b @ adapted.bank_a - bank_before
    torch.testing.assert_close(added, factor.reshape(-1, 1) * delta, rtol=1e-5, atol=1e-6)


def test_hard_merge_heat_leaves_protected_rows_untouched():
    model, instrumentation = _build("merge_heat", hard=True)
    optimizer = _optimizer(model, instrumentation)
    _train(model, instrumentation, optimizer, seed=1)
    instrumentation.merge_and_reset(optimizer)
    instrumentation.consolidate()
    _train(model, instrumentation, optimizer, seed=11)
    adapted = instrumentation.modules[0]
    protected = instrumentation.merge_factor(adapted) == 0.0
    assert protected.any()
    bank_before = (adapted.bank_b @ adapted.bank_a).clone()
    instrumentation.merge_and_reset(optimizer)
    added = adapted.bank_b @ adapted.bank_a - bank_before
    assert torch.count_nonzero(added[protected]) == 0
    assert torch.count_nonzero(added[~protected]) > 0


def test_merge_uniform_calibration_sets_every_row_to_the_target():
    model, instrumentation = _build("merge_uniform")
    assert instrumentation.merge_plasticity() == pytest.approx(1.0)
    solved = instrumentation.calibrate_to_target_plasticity(0.85)
    assert solved["solved"] == 1.0
    assert instrumentation.merge_plasticity() == pytest.approx(0.85)
    for adapted in instrumentation.modules:
        assert torch.allclose(instrumentation.merge_factor(adapted), torch.tensor(0.85))


@pytest.mark.parametrize("method", ["merge_heat", "merge_random"])
def test_merge_heat_calibration_hits_the_target(method):
    model, instrumentation = _build(method)
    optimizer = _optimizer(model, instrumentation)
    _train(model, instrumentation, optimizer)
    instrumentation.merge_and_reset(optimizer)
    instrumentation.consolidate()
    solved = instrumentation.calibrate_to_target_plasticity(0.85)
    assert solved["solved"] == 1.0
    assert instrumentation.merge_plasticity() == pytest.approx(0.85, abs=1e-3)


def test_merge_plasticity_is_the_element_weighted_mean_of_the_delta():
    model, instrumentation = _build("merge_heat", slow_strength=5.0)
    optimizer = _optimizer(model, instrumentation)
    _train(model, instrumentation, optimizer)
    instrumentation.merge_and_reset(optimizer)
    instrumentation.consolidate()
    kept = 0.0
    total = 0
    for adapted in instrumentation.modules:
        shape = (adapted.lora_b.weight.shape[0], adapted.lora_a.weight.shape[1])
        factor = instrumentation.merge_factor(adapted).reshape(-1, 1).expand(shape)
        kept += float(factor.sum())
        total += factor.numel()
    widths = {a.lora_a.weight.shape[1] for a in instrumentation.modules}
    assert len(widths) > 1  # the weighting is only tested if widths differ
    assert instrumentation.merge_plasticity() == pytest.approx(kept / total)


def test_merge_random_moves_factors_without_changing_them():
    heat_model, heat = _build("merge_heat", random_seed=3)
    rand_model, rand = _build("merge_random", random_seed=3)
    for model, instrumentation in ((heat_model, heat), (rand_model, rand)):
        optimizer = _optimizer(model, instrumentation)
        _train(model, instrumentation, optimizer)
        instrumentation.merge_and_reset(optimizer)
        instrumentation.consolidate()
    assert rand.last_reassignment is not None
    moved = False
    for a, b in zip(heat.modules, rand.modules):
        fa, fb = heat.merge_factor(a), rand.merge_factor(b)
        torch.testing.assert_close(torch.sort(fa).values, torch.sort(fb).values)
        moved |= not torch.equal(fa, fb)
    assert moved
    assert heat.merge_plasticity() == pytest.approx(rand.merge_plasticity())


def test_tracker_sees_the_bank():
    """Importance after a merge is measured on base + bank + new adapter."""

    model, instrumentation = _build("merge_heat")
    optimizer = _optimizer(model, instrumentation)
    _train(model, instrumentation, optimizer)
    instrumentation.merge_and_reset(optimizer)
    adapted = instrumentation.modules[0]
    seen = {}

    def grab(_m, _i, output):
        seen["out"] = output.detach().clone()

    handle = adapted.layer.register_forward_hook(grab)
    _logits(model, instrumentation)
    handle.remove()
    with_bank = seen["out"]
    bank_a, bank_b = adapted.bank_a, adapted.bank_b
    adapted.bank_a = adapted.bank_b = None
    handle = adapted.layer.register_forward_hook(grab)
    _logits(model, instrumentation)
    handle.remove()
    adapted.bank_a, adapted.bank_b = bank_a, bank_b
    assert not torch.allclose(with_bank, seen["out"])


def test_merge_and_reset_rejects_non_merge_arms():
    _, instrumentation = _build("exact")
    with pytest.raises(RuntimeError):
        instrumentation.merge_and_reset()


def test_runner_wires_the_new_flags():
    from experiments.qwen_lora_slowheat import ARMS, build_parser, build_run_config

    assert MERGE_METHODS <= set(ARMS)
    arguments = build_parser().parse_args(
        ["--output", "x", "--dtype", "fp16", "--loss-scale", "512", "--shard",
         "--arms", "merge_heat", "merge_uniform"]
    )
    config = build_run_config(arguments)
    assert config.dtype == "fp16"
    assert config.loss_scale == 512.0
    assert config.shard is True
    defaults = build_run_config(build_parser().parse_args(["--output", "x"]))
    assert (defaults.dtype, defaults.loss_scale, defaults.shard) == ("fp32", 1.0, False)


def test_fp16_base_trains_and_merges_with_fp32_trainables(tmp_path):
    """The Kaggle path: fp16 base, fp32 LoRA + head, static loss scale."""

    from experiments.qwen_lora_slowheat import RunConfig, _build_model

    _tiny_qwen().save_pretrained(tmp_path)
    config = RunConfig(model_name=str(tmp_path), rank=RANK, dtype="fp16", device="cpu")
    model, instrumentation = _build_model(config, LABELS, "merge_heat")
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable and all(p.dtype == torch.float32 for p in trainable)
    frozen = [p for p in model.parameters() if not p.requires_grad]
    assert any(p.dtype == torch.float16 for p in frozen)
    optimizer = _optimizer(model, instrumentation)
    model.train()
    instrumentation.train()
    input_ids, attention_mask, labels = _batch()
    with instrumentation.validity(attention_mask):
        loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
    (loss * 1024.0).backward()
    for parameter in trainable:
        if parameter.grad is not None:
            parameter.grad.div_(1024.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    instrumentation.merge_and_reset(optimizer)
    instrumentation.consolidate()
    heat = torch.cat([a.tracker.slow_heat for a in instrumentation.modules])
    assert torch.isfinite(heat).all() and (heat > 0).any()


def _two_tasks(method, **overrides):
    model, instrumentation = _build(method, **overrides)
    optimizer = _optimizer(model, instrumentation)
    _train(model, instrumentation, optimizer, seed=1)
    first = instrumentation.merge_and_reset(optimizer)
    instrumentation.consolidate()
    solved = instrumentation.calibrate_to_target_plasticity(0.75)
    _train(model, instrumentation, optimizer, seed=11)
    return model, instrumentation, optimizer, first, solved


def test_merge_magnitude_keeps_whole_first_delta_then_trims_to_target():
    _, instrumentation, optimizer, first, solved = _two_tasks("merge_magnitude")
    assert first["merge_retained"] == pytest.approx(1.0)
    assert solved["solved"] == 1.0
    second = instrumentation.merge_and_reset(optimizer)
    assert second["merge_retained"] == pytest.approx(0.75, abs=0.005)


def test_merge_magnitude_keeps_exactly_the_largest_rows_of_the_delta():
    _, instrumentation, optimizer, _, _ = _two_tasks("merge_magnitude")
    adapted = instrumentation.modules[0]
    delta = _module_delta(adapted, instrumentation._scaling(adapted))
    norms = delta.norm(dim=1)
    rows = norms.numel()
    keep = int(round(0.75 * rows))
    expected = torch.zeros(rows)
    expected[torch.argsort(-norms, stable=True)[:keep]] = 1.0
    factor = instrumentation.merge_factor(adapted)
    assert torch.equal(factor, expected)
    kept_min = norms[factor == 1.0].min()
    dropped_max = norms[factor == 0.0].max()
    assert kept_min >= dropped_max
    bank_before = (adapted.bank_b @ adapted.bank_a).clone()
    instrumentation.merge_and_reset(optimizer)
    added = adapted.bank_b @ adapted.bank_a - bank_before
    torch.testing.assert_close(added, expected.reshape(-1, 1) * delta, rtol=1e-5, atol=1e-6)


def test_merge_magnitude_uses_no_heat():
    _, instrumentation = _build("merge_magnitude")
    assert all(adapted.tracker is None for adapted in instrumentation.modules)
