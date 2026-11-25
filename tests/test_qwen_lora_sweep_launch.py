"""Contract tests for the LoRA sweep launcher seam.

The sweep runs one seed across every arm on one GPU. Two fields decide whether
the resulting contrast means anything, and both fail silently if the launcher
drops them:

* the uniform learning-rate scale that pairs ``lr_control`` with a masked arm;
* ``alpha``, because the adapter scaling is ``alpha / rank`` and a rank sweep
  that leaves ``alpha`` fixed varies scale and capacity together.

The child environment matters for the same reason: without
``CUDA_DEVICE_ORDER=PCI_BUS_ID`` the card index is renumbered by CUDA, and a
sweep can mix two GPU models whose numbers are not comparable.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from experiments.qwen_lora_sweep import (
    Job,
    _command,
    _environment,
    _format_table,
    _plasticity_gate,
)


def _arguments(**overrides: object) -> argparse.Namespace:
    base: dict[str, object] = {
        "tasks": 10,
        "seed": 10_000_003,
        "train_per_class": 50,
        "eval_per_class": 20,
        "batch_size": 8,
        "epochs_per_task": 3,
        "max_length": 48,
        "rank": 16,
        "slow_strength": 3.0,
        "plasticity_budget": 0.5,
        "arms": ["vanilla", "rank", "leak", "lr_control"],
        "hard": False,
        "target_plasticity": None,
        "learning_rate_scale": None,
        "alpha": None,
        "model": None,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def _job(gpu: int = 2, seed: int = 10_000_003) -> Job:
    return Job(seed=seed, gpu=gpu, output=Path(f"/tmp/sweep/seed_{seed}"))


def _value(command: list[str], flag: str) -> str | None:
    assert command.count(flag) <= 1, f"{flag} repetido: {command}"
    if flag not in command:
        return None
    return command[command.index(flag) + 1]


def test_learning_rate_scale_is_forwarded_when_set() -> None:
    command = _command(_job(), _arguments(learning_rate_scale=0.85))
    assert _value(command, "--learning-rate-scale") == repr(0.85)


def test_learning_rate_scale_is_absent_when_not_set() -> None:
    """An unset scale must not be forwarded as a default: a scale of 1.0 would
    silently run the control untreated and the contrast would vanish."""
    command = _command(_job(), _arguments())
    assert "--learning-rate-scale" not in command


def test_alpha_is_forwarded_when_pinned() -> None:
    command = _command(_job(), _arguments(rank=64, alpha=64.0))
    assert _value(command, "--rank") == "64"
    assert _value(command, "--alpha") == repr(64.0)


def test_alpha_is_absent_when_not_pinned() -> None:
    command = _command(_job(), _arguments())
    assert "--alpha" not in command


def test_rank_and_target_plasticity_still_forwarded() -> None:
    command = _command(_job(), _arguments(rank=32, target_plasticity=0.85))
    assert _value(command, "--rank") == "32"
    assert _value(command, "--target-plasticity") == str(0.85)


def test_model_is_forwarded_when_pinned() -> None:
    """model_name had no CLI wiring, so a "1.5B" run retrained the 0.5B default
    while the launcher reported success. A protocol that changes the model size
    must pin the model on the list that runs."""
    command = _command(_job(), _arguments(model="Qwen/Qwen2.5-1.5B"))
    assert _value(command, "--model") == "Qwen/Qwen2.5-1.5B"


def test_model_is_absent_when_not_pinned() -> None:
    assert "--model" not in _command(_job(), _arguments())


def test_interpreter_comes_from_the_environment_when_set(monkeypatch) -> None:
    """Worktrees share one virtualenv that lives in the main checkout, so the
    relative default does not exist there and every child would die at spawn."""
    monkeypatch.setenv("SWEEP_PYTHON", "/mnt/B-SSD/fachel/dual-heater-mlp/.venv/bin/python")
    command = _command(_job(), _arguments())
    assert command[0] == "/mnt/B-SSD/fachel/dual-heater-mlp/.venv/bin/python"


def test_interpreter_defaults_to_the_local_venv(monkeypatch) -> None:
    monkeypatch.delenv("SWEEP_PYTHON", raising=False)
    assert _command(_job(), _arguments())[0] == ".venv/bin/python"


def test_environment_pins_the_nvidia_smi_index_order() -> None:
    environment = _environment(_job(gpu=2))
    assert environment["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert environment["CUDA_VISIBLE_DEVICES"] == "2"


def test_environment_inherits_hf_home_when_exported(monkeypatch) -> None:
    monkeypatch.setenv("HF_HOME", "/mnt/B-SSD/fachel/dual-heater-mlp/.hf-cache")
    assert _environment(_job())["HF_HOME"] == "/mnt/B-SSD/fachel/dual-heater-mlp/.hf-cache"


def test_environment_defaults_hf_home_to_the_local_cache(monkeypatch) -> None:
    monkeypatch.delenv("HF_HOME", raising=False)
    assert _environment(_job())["HF_HOME"] == ".hf-cache"


# ---------------------------------------------------------------------------
# pairing gate: surface plasticity, not the mask-scoped average
# ---------------------------------------------------------------------------


def _per_arm(**surfaces: float) -> dict:
    metrics = (
        "final_average_accuracy",
        "average_forgetting",
        "backward_transfer",
        "wall_clock_seconds",
        "peak_memory_mib",
        "train_tokens",
        "effective_plasticity",
        "surface_plasticity",
    )
    out: dict = {}
    for arm, surface in surfaces.items():
        out[arm] = {metric: {"mean": 0.0, "std": 0.0, "n": 10} for metric in metrics}
        out[arm]["surface_plasticity"] = {"mean": surface, "std": 0.01, "n": 10}
    return out


def test_gate_passes_when_the_treatment_matches_the_control() -> None:
    gate = _plasticity_gate(
        _per_arm(vanilla=1.0, rank=0.8508, leak=0.8508, lr_control=0.8500),
        ["vanilla", "rank", "leak", "lr_control"],
    )
    assert gate["rank"]["passed"] is True
    assert gate["leak"]["passed"] is True
    assert abs(gate["rank"]["abs_difference"] - 0.0008) < 1e-9


def test_gate_fails_when_the_control_trained_untreated() -> None:
    """The failure this exists to catch: an lr_control at 1.0 while the
    treatment removed plasticity. The mask-scoped average would have reported
    the treatment as 0.850 and the control as 1.000 all along."""
    gate = _plasticity_gate(
        _per_arm(vanilla=1.0, rank=0.8500, lr_control=1.0),
        ["vanilla", "rank", "lr_control"],
    )
    assert gate["rank"]["passed"] is False
    assert gate["rank"]["abs_difference"] == pytest.approx(0.15)


def test_gate_is_empty_without_a_control() -> None:
    assert _plasticity_gate(_per_arm(vanilla=1.0, rank=0.85), ["vanilla", "rank"]) == {}


def test_table_reports_both_plasticity_quantities() -> None:
    """E_eff alone makes a matched run look unmatched, because the control has
    no mask binding for that average to see."""
    table = _format_table(
        _per_arm(vanilla=1.0, rank=0.8508, lr_control=0.8500),
        ["vanilla", "rank", "lr_control"],
    )
    header = table.splitlines()[0]
    assert "E_eff" in header
    assert "E_sup" in header
    assert len(header.split("|")) == len(table.splitlines()[2].split("|"))


def test_gate_records_a_declared_exemption_instead_of_failing() -> None:
    """The frozen pair is paired by nominal capacity (both freeze A), not by
    E: freezing A caps E_sup at the surviving surface fraction, so the
    treatment can never reach the control's target. The protocol declares it,
    and the gate must report the exemption instead of failing it."""
    gate = _plasticity_gate(
        _per_arm(vanilla=1.0, frozen_a_control=0.624, exact=0.533, lr_control=0.850),
        ["vanilla", "frozen_a_control", "exact", "lr_control"],
        exempt=("frozen_a_control", "exact"),
        exempt_reason="B5: par congelado pareado por capacidade nominal",
    )
    assert gate["frozen_a_control"]["exempt"] is True
    assert gate["frozen_a_control"]["passed"] is None
    assert gate["frozen_a_control"]["abs_difference"] == pytest.approx(0.226)
    assert gate["frozen_a_control"]["exempt_reason"].startswith("B5")
    assert gate["exact"]["passed"] is None


def test_gate_refuses_to_exempt_an_arm_that_does_not_freeze_a() -> None:
    """Exempting a mask-only arm would hide exactly the defect the gate
    exists to catch: an lr_control that trained untreated."""
    with pytest.raises(ValueError, match="congelam A"):
        _plasticity_gate(
            _per_arm(vanilla=1.0, rank=0.85, lr_control=1.0),
            ["vanilla", "rank", "lr_control"],
            exempt=("rank",),
            exempt_reason="tentativa de isentar o braco cru",
        )


def test_gate_exemption_requires_a_declared_reason() -> None:
    with pytest.raises(ValueError, match="gate-exempt-reason"):
        _plasticity_gate(
            _per_arm(vanilla=1.0, exact=0.533, lr_control=0.850),
            ["vanilla", "exact", "lr_control"],
            exempt=("exact",),
        )


def test_gate_still_fails_a_non_exempt_arm_next_to_an_exempt_one() -> None:
    gate = _plasticity_gate(
        _per_arm(vanilla=1.0, rank=0.85, exact=0.533, lr_control=1.0),
        ["vanilla", "rank", "exact", "lr_control"],
        exempt=("exact",),
        exempt_reason="B5: par congelado pareado por capacidade nominal",
    )
    assert gate["rank"]["passed"] is False
    assert gate["rank"]["exempt"] is False
    assert gate["exact"]["passed"] is None
