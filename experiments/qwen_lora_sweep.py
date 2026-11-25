"""Multi-seed, multi-GPU orchestrator for the LoRA SlowHeat benchmark.

Each worker process runs ONE seed across ALL arms on ONE GPU. Arms therefore
stay paired within a seed (identical data stream, identical batch order), which
is what the paired sign test requires. Seeds are independent, so distributing
them across heterogeneous cards changes wall-clock per seed but not any metric.

This is NOT DDP: there is no gradient communication, and the cards may differ.

Status: EXPLORATORY. Seeds come from the declared exploratory sequence
``11 * k``; the confirmatory seeds reserved in ``confirmatory_split_mnist`` are
rejected so an exploratory sweep cannot burn them.

Run:
    HF_HOME=.hf-cache .venv/bin/python -m experiments.qwen_lora_sweep \\
        --output results/qwen_lora_sweep --tasks 10 --gpus 0 1 2
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dual_heater.lora_slowheat import FROZEN_A_METHODS
from experiments.confirmatory_split_mnist import CONFIRMATORY_SEEDS
from experiments.multi_seed import exact_two_sided_sign_test
from experiments.qwen_lora_slowheat import ARMS

#: Declared exploratory sequence, matching the repository convention.
DEFAULT_SEEDS: tuple[int, ...] = tuple(11 * index for index in range(1, 11))

#: Seeds frozen for the LoRA confirmation in
#: ``goals/protocol_lora_confirmation.md``. They live in their own band, far
#: from the Split-MNIST confirmatory set and from every exploratory sequence,
#: so that neither protocol can consume the other's seeds. Exploration must
#: never touch these; --confirmatory is the only way in.
LORA_CONFIRMATORY_SEEDS: tuple[int, ...] = (
    700_001,
    725_009,
    750_019,
    775_037,
    800_053,
    825_059,
    850_061,
    875_089,
    900_089,
    925_097,
)

#: The arm set frozen in the pre-registration. --confirmatory refuses to run
#: anything else, so the Holm family size cannot be chosen after the fact.
PREREGISTERED_ARMS: tuple[str, ...] = ("vanilla", "exact", "lr_control")

#: Arm every other arm is compared against in the paired analysis.
REFERENCE_ARM = "vanilla"
#: The falsifier arm: same plasticity removed, but uniformly via the learning
#: rate. A mechanism that cannot beat it is doing nothing a scalar could not do.
CONTROL_ARM = "lr_control"


@dataclass(frozen=True)
class Job:
    seed: int
    gpu: int
    output: Path


def _command(job: Job, arguments: argparse.Namespace) -> list[str]:
    """Command that runs ONE seed across every arm on one GPU.

    A pure seam: the plasticity target and the learning-rate scale are what
    make a contrast mean something, so they are asserted on the list that
    actually runs, not on the parser namespace.
    """

    # The interpreter is resolved through an env var because the worktrees
    # share one virtualenv that lives in the main checkout: a relative
    # '.venv/bin/python' does not exist here and every child would die at
    # spawn with the launcher still reporting success.
    command = [
        os.environ.get("SWEEP_PYTHON", ".venv/bin/python"),
        "-m",
        "experiments.qwen_lora_slowheat",
        "--output",
        str(job.output),
        "--tasks",
        str(arguments.tasks),
        "--seed",
        str(job.seed),
        "--device",
        "cuda:0",  # remapped by CUDA_VISIBLE_DEVICES
        "--train-per-class",
        str(arguments.train_per_class),
        "--eval-per-class",
        str(arguments.eval_per_class),
        "--batch-size",
        str(arguments.batch_size),
        "--epochs-per-task",
        str(arguments.epochs_per_task),
        "--max-length",
        str(arguments.max_length),
        "--rank",
        str(arguments.rank),
        "--slow-strength",
        str(arguments.slow_strength),
        "--plasticity-budget",
        str(arguments.plasticity_budget),
        "--arms",
        *arguments.arms,
    ]
    if arguments.hard:
        command.append("--hard")
    if arguments.target_plasticity is not None:
        command += ["--target-plasticity", str(arguments.target_plasticity)]
    if arguments.learning_rate_scale is not None:
        # The runner gives the explicit scale precedence over the target, so
        # passing both is well defined: masked arms solve their knob to the
        # target and lr_control removes the same mean plasticity uniformly.
        command += ["--learning-rate-scale", repr(arguments.learning_rate_scale)]
    if arguments.model is not None:
        # Forwarded so a scale-up run cannot silently fall back to the
        # runner default (Qwen2.5-0.5B).
        command += ["--model", arguments.model]
    if arguments.alpha is not None:
        # alpha/r is the adapter scaling. A rank sweep that leaves alpha
        # fixed varies the effective scale as well as the capacity, so the
        # launcher must pin it (see protocol_lora_rank_matched.md, section G).
        command += ["--alpha", repr(arguments.alpha)]
    return command


def _environment(job: Job) -> dict[str, str]:
    """Child environment for one seed's process.

    CUDA_DEVICE_ORDER is pinned to PCI_BUS_ID so that ``job.gpu`` is the
    nvidia-smi index. Without it CUDA renumbers the cards (on motoz the
    TITAN Xp becomes cuda:0) and a sweep silently mixes two GPU models
    whose numbers are not interchangeable (~1 p.p. on this project).

    HF_HOME and PYTHONPATH are inherited when exported, so several
    worktrees can share one model cache instead of re-downloading it.
    """

    return {
        "HF_HOME": os.environ.get("HF_HOME", ".hf-cache"),
        "PYTHONPATH": os.environ.get("PYTHONPATH", "."),
        "CUDA_VISIBLE_DEVICES": str(job.gpu),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "PATH": "/usr/bin:/bin:/usr/local/bin",
        "TOKENIZERS_PARALLELISM": "false",
    }


def _launch(job: Job, arguments: argparse.Namespace) -> subprocess.Popen:
    job.output.mkdir(parents=True, exist_ok=True)
    log = (job.output / "run.log").open("w", encoding="utf-8")
    return subprocess.Popen(
        _command(job, arguments),
        stdout=log,
        stderr=subprocess.STDOUT,
        env=_environment(job),
    )


def _aggregate(manifests: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-seed results into paired contrasts against each reference.

    Pairing is keyed by seed, never by list position: a missing or reordered
    manifest must not silently pair seed 11's treatment against seed 22's
    reference.
    """

    # seed -> arm -> metrics
    by_seed: dict[int, dict[str, dict[str, float]]] = {}
    for manifest in manifests:
        seed = int(manifest["config"]["seed"])
        for result in manifest["results"]:
            by_seed.setdefault(seed, {})[result["method"]] = {
                "final_average_accuracy": result["final_average_accuracy"],
                "average_forgetting": result["average_forgetting"],
                "backward_transfer": result["backward_transfer"],
                "wall_clock_seconds": result["wall_clock_seconds"],
                "peak_memory_mib": result["peak_memory_mib"],
                "train_tokens": float(result["train_tokens"]),
                # effective_plasticity averages only the parameters that
                # carry a mask binding, so an arm that removes plasticity
                # through the learning rate reads 1.000 there and looks
                # unmatched. surface_plasticity is the quantity the
                # protocol pairs on; both are reported so the difference
                # is visible instead of inferred.
                "effective_plasticity": result["stages"][-1]["effective_plasticity"],
                "surface_plasticity": float(result.get("surface_plasticity", float("nan"))),
            }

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
    arms = sorted({arm for arms_ in by_seed.values() for arm in arms_})
    summary: dict[str, Any] = {}
    for arm in arms:
        summary[arm] = {}
        for metric in metrics:
            series = [
                by_seed[s][arm][metric] for s in sorted(by_seed) if arm in by_seed[s]
            ]
            summary[arm][metric] = {
                "mean": float(np.mean(series)),
                "std": float(np.std(series, ddof=1)) if len(series) > 1 else 0.0,
                "n": len(series),
            }

    def contrasts_against(reference: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for arm in arms:
            if arm == reference:
                continue
            paired: dict[str, Any] = {}
            for metric in ("final_average_accuracy", "average_forgetting"):
                # Only seeds where BOTH arms ran can be paired.
                shared = [
                    s
                    for s in sorted(by_seed)
                    if arm in by_seed[s] and reference in by_seed[s]
                ]
                if not shared:
                    continue
                differences = [
                    float(by_seed[s][arm][metric] - by_seed[s][reference][metric])
                    for s in shared
                ]
                paired[metric] = {
                    "mean_difference": float(np.mean(differences)),
                    "std_difference": (
                        float(np.std(differences, ddof=1))
                        if len(differences) > 1
                        else 0.0
                    ),
                    "exact_sign_test_p": exact_two_sided_sign_test(differences),
                    "seeds": shared,
                    "per_seed_differences": differences,
                }
            out[arm] = paired
        return out

    report: dict[str, Any] = {
        "per_arm": summary,
        "paired_vs_" + REFERENCE_ARM: contrasts_against(REFERENCE_ARM),
    }
    # The contrast that isolates the mechanism: same plasticity removed, but
    # selectively via a mask instead of uniformly via the learning rate.
    if CONTROL_ARM in arms:
        report["paired_vs_" + CONTROL_ARM] = contrasts_against(CONTROL_ARM)
    return report


def _plasticity_gate(
    per_arm: dict[str, Any],
    arms: list[str],
    *,
    tolerance: float = 0.01,
    exempt: tuple[str, ...] = (),
    exempt_reason: str | None = None,
) -> dict[str, Any]:
    """Check every treatment against the control on SURFACE plasticity.

    The protocol requires |E_treatment - E_control| < tolerance per seed.
    This is the aggregate-level version of the same gate: it is what stops
    a run whose control silently trained untreated from being reported as
    matched.

    ``exempt`` names the arms the protocol pairs by NOMINAL CAPACITY
    instead of by E: freezing ``A`` caps the mean factor over the
    reference surface at the fraction of that surface which survives
    (~0.62 at r = 16), so a frozen arm can never reach the control's
    target no matter how the mask is solved. An exempt arm is recorded
    with ``passed: None`` and the declared reason, and it never fails
    the gate. Only arms that freeze ``A`` may be exempt: exempting a
    mask-only arm would hide exactly the defect this gate exists to
    catch, and an exemption without a declared reason is not an
    exemption, it is a silent edit.
    """

    control = per_arm.get(CONTROL_ARM)
    if control is None:
        return {}
    control_e = control.get("surface_plasticity", {}).get("mean")
    if exempt and not exempt_reason:
        raise ValueError(
            "um braco isento precisa de --gate-exempt-reason declarado"
        )
    not_frozen = [arm for arm in exempt if arm not in FROZEN_A_METHODS]
    if not_frozen:
        raise ValueError(
            "isencao de gate so vale para bracos que congelam A "
            f"(pareados por capacidade, nao por E): {not_frozen}"
        )
    gate: dict[str, Any] = {}
    for arm in arms:
        if arm in (CONTROL_ARM, REFERENCE_ARM):
            continue
        arm_e = per_arm.get(arm, {}).get("surface_plasticity", {}).get("mean")
        if arm_e is None or control_e is None:
            continue
        if not (np.isfinite(arm_e) and np.isfinite(control_e)):
            continue
        difference = abs(float(arm_e) - float(control_e))
        if arm in exempt:
            gate[arm] = {
                "surface_plasticity": float(arm_e),
                "control_surface_plasticity": float(control_e),
                "abs_difference": difference,
                "tolerance": tolerance,
                "passed": None,
                "exempt": True,
                "exempt_reason": exempt_reason,
            }
            continue
        gate[arm] = {
            "surface_plasticity": float(arm_e),
            "control_surface_plasticity": float(control_e),
            "abs_difference": difference,
            "tolerance": tolerance,
            "passed": bool(difference < tolerance),
            "exempt": False,
        }
    return gate


def _format_table(summary: dict[str, Any], arms: list[str]) -> str:
    header = (
        "| arm | FAA (mean+-sd) | forgetting | BWT | seconds | peak MiB "
        "| E_eff | E_sup |"
    )
    separator = "|---|---|---|---|---|---|---|---|"
    rows = []
    for arm in arms:
        if arm not in summary:
            continue
        item = summary[arm]
        rows.append(
            "| {arm} | {faa:.4f}+-{faa_sd:.4f} | {f:+.4f}+-{f_sd:.4f} | "
            "{b:+.4f} | {s:.1f} | {m:.1f} | {e:.3f} | {es:.3f} |".format(
                arm=arm,
                faa=item["final_average_accuracy"]["mean"],
                faa_sd=item["final_average_accuracy"]["std"],
                f=item["average_forgetting"]["mean"],
                f_sd=item["average_forgetting"]["std"],
                b=item["backward_transfer"]["mean"],
                s=item["wall_clock_seconds"]["mean"],
                m=item["peak_memory_mib"]["mean"],
                e=item["effective_plasticity"]["mean"],
                es=item["surface_plasticity"]["mean"],
            )
        )
    return "\n".join([header, separator, *rows])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    parser.add_argument("--train-per-class", type=int, default=50)
    parser.add_argument("--eval-per-class", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs-per-task", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=48)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--slow-strength", type=float, default=3.0)
    parser.add_argument("--plasticity-budget", type=float, default=0.5)
    parser.add_argument("--hard", action="store_true")
    parser.add_argument("--target-plasticity", type=float, default=None)
    parser.add_argument(
        "--learning-rate-scale",
        type=float,
        default=None,
        help=(
            "Explicit uniform learning-rate scale for the lr_control arm, "
            "forwarded to the runner. Needed when the treatment arm removes "
            "plasticity by masking, so that the control removes the same "
            "MEAN plasticity by step size and the contrast isolates HOW "
            "plasticity was removed rather than HOW MUCH."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Base model, forwarded to the runner. None keeps the "
            "runner default. Pin it explicitly in any protocol that "
            "changes the model size: the runner default is Qwen2.5-0.5B."
        ),
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help=(
            "LoRA alpha, forwarded to the runner. None keeps the runner's "
            "own default. A protocol that varies --rank MUST pin alpha = "
            "rank, or the adapter scaling alpha/r varies with the rank and "
            "the sweep measures capacity and scale at the same time."
        ),
    )
    parser.add_argument(
        "--confirmatory",
        action="store_true",
        help=(
            "Run the frozen LoRA confirmation: pre-registered seeds and arms "
            "only (goals/protocol_lora_confirmation.md). Refuses any deviation."
        ),
    )
    parser.add_argument(
        "--gate-exempt",
        nargs="*",
        default=[],
        metavar="ARM",
        help=(
            "Arms the protocol pairs by NOMINAL CAPACITY instead of by "
            "E (the frozen pair: freezing A caps E_sup at the surviving "
            "surface fraction, so it can never match the control target). "
            "Requires --gate-exempt-reason. Only arms that freeze A are "
            "accepted."
        ),
    )
    parser.add_argument(
        "--gate-exempt-reason",
        default=None,
        help=(
            "Declared justification for the exemption, quoted in the log "
            "and stored in sweep.json. Required with --gate-exempt."
        ),
    )
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Re-aggregate existing per-seed manifests without running anything.",
    )
    arguments = parser.parse_args()

    # The exemption is validated BEFORE any job starts: a malformed one
    # must not cost GPU hours. The same guards live in
    # _plasticity_gate so a direct call cannot bypass them.
    if arguments.gate_exempt and not arguments.gate_exempt_reason:
        parser.error("--gate-exempt exige --gate-exempt-reason declarado")
    not_frozen = [
        arm for arm in arguments.gate_exempt if arm not in FROZEN_A_METHODS
    ]
    if not_frozen:
        parser.error(
            "isencao de gate so vale para bracos que congelam A "
            f"(pareados por capacidade, nao por E): {not_frozen}"
        )

    # Two disjoint seed bands, two different guards. Split-MNIST's confirmatory
    # seeds are never valid here. The LoRA confirmatory seeds are valid ONLY
    # under --confirmatory, which also pins the pre-registered arm set: the
    # guard exists so that an exploratory sweep cannot silently burn them.
    reserved = set(arguments.seeds) & set(CONFIRMATORY_SEEDS)
    if reserved:
        raise SystemExit(
            f"seeds confirmatórias reservadas não podem ser usadas em exploração: "
            f"{sorted(reserved)}"
        )
    lora_reserved = set(arguments.seeds) & set(LORA_CONFIRMATORY_SEEDS)
    if lora_reserved and not arguments.confirmatory:
        raise SystemExit(
            f"seeds da confirmação de LoRA são reservadas e exigem --confirmatory: "
            f"{sorted(lora_reserved)}"
        )
    if arguments.confirmatory:
        if arguments.target_plasticity is None:
            raise SystemExit(
                "--confirmatory exige --target-plasticity (protocolo: E=0.85)"
            )
        expected = list(LORA_CONFIRMATORY_SEEDS)
        if sorted(arguments.seeds) != sorted(expected):
            raise SystemExit(
                "--confirmatory roda exatamente as seeds pré-registradas; "
                f"esperado {expected}, recebido {sorted(arguments.seeds)}"
            )
        if sorted(arguments.arms) != sorted(PREREGISTERED_ARMS):
            raise SystemExit(
                "--confirmatory roda exatamente os braços pré-registrados "
                f"{sorted(PREREGISTERED_ARMS)}; recebido {sorted(arguments.arms)}"
            )
    if "slice" in arguments.arms and arguments.rank < arguments.tasks:
        raise SystemExit(
            f"o braço 'slice' requer rank >= tasks ({arguments.rank} < {arguments.tasks})"
        )

    arguments.output.mkdir(parents=True, exist_ok=True)
    jobs = [
        Job(
            seed=seed,
            gpu=arguments.gpus[index % len(arguments.gpus)],
            output=arguments.output / f"seed_{seed}",
        )
        for index, seed in enumerate(arguments.seeds)
    ]

    started = time.perf_counter()
    if not arguments.summarize_only:
        pending = list(jobs)
        running: list[tuple[Job, subprocess.Popen]] = []
        completed = 0
        # One concurrent job per GPU: each run needs ~2.4 GiB, but serializing
        # per card keeps the wall-clock numbers comparable across arms.
        while pending or running:
            while pending and len(running) < len(arguments.gpus):
                busy = {job.gpu for job, _ in running}
                candidate = next(
                    (job for job in pending if job.gpu not in busy), None
                )
                if candidate is None:
                    break
                pending.remove(candidate)
                running.append((candidate, _launch(candidate, arguments)))
                print(f"[launch] seed {candidate.seed} -> gpu {candidate.gpu}")
            time.sleep(5)
            for job, process in list(running):
                if process.poll() is None:
                    continue
                running.remove((job, process))
                completed += 1
                elapsed = time.perf_counter() - started
                status = "ok" if process.returncode == 0 else f"FAIL {process.returncode}"
                print(
                    f"[done] seed {job.seed} gpu {job.gpu} {status} "
                    f"({completed}/{len(jobs)}, {elapsed / 60:.1f} min)"
                )

    manifests = []
    missing = []
    for job in jobs:
        path = job.output / "manifest.json"
        if path.exists():
            manifests.append(json.loads(path.read_text(encoding="utf-8")))
        else:
            missing.append(job.seed)
    if not manifests:
        raise SystemExit("nenhuma seed produziu manifesto; veja os run.log")

    aggregate = _aggregate(manifests)
    elapsed = time.perf_counter() - started
    # The scope a run can claim depends on what it actually controlled, so it
    # is derived here instead of being a fixed string that silently outlives
    # the protocol it described.
    plasticity_target = (
        arguments.target_plasticity
        if arguments.target_plasticity is not None
        else arguments.learning_rate_scale
    )
    matched = plasticity_target is not None
    has_control = "lr_control" in arguments.arms
    if matched and has_control:
        claim_scope = (
            f"paired exploratory sweep; arms are matched on measured effective "
            f"plasticity (E={plasticity_target}) and a "
            f"reduced-learning-rate control is present, so a difference "
            f"between a mechanism and lr_control isolates HOW plasticity was "
            f"removed rather than HOW MUCH"
        )
    elif matched:
        claim_scope = (
            f"paired exploratory sweep; arms are matched on measured effective "
            f"plasticity (E={plasticity_target}) but NO "
            f"reduced-learning-rate control is present, so a difference is not "
            f"separable from a uniform learning-rate change"
        )
    else:
        claim_scope = (
            "paired exploratory sweep; arms are NOT matched on effective "
            "plasticity and no reduced-learning-rate control is present, so a "
            "difference is not attributable to the mechanism alone"
        )
    report = {
        "status": (
            "confirmatory_multi_seed"
            if arguments.confirmatory
            else "exploratory_multi_seed"
        ),
        "protocol": (
            "goals/protocol_lora_confirmation.md"
            if arguments.confirmatory
            else None
        ),
        "claim_scope": claim_scope,
        "target_plasticity": arguments.target_plasticity,
        "learning_rate_scale": arguments.learning_rate_scale,
        "alpha": arguments.alpha,
        "model": arguments.model,
        "seeds": arguments.seeds,
        "completed_seeds": [
            job.seed for job in jobs if (job.output / "manifest.json").exists()
        ],
        "missing_seeds": missing,
        "tasks": arguments.tasks,
        "arms": arguments.arms,
        "gpus": arguments.gpus,
        "orchestrator_wall_clock_seconds": elapsed,
        "plasticity_gate": _plasticity_gate(
            aggregate["per_arm"],
            list(arguments.arms),
            exempt=tuple(arguments.gate_exempt),
            exempt_reason=arguments.gate_exempt_reason,
        ),
        "gate_exempt": {
            "arms": list(arguments.gate_exempt),
            "reason": arguments.gate_exempt_reason,
        },
        **aggregate,
    }
    (arguments.output / "sweep.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    table = _format_table(aggregate["per_arm"], arguments.arms)
    (arguments.output / "summary.md").write_text(table + "\n", encoding="utf-8")
    print()
    print(table)
    gate = report["plasticity_gate"]
    failed = 0
    exempted = 0
    for arm, check in gate.items():
        if check.get("exempt"):
            exempted += 1
            print(
                f"\nGATE ISENTO: {arm} E_sup={check['surface_plasticity']:.4f} "
                f"vs lr_control {check['control_surface_plasticity']:.4f} "
                f"(|d|={check['abs_difference']:.4f}) - pareado por capacidade, "
                f"nao por E: {check['exempt_reason']}"
            )
        elif not check["passed"]:
            failed += 1
            print(
                f"\nGATE FALHOU: {arm} E_sup={check['surface_plasticity']:.4f} "
                f"vs lr_control {check['control_surface_plasticity']:.4f} "
                f"(|d|={check['abs_difference']:.4f} >= {check['tolerance']})"
            )
    if gate:
        suffix = f", {exempted} isento(s) por capacidade" if exempted else ""
        print(
            "\ngate de plasticidade: "
            f"{'OK' if failed == 0 else f'FALHOU em {failed} braco(s)'}{suffix}"
        )
    if missing:
        print(f"\nseeds sem manifesto: {missing}")
    print(f"\nwall-clock do orquestrador: {elapsed / 60:.1f} min")


if __name__ == "__main__":
    main()
