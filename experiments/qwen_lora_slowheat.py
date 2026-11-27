"""Smoke benchmark: three SlowHeat-in-LoRA mechanisms on Qwen2.5-0.5B.

Protocol
--------
Class-incremental Split-CLINC150, first ``--tasks`` official domains, one seed,
one GPU. Every arm shares the identical data stream, tokenization, optimizer
family, learning rate, epoch count and evaluation code; only the LoRA masking
mechanism changes. The classification head stays trainable and unmasked in
every arm, including the baselines, because a randomly-initialized head must
stay plastic or a Class-IL run cannot learn any label at all.

Reported per arm
----------------
final_average_accuracy, average_forgetting, backward_transfer (shared metric
code in ``dual_heater.metrics``), wall-clock seconds, total training tokens
(padding excluded), and peak memory (CUDA allocator).

Status: EXPLORATORY. One seed cannot support an inferential claim. The numbers
are a feasibility and cost measurement, not evidence that any arm is better.

Run:
    HF_HOME=.hf-cache CUDA_VISIBLE_DEVICES=0 .venv/bin/python \\
        experiments/qwen_lora_slowheat.py --output results/qwen_lora_slowheat
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from dual_heater.lora_slowheat import (
    MERGE_METHODS,
    LoRASlowHeatConfig,
    QwenLoRASlowHeat,
    attach_surface_plasticity,
    build_lora_slowheat,
)
from dual_heater.metrics import compute_cl_metrics
from dual_heater.optim import SlowHeatAdamW
from experiments.peak_memory import PeakMemoryTracker
from experiments.split_clinc150 import (
    CLINC150Task,
    SplitCLINC150Config,
    load_clinc150_tasks,
)

ARMS: tuple[str, ...] = (
    "vanilla", "exact", "rank", "leak", "slice", "lr_control",
    # Decomposes `exact` into LoRA-FA (frozen A) and SlowHeat (masked B).
    # See FROZEN_A_METHODS in dual_heater.lora_slowheat.
    "frozen_a_control",
    # Caminho B: heat applied at consolidation, not during training.
    # See MERGE_METHODS in dual_heater.lora_slowheat.
    "merge_full", "merge_uniform", "merge_heat", "merge_random",
    "merge_magnitude",
)

#: Seeds frozen for the plasticity-matched protocol
#: (goals/protocol_plasticity_matched.md, P2).
#:
#: Disjoint from every band already spent on the project, verified by
#: tests/test_plasticity_matched_seeds.py.
PLASTICITY_MATCHED_SEEDS: tuple[int, ...] = (
    6_000_003,
    6_025_019,
    6_050_029,
    6_075_041,
    6_100_057,
    6_125_069,
    6_150_077,
    6_175_091,
    6_200_107,
    6_225_119,
)

#: Seeds frozen for the `exact` decomposition
#: (goals/protocol_exact_decomposition.md, D4).
#:
#: Disjoint from the 243 seeds already reserved across the project, verified
#: mechanically against every artefact in results/ and by
#: tests/test_frozen_a_control.py.
EXACT_DECOMPOSITION_SEEDS: tuple[int, ...] = (
    5_000_003,
    5_025_016,
    5_050_029,
    5_075_042,
    5_100_055,
    5_125_068,
    5_150_081,
    5_175_094,
    5_200_107,
    5_225_120,
)


@dataclass(frozen=True)
class RunConfig:
    model_name: str = "Qwen/Qwen2.5-0.5B"
    seed: int = 0
    tasks: int = 2
    train_per_class: int = 20
    eval_per_class: int = 10
    max_length: int = 48
    batch_size: int = 8
    epochs_per_task: int = 2
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    rank: int = 8
    alpha: float = 16.0
    slow_strength: float = 3.0
    plasticity_budget: float = 0.5
    hard: bool = False
    leak_combination: str = "min"
    #: When set, each arm's knob is solved so measured plasticity equals this
    #: value at every task boundary, making arms cost-matched in retained
    #: plasticity instead of in nominal protection strength.
    target_plasticity: float | None = None
    #: Explicit uniform learning-rate scale for the ``lr_control`` arm.
    #:
    #: ``target_plasticity`` only reaches ``lr_control`` because masked arms
    #: solve their knob to the same number. A protocol whose treatment arm
    #: removes plasticity by FREEZING has no masked arm, so the falsifier needs
    #: its own scale or it silently runs untreated at lr x 1.0.
    learning_rate_scale: float | None = None
    device: str = "cuda:0"
    #: Base-model weight dtype. "fp32" is the Lab default; "fp16" is only for
    #: hosts that cannot hold the model in fp32 (7B on T4). Trainable params
    #: (LoRA, head) always stay fp32.
    dtype: str = "fp32"
    #: Static loss scale (fp16 only). The heat factor is scale-invariant
    #: (budget top-k + division by the max), so a constant scale changes no
    #: mask; gradients are unscaled before clipping and the optimizer step.
    loss_scale: float = 1.0
    #: Shard the base model over every visible GPU (device_map="auto").
    shard: bool = False

    def validate(self) -> None:
        if self.tasks < 2:
            raise ValueError("o benchmark requer ao menos 2 tarefas")
        if self.rank < self.tasks:
            raise ValueError("rank deve ser >= tasks para o braço 'slice'")
        for name in ("train_per_class", "eval_per_class", "batch_size", "epochs_per_task"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} deve ser positivo")


def _subsample(split, *, per_class: int, generator: torch.Generator):
    """Take up to ``per_class`` examples per label, deterministically."""

    selected: list[Tensor] = []
    for label in sorted(set(split.labels.tolist())):
        indices = torch.nonzero(split.labels == label, as_tuple=False).flatten()
        permutation = torch.randperm(len(indices), generator=generator)
        selected.append(indices[permutation[:per_class]])
    chosen = torch.cat(selected)
    order = torch.randperm(len(chosen), generator=generator)
    return split.select(chosen[order])


def _trimmed_batch(split, indices: Tensor, device: str) -> dict[str, Tensor]:
    attention = split.attention_mask[indices]
    width = max(1, int(attention.sum(dim=1).max().item()))
    return {
        "input_ids": split.input_ids[indices][:, :width].to(device),
        "attention_mask": attention[:, :width].to(device),
        "labels": split.labels[indices].to(device),
    }


def _seen_classes(tasks: list[CLINC150Task], stage: int) -> list[int]:
    return [label for task in tasks[: stage + 1] for label in task.classes]


@torch.no_grad()
def _evaluate(
    model,
    instrumentation: QwenLoRASlowHeat,
    split,
    *,
    seen: list[int],
    batch_size: int,
    device: str,
) -> float:
    """Class-IL accuracy: logits are restricted to classes seen so far."""

    was_training = model.training
    model.eval()
    instrumentation.eval()
    correct = 0
    total = 0
    unseen_fill = torch.finfo(torch.float32).min
    for start in range(0, len(split.labels), batch_size):
        indices = torch.arange(start, min(start + batch_size, len(split.labels)))
        batch = _trimmed_batch(split, indices, device)
        labels = batch.pop("labels")
        with instrumentation.validity(batch["attention_mask"]):
            logits = model(**batch).logits.float()
        mask = torch.ones(logits.shape[-1], dtype=torch.bool, device=logits.device)
        mask[seen] = False
        predicted = logits.masked_fill(mask, unseen_fill).argmax(-1)
        correct += int((predicted == labels).sum())
        total += len(labels)
    if was_training:
        model.train()
        instrumentation.train()
    return correct / total if total else 0.0


def _build_model(config: RunConfig, num_labels: int, method: str):
    from transformers import AutoConfig, AutoModelForSequenceClassification

    dtype = {"fp32": torch.float32, "fp16": torch.float16}[config.dtype]
    model_config = AutoConfig.from_pretrained(config.model_name)
    model_config.num_labels = num_labels
    # Pascal cards have no native bf16 and Qwen's published config declares it.
    # Loading fp32 also keeps SlowHeatAdamW off the GradScaler path, which the
    # masked pointwise step explicitly rejects.
    model_config.torch_dtype = dtype
    torch.manual_seed(config.seed)
    extra: dict[str, Any] = {}
    if config.shard:
        # Balanced split with headroom: an unbounded "auto" map fills card 0
        # and offloads the rest, which then OOMs when moved in at forward.
        extra["device_map"] = "balanced"
        extra["max_memory"] = {
            index: int(torch.cuda.get_device_properties(index).total_memory * 0.7)
            for index in range(torch.cuda.device_count())
        }
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        config=model_config,
        dtype=dtype,
        **extra,
    )
    lora_config = LoRASlowHeatConfig(
        method=method,  # type: ignore[arg-type]
        rank=config.rank,
        alpha=config.alpha,
        slow_strength=config.slow_strength,
        plasticity_budget=config.plasticity_budget,
        hard=config.hard,
        leak_combination=config.leak_combination,  # type: ignore[arg-type]
        task_count=config.tasks,
    )
    wrapped, instrumentation = build_lora_slowheat(model, lora_config)
    if dtype != torch.float32:
        upcast_trainable(wrapped)
    return wrapped, instrumentation


def upcast_trainable(model: torch.nn.Module) -> None:
    """Keep every trainable parameter in fp32 over a reduced-precision base.

    LoRA factors already cast their input (PEFT). A plain trainable Linear,
    such as the classification head copy in ``modules_to_save``, does not, so
    it gets a pre-hook that casts its input to its own weight dtype.
    """

    for module in model.modules():
        own = list(module.parameters(recurse=False))
        if not own or not any(p.requires_grad for p in own):
            continue
        for parameter in own:
            if parameter.requires_grad:
                parameter.data = parameter.data.float()
        if isinstance(module, torch.nn.Linear) and not hasattr(module, "_dh_cast"):
            def cast(mod, args):
                return (args[0].to(mod.weight.dtype), *args[1:])

            module.register_forward_pre_hook(cast)
            module._dh_cast = True


def resolve_effective_lr(method: str, config: RunConfig) -> float:
    """Learning rate the ``method`` arm actually trains at.

    Only ``lr_control`` is ever scaled: it is the falsifier that removes the
    same MEAN plasticity as the treatment arm, but uniformly through the
    learning rate instead of selectively. Scaling any other arm would remove
    the contrast rather than pair it.

    ``learning_rate_scale`` takes precedence over ``target_plasticity`` because
    a protocol whose treatment arm freezes parameters has no masked arm whose
    knob ``target_plasticity`` could solve.
    """

    if method != "lr_control":
        return config.learning_rate
    if config.learning_rate_scale is not None:
        return config.learning_rate * config.learning_rate_scale
    if config.target_plasticity is not None:
        return config.learning_rate * config.target_plasticity
    return config.learning_rate


def plasticity_record(
    *,
    masked_mean: float,
    masked_parameters: int,
    effective_lr: float,
    learning_rate: float,
) -> dict[str, Any]:
    """The three fields :func:`surface_plasticity` needs, for the manifest.

    A pure seam so the wiring is testable without a GPU: without these fields
    a reader cannot recompute an arm's plasticity offline, which is exactly how
    an arm sitting at 0.532 was reported as 0.850.
    """

    if learning_rate <= 0.0:
        raise ValueError("learning_rate deve ser > 0")
    return {
        "masked_mean": masked_mean,
        "masked_parameters": masked_parameters,
        "learning_rate_scale": effective_lr / learning_rate,
    }


def run_arm(
    method: str,
    tasks: list[CLINC150Task],
    config: RunConfig,
    *,
    pad_token_id: int,
) -> dict[str, Any]:
    torch.manual_seed(config.seed)
    device = config.device
    if device.startswith("cuda"):
        # CUDA initializes lazily; the allocator stats API rejects the device
        # until the context exists.
        torch.cuda.init()
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model, instrumentation = _build_model(config, 150, method)
    model.config.pad_token_id = pad_token_id
    if hasattr(model, "base_model"):
        model.base_model.model.config.pad_token_id = pad_token_id
    if not config.shard:
        model.to(device)
    else:
        device = str(model.get_input_embeddings().weight.device)
    instrumentation.to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable)

    tracker = PeakMemoryTracker(device).start()
    started = time.perf_counter()

    # The lr_control arm removes plasticity uniformly through the learning
    # rate instead of selectively through a mask. Scaling lr by the same
    # target E makes it the cost-matched falsifier for every masked arm.
    effective_lr = resolve_effective_lr(method, config)

    optimizer = SlowHeatAdamW(
        trainable,
        lr=effective_lr,
        weight_decay=config.weight_decay,
    )
    instrumentation.register_plasticity_masks(optimizer)
    calibration: list[dict[str, float]] = []
    merges: list[dict[str, float]] = []

    matrix = np.full((len(tasks), len(tasks)), np.nan)
    train_tokens = 0
    steps = 0
    per_stage: list[dict[str, Any]] = []

    for stage, task in enumerate(tasks):
        instrumentation.begin_task(stage)
        model.train()
        instrumentation.train()
        split = task.train
        generator = torch.Generator().manual_seed(config.seed * 1000 + stage)

        for _ in range(config.epochs_per_task):
            order = torch.randperm(len(split.labels), generator=generator)
            for start in range(0, len(order), config.batch_size):
                indices = order[start : start + config.batch_size]
                batch = _trimmed_batch(split, indices, device)
                train_tokens += int(batch["attention_mask"].sum())
                with instrumentation.validity(batch["attention_mask"]):
                    loss = model(**batch).loss
                (loss * config.loss_scale).backward()
                if config.loss_scale != 1.0:
                    for parameter in trainable:
                        if parameter.grad is not None:
                            parameter.grad.div_(config.loss_scale)
                torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                steps += 1

        # merge_* arms: fold the finished adapter into the frozen bank BEFORE
        # consolidating, so the factor only sees the previous tasks' heat.
        if method in MERGE_METHODS:
            merged = instrumentation.merge_and_reset(optimizer)
            merges.append({"stage": float(stage), **merged})
        # Consolidation happens at the task boundary, before evaluation, so the
        # protection an arm carries into the next task is the one measured here.
        instrumentation.consolidate()
        # Solve the knob so measured plasticity hits the declared target. This
        # happens AFTER consolidation (the mask exists) and BEFORE evaluation,
        # and never looks at accuracy.
        if config.target_plasticity is not None:
            solved = instrumentation.calibrate_to_target_plasticity(
                config.target_plasticity
            )
            calibration.append({"stage": float(stage), **solved})
        stage_diagnostics = instrumentation.diagnostics()
        stage_memory = tracker.snapshot()
        per_stage.append(
            {
                "stage": stage,
                "domain": task.domain,
                "effective_plasticity": stage_diagnostics["effective_plasticity"],
                "protected_unit_fraction": stage_diagnostics["protected_unit_fraction"],
                "leak_collapse_fraction": stage_diagnostics["leak_collapse_fraction"],
                "frozen_rank_dims": stage_diagnostics["frozen_rank_dims"],
                # Cumulative peak up to the end of this stage: the tracker is
                # monotonic, so a per-stage increase is what this reveals.
                "cumulative_peak_memory_mib": (
                    float(stage_memory["peak_memory_bytes"]) / 2**20
                ),
                "elapsed_seconds": time.perf_counter() - started,
            }
        )

        seen = _seen_classes(tasks, stage)
        for evaluated in range(stage + 1):
            matrix[stage, evaluated] = _evaluate(
                model,
                instrumentation,
                tasks[evaluated].validation,
                seen=seen,
                batch_size=config.batch_size,
                device=device,
            )

    elapsed = time.perf_counter() - started
    memory = tracker.stop()
    metrics = compute_cl_metrics(matrix)
    masked_mean, masked_parameters = instrumentation.mask_coverage()
    instrumentation.remove_hooks()

    result = {
        "method": method,
        "final_average_accuracy": metrics.final_average_accuracy,
        "average_forgetting": metrics.average_forgetting,
        "backward_transfer": metrics.backward_transfer,
        "per_task_forgetting": list(metrics.per_task_forgetting),
        "accuracy_matrix": [
            [None if np.isnan(value) else float(value) for value in row]
            for row in matrix
        ],
        "wall_clock_seconds": elapsed,
        "train_tokens": train_tokens,
        "optimizer_steps": steps,
        "tokens_per_second": train_tokens / elapsed if elapsed else None,
        "peak_memory_bytes": memory["peak_memory_bytes"],
        "peak_memory_mib": float(memory["peak_memory_bytes"]) / 2**20,
        "peak_memory_backend": memory["peak_memory_backend"],
        "peak_cuda_reserved_mib": (
            float(memory["peak_cuda_reserved_bytes"]) / 2**20
            if memory["peak_cuda_reserved_bytes"] is not None
            else None
        ),
        "trainable_parameters": trainable_count,
        "effective_learning_rate": effective_lr,
        # The three fields surface_plasticity() needs, so the pairing of a run
        # can be verified offline from the manifest alone.
        **plasticity_record(
            masked_mean=masked_mean,
            masked_parameters=masked_parameters,
            effective_lr=effective_lr,
            learning_rate=config.learning_rate,
        ),
        "target_plasticity": config.target_plasticity,
        "calibration": calibration,
        "merges": merges,
        # Mean retained fraction over the boundaries where a factor existed
        # (stage >= 1); the pairing quantity of the merge_* arms.
        "merge_retained_mean": (
            float(np.mean([m["merge_retained"] for m in merges[1:]]))
            if len(merges) > 1
            else None
        ),
        "dtype": config.dtype,
        "loss_scale": config.loss_scale,
        "stages": per_stage,
    }

    del model, optimizer, instrumentation
    # Arms run back to back in one process; without a collection the previous
    # arm's model can still be alive when the next one is loaded.
    import gc

    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return result


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _format_table(results: list[dict[str, Any]]) -> str:
    header = (
        "| arm | FAA | forgetting | BWT | seconds | tokens | tok/s | "
        "peak MiB | trainable |"
    )
    separator = "|---|---|---|---|---|---|---|---|---|"
    rows = [
        "| {method} | {faa:.4f} | {forget:+.4f} | {bwt:+.4f} | {sec:.1f} | "
        "{tok:,} | {tps:.0f} | {mem:.1f} | {par:,} |".format(
            method=item["method"],
            faa=item["final_average_accuracy"],
            forget=item["average_forgetting"],
            bwt=item["backward_transfer"],
            sec=item["wall_clock_seconds"],
            tok=item["train_tokens"],
            tps=item["tokens_per_second"] or 0.0,
            mem=item["peak_memory_mib"],
            par=item["trainable_parameters"],
        )
        for item in results
    ]
    return "\n".join([header, separator, *rows])


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser.

    Extracted from ``main`` so tests can assert on the declared arguments
    without executing a run.
    """

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--model",
        default=RunConfig.model_name,
        help=(
            "Base model. model_name was a RunConfig field with no CLI "
            "wiring, so every scale-up run silently retrained the 0.5B "
            "default while the operator believed it was larger. Keep "
            "the flag explicit and check the manifest."
        ),
    )
    parser.add_argument("--train-per-class", type=int, default=20)
    parser.add_argument("--eval-per-class", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs-per-task", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=48)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument(
        "--alpha",
        type=float,
        default=16.0,
        help=(
            "LoRA alpha. Adapter scaling is alpha/r, so comparing two ranks "
            "requires alpha to track the rank (e.g. r=32 with alpha=32) or the "
            "comparison silently varies effective scale as well as capacity."
        ),
    )
    parser.add_argument("--slow-strength", type=float, default=3.0)
    parser.add_argument("--plasticity-budget", type=float, default=0.5)
    parser.add_argument("--hard", action="store_true")
    parser.add_argument(
        "--target-plasticity",
        type=float,
        default=None,
        help="Solve each arm's knob so measured plasticity equals this value.",
    )
    parser.add_argument(
        "--learning-rate-scale",
        type=float,
        default=None,
        help=(
            "Uniform learning-rate scale for the lr_control arm, overriding "
            "--target-plasticity. Required when the treatment arm removes "
            "plasticity by freezing parameters rather than by masking them, "
            "because no mask knob then exists for --target-plasticity to solve."
        ),
    )
    parser.add_argument("--leak-combination", default="min", choices=["min", "weighted"])
    parser.add_argument("--dtype", default="fp32", choices=["fp32", "fp16"])
    parser.add_argument("--loss-scale", type=float, default=1.0)
    parser.add_argument("--shard", action="store_true")
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    return parser


def build_run_config(arguments: argparse.Namespace) -> RunConfig:
    """Build the :class:`RunConfig` the run executes from parsed CLI arguments.

    Extracted from ``main`` so a test can assert the last hop: a flag that
    parses correctly but is never copied into the config leaves every arm at
    the default, which for ``lr_control`` means the falsifier runs UNTREATED
    while the manifest still looks entirely normal.
    """

    return RunConfig(
        seed=arguments.seed,
        tasks=arguments.tasks,
        train_per_class=arguments.train_per_class,
        eval_per_class=arguments.eval_per_class,
        max_length=arguments.max_length,
        batch_size=arguments.batch_size,
        epochs_per_task=arguments.epochs_per_task,
        rank=arguments.rank,
        alpha=arguments.alpha,
        slow_strength=arguments.slow_strength,
        plasticity_budget=arguments.plasticity_budget,
        hard=arguments.hard,
        leak_combination=arguments.leak_combination,
        target_plasticity=arguments.target_plasticity,
        learning_rate_scale=arguments.learning_rate_scale,
        model_name=arguments.model,
        device=arguments.device,
        dtype=arguments.dtype,
        loss_scale=arguments.loss_scale,
        shard=arguments.shard,
    )


def main() -> None:
    parser = build_parser()
    arguments = parser.parse_args()

    config = build_run_config(arguments)
    config.validate()

    data_config = SplitCLINC150Config(
        seed=config.seed,
        model_name=config.model_name,
        max_length=config.max_length,
    )
    tasks, data_metadata = load_clinc150_tasks(data_config, include_test=False)
    tasks = tasks[: config.tasks]

    generator = torch.Generator().manual_seed(config.seed)
    tasks = [
        CLINC150Task(
            domain=task.domain,
            classes=task.classes,
            train=_subsample(
                task.train, per_class=config.train_per_class, generator=generator
            ),
            validation=_subsample(
                task.validation, per_class=config.eval_per_class, generator=generator
            ),
            test=None,
        )
        for task in tasks
    ]

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        # Llama ships no pad token; padding positions are masked anyway.
        pad_token_id = tokenizer.unk_token_id if tokenizer.unk_token_id is not None else tokenizer.eos_token_id

    results = [
        run_arm(method, tasks, config, pad_token_id=pad_token_id)
        for method in arguments.arms
    ]
    # Surface plasticity is only defined relative to a reference arm, so it is
    # attached here (where every arm is known) rather than inside run_arm.
    if any(row["method"] == "vanilla" for row in results):
        attach_surface_plasticity(results, reference_arm="vanilla")

    manifest = {
        "status": "exploratory_single_seed",
        "claim_scope": (
            "feasibility and cost measurement; one seed supports no inferential "
            "comparison between arms"
        ),
        "config": asdict(config),
        "arms": list(arguments.arms),
        "task_domains": [task.domain for task in tasks],
        "train_examples_per_task": [len(task.train.labels) for task in tasks],
        "eval_examples_per_task": [len(task.validation.labels) for task in tasks],
        "data": data_metadata,
        "git_commit": _git_commit(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_device": (
                torch.cuda.get_device_name(config.device)
                if config.device.startswith("cuda")
                else None
            ),
            "cuda_device_count": (
                torch.cuda.device_count() if torch.cuda.is_available() else 0
            ),
        },
        "results": results,
    }

    arguments.output.mkdir(parents=True, exist_ok=True)
    (arguments.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    table = _format_table(results)
    (arguments.output / "summary.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
