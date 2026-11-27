"""Three SlowHeat-in-LoRA mechanisms, plus the two reference arms.

Motivation
----------
``DualHeatLoRALinear`` protects the adapter output but cannot protect an output
independently, because ``lora_A`` is shared across every output row. The BERT
helper ``build_exact_slowheat_lora`` fixes that by freezing ``A`` entirely,
which costs all input-subspace plasticity. The mechanisms here explore the
space between those two points.

Every mechanism keeps PEFT as the authority for the adapter forward: the
instrumentation only attaches forward hooks and reads ``lora_A`` / ``lora_B``
weights. No LoRA forward is reimplemented, so adapter dropout, dtype casting,
disabled adapters and merged adapters keep PEFT semantics.

Mechanisms
----------
``rank``
    The protected unit is a bottleneck direction ``z_j = (A x)_j``, the LoRA's
    own functional unit. Importance is ``|z_j * dL/dz_j|`` over ``r`` units.
    Protecting ``j`` masks row ``j`` of ``A`` (producer) and column ``j`` of
    ``B`` (consumer), so the whole term ``B[:, j] z_j`` is frozen under a hard
    mask. The protection is exact per component, not per output.

``leak``
    The protected unit is the module output ``i``, and ``A`` stays trainable.
    A row ``j`` of ``A`` is only as plastic as the most-protected output it can
    reach through ``B``, which closes the leak that ``DualHeatLoRALinear``
    leaves open. ``min`` combination with ``tau = 0`` gives exact per-output
    protection; ``weighted`` trades exactness for retained plasticity.

``slice``
    The rank is partitioned across task boundaries. Dimensions owned by a past
    task are hard-frozen in both factors, which is exact for the previous
    tasks' contributions, at a fixed total rank (no adapter growth).

Reference arms
--------------
``vanilla``
    Plain LoRA, no tracker and no mask.

``exact``
    Solution A: ``A`` frozen, rows of ``B`` masked by an output-space tracker.
    This mirrors ``dual_heater.bert.build_exact_slowheat_lora`` on a Qwen host.

``random_fixed``
    The selection control of ``exact`` (Fase 3c). Same ``A`` freeze, same
    tracker, same budget and strength. After every consolidation the heat
    values of each module are sorted and handed to the rows of ONE random
    order, drawn once per run from ``random_seed`` and the module index: the
    i-th hottest value always lands on row ``order[i]``. The multiset of mask
    factors per module is unchanged, so the arm removes exactly the plasticity
    its own importance would have removed, but on rows chosen at random and
    kept across boundaries (nested if the protected count grows). This is the
    soft-mask analogue of F16's ``hard_random_fixed``.

Heat at consolidation (``merge_*`` arms, caminho B)
--------------------------------------------------
Every ``merge_*`` arm trains a FULL LoRA (``A`` and ``B`` trainable, no
training-time mask) on each task. At the task boundary the finished adapter's
delta ``Delta_m = scaling * B_m A_m`` is folded into a frozen low-rank bank
with each OUTPUT ROW ``i`` scaled by a factor ``f_i in [0, 1]``, and a fresh
adapter (Kaiming ``A``, zero ``B``, empty Adam state) starts the next task.
Row scaling keeps the bank low rank: ``diag(f) B A`` is stored as
``(A, diag(f) B)``, so the bank is exact in any base dtype (no rounding of a
small delta into fp16 weights).

``merge_full``     ``f = 1``: the structural reference (adapter per task).
``merge_uniform``  ``f = E`` on every row: the plasticity-matched falsifier
                   (retains the same mean fraction of the delta).
``merge_heat``     ``f = 1 / (1 + beta * slow_heat)`` with the SAME tracker,
                   budget and consolidation as ``exact``; ``slow_heat`` only
                   holds the importance of the tasks BEFORE the one being
                   merged, so the factor protects old tasks' hot rows.
``merge_random``   ``merge_heat``'s factors moved onto one fixed random row
                   order per module (the ``random_fixed`` construction).
``merge_magnitude`` hard row trim by the finished delta's own row norm: each
                   module keeps its ``round(E * rows)`` output rows with the
                   largest ``||Delta_i||`` and drops the rest. The row-level
                   analogue of TIES/MagMax trimming; uses no heat.

The only thing that changes between ``exact`` and ``merge_heat`` is WHERE the
same factor acts: on the optimizer step of ``B`` with ``A`` frozen (inside
the rank bottleneck, during training) versus on the finished delta, row by
row in weight space, after training.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn

from .optim import PlasticityMaskBinding
from .transformer import SlowHeatFFNTracker

LoRAMethod = Literal[
    "vanilla", "exact", "rank", "leak", "slice", "lr_control", "frozen_a_control",
    "random_fixed", "merge_full", "merge_uniform", "merge_heat", "merge_random", "merge_magnitude",
]
LeakCombination = Literal["min", "weighted"]

#: Mechanisms that build a per-unit importance tracker.
TRACKED_METHODS: frozenset[str] = frozenset(
    {"exact", "rank", "leak", "random_fixed", "merge_heat", "merge_random"}
)

#: Arms that consolidate each task's adapter into a frozen low-rank bank.
MERGE_METHODS: frozenset[str] = frozenset(
    {"merge_full", "merge_uniform", "merge_heat", "merge_random", "merge_magnitude"}
)

#: Arms whose heat values are moved onto a fixed random row order.
RANDOM_ROW_METHODS: frozenset[str] = frozenset({"random_fixed", "merge_random"})

#: Mechanisms whose tracker lives in the rank bottleneck instead of the output.
RANK_SPACE_METHODS: frozenset[str] = frozenset({"rank"})

#: Arms that register no mask at all. ``lr_control`` is the falsifier: it
#: removes the SAME amount of plasticity as a matched mechanism, but spread
#: uniformly via the learning rate instead of selectively via a mask. A
#: mechanism that cannot beat it is doing nothing a scalar could not do.
UNMASKED_METHODS: frozenset[str] = frozenset(
    {"vanilla", "lr_control", "frozen_a_control"}
) | MERGE_METHODS

#: Arms that freeze the shared down-projection ``A``.
#:
#: Freezing ``A`` is LoRA-FA (arXiv 2308.03303), a published technique, later
#: reused by LoRA-Null (arXiv 2503.02659) with our own knowledge-preservation
#: motivation. ``exact`` freezes ``A`` AND masks rows of ``B``, so the contrast
#: ``exact - lr_control`` confounds the two. ``frozen_a_control`` freezes ``A``
#: and stops there, which decomposes the effect:
#:
#:     frozen_a_control - vanilla  ->  LoRA-FA alone
#:     exact - frozen_a_control    ->  SlowHeat given LoRA-FA
#:
#: Only the second is ours to claim.
FROZEN_A_METHODS: frozenset[str] = frozenset({"exact", "frozen_a_control", "random_fixed"})

#: Fraction of the reference arm's trainable surface that survives freezing
#: ``A`` at ``r = 16``: 4_214_016 / 6_769_920. It is the learning-rate scale
#: that makes ``lr_control`` plasticity-matched to ``frozen_a_control``.
#:
#: Derived from the two parameter counts measured in every confirmatory
#: manifest, with no accuracy consulted.
FROZEN_A_LR_SCALE: float = 4_214_016 / 6_769_920


def surface_plasticity(
    *,
    masked_mean: float,
    masked_parameters: int,
    trainable_parameters: int,
    reference_parameters: int,
    lr_scale: float = 1.0,
) -> float:
    """Mean update factor over the REFERENCE arm's trainable surface.

    :meth:`QwenLoRASlowHeat.effective_plasticity` averages the mask over the
    parameters that carry a mask binding. Parameters an arm FREEZES carry no
    binding and have an update factor of exactly zero, so that average cannot
    see them: ``exact`` reported 0.85 while its mean factor over the reference
    surface was 0.532.

    This function measures the quantity a pairing protocol must control:

    .. code-block:: text

        E_surface = lr_scale * (masked_mean * masked + 1.0 * unmasked) / reference

    where ``unmasked = trainable - masked`` are trainable-but-unmasked
    parameters (the classification head) and the ``reference - trainable``
    frozen parameters contribute exactly zero.

    ``E_surface <= E_bindings`` always, with equality iff nothing outside the
    bindings was frozen or rescaled.
    """

    if reference_parameters <= 0:
        raise ValueError("reference_parameters deve ser > 0")
    if trainable_parameters < 0 or trainable_parameters > reference_parameters:
        raise ValueError(
            "trainable_parameters deve estar em [0, reference_parameters]"
        )
    if masked_parameters < 0 or masked_parameters > trainable_parameters:
        raise ValueError("masked_parameters deve estar em [0, trainable_parameters]")
    if not 0.0 <= masked_mean <= 1.0:
        raise ValueError("masked_mean deve estar em [0, 1]")
    if not 0.0 <= lr_scale <= 1.0:
        raise ValueError("lr_scale deve estar em [0, 1]")

    unmasked = trainable_parameters - masked_parameters
    total = masked_mean * masked_parameters + unmasked
    return lr_scale * total / reference_parameters


def attach_surface_plasticity(
    results: list[dict[str, Any]],
    *,
    reference_arm: str = "vanilla",
) -> None:
    """Add ``surface_plasticity`` to each arm's result dict, in place.

    The reference arm defines the surface every other arm is measured against,
    so it must be present. Falling back to another arm would silently change
    the denominator and reintroduce exactly the defect this measures.
    """

    reference = next(
        (row for row in results if row.get("method") == reference_arm), None
    )
    if reference is None:
        raise ValueError(
            f"braço de referência '{reference_arm}' ausente: a plasticidade de "
            "superfície não é definível sem ele"
        )
    denominator = int(reference["trainable_parameters"])
    for row in results:
        row["surface_plasticity"] = surface_plasticity(
            masked_mean=float(row.get("masked_mean", 1.0)),
            masked_parameters=int(row.get("masked_parameters", 0)),
            trainable_parameters=int(row["trainable_parameters"]),
            reference_parameters=denominator,
            lr_scale=float(row.get("learning_rate_scale", 1.0)),
        )


@dataclass(frozen=True)
class LoRASlowHeatConfig:
    """Configuration shared by every adapted module."""

    method: LoRAMethod = "rank"
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.0
    slow_strength: float = 3.0
    #: Fraction of units guaranteed to stay plastic after consolidation.
    plasticity_budget: float = 0.5
    importance_decay: float = 0.99
    importance_eps: float = 1e-8
    #: Hard masks are exactly 0/1; soft masks use 1/(1 + beta * heat).
    hard: bool = False
    leak_tau: float = 0.0
    leak_combination: LeakCombination = "min"
    target_modules: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
    #: Number of task boundaries the ``slice`` schedule must cover.
    task_count: int = 2
    consolidation_strategy: Literal["max", "mean", "sum"] = "max"
    adapter_name: str = "default"
    #: ``random_fixed`` only: seeds the per-module row order, drawn once per run.
    random_seed: int = 0

    def __post_init__(self) -> None:
        if self.method not in {
            "vanilla", "exact", "rank", "leak", "slice", "lr_control",
            "frozen_a_control", "random_fixed", *MERGE_METHODS,
        }:
            raise ValueError(
                "method deve ser 'vanilla', 'exact', 'rank', 'leak', 'slice', "
                "'lr_control', 'frozen_a_control', 'random_fixed' ou merge_*"
            )
        if (
            not isinstance(self.random_seed, int)
            or isinstance(self.random_seed, bool)
            or self.random_seed < 0
        ):
            raise ValueError("random_seed deve ser um inteiro >= 0")
        for name in ("rank", "task_count"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} deve ser um inteiro positivo")
        floats = {
            "alpha": self.alpha,
            "dropout": self.dropout,
            "slow_strength": self.slow_strength,
            "plasticity_budget": self.plasticity_budget,
            "importance_decay": self.importance_decay,
            "importance_eps": self.importance_eps,
            "leak_tau": self.leak_tau,
        }
        if not all(math.isfinite(value) for value in floats.values()):
            raise ValueError("hiperparâmetros LoRA SlowHeat devem ser finitos")
        if self.alpha <= 0.0:
            raise ValueError("alpha deve ser > 0")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout deve estar em [0, 1)")
        if self.slow_strength < 0.0:
            raise ValueError("slow_strength deve ser >= 0")
        if not 0.0 <= self.plasticity_budget <= 1.0:
            raise ValueError("plasticity_budget deve estar em [0, 1]")
        if not 0.0 <= self.importance_decay < 1.0:
            raise ValueError("importance_decay deve estar em [0, 1)")
        if self.importance_eps <= 0.0:
            raise ValueError("importance_eps deve ser > 0")
        if self.leak_tau < 0.0:
            raise ValueError("leak_tau deve ser >= 0")
        if self.leak_combination not in {"min", "weighted"}:
            raise ValueError("leak_combination deve ser 'min' ou 'weighted'")
        if self.consolidation_strategy not in {"max", "mean", "sum"}:
            raise ValueError("consolidation_strategy deve ser 'max', 'mean' ou 'sum'")
        if not self.target_modules:
            raise ValueError("target_modules não pode ser vazio")
        if not isinstance(self.hard, bool):
            raise TypeError("hard deve ser booleano")
        if not self.adapter_name:
            raise ValueError("adapter_name não pode ser vazio")
        if self.method == "slice" and self.task_count > self.rank:
            raise ValueError(
                "slice requer rank >= task_count para dar ao menos uma dimensão "
                "por tarefa"
            )


def _factor(tracker: SlowHeatFFNTracker, hard: bool) -> Tensor:
    """Return the per-unit plasticity factor in ``[0, 1]``."""

    if hard:
        return (tracker.slow_heat <= 0.0).to(dtype=tracker.slow_heat.dtype)
    return tracker.get_lr_scales()


def rank_slice_bounds(rank: int, task_count: int, task_index: int) -> tuple[int, int]:
    """Return the ``[start, end)`` rank slice owned by ``task_index``.

    Remainder dimensions go to the earliest tasks, so every task owns at least
    ``rank // task_count`` dimensions and the partition is exact.
    """

    if task_count < 1 or rank < task_count:
        raise ValueError("rank deve ser >= task_count >= 1")
    if not 0 <= task_index < task_count:
        raise ValueError("task_index fora do intervalo do schedule")
    base, remainder = divmod(rank, task_count)
    start = task_index * base + min(task_index, remainder)
    width = base + (1 if task_index < remainder else 0)
    return start, start + width


@dataclass
class _AdaptedModule:
    """One PEFT ``LoraLayer`` plus the state the mechanism needs for it."""

    name: str
    layer: nn.Module
    lora_a: nn.Linear
    lora_b: nn.Linear
    tracker: SlowHeatFFNTracker | None
    #: ``merge_*``: concatenated frozen bank, ``delta(x) = (x A^T) B^T``.
    bank_a: Tensor | None = None
    bank_b: Tensor | None = None


class QwenLoRASlowHeat:
    """Instrumentation and mask bindings for a PEFT-wrapped LoRA model.

    The trackers are deliberately NOT registered as submodules of the wrapped
    model: PEFT and Transformers both walk ``named_modules`` when saving and
    when deciding what to train, and mechanism state is neither. Call
    :meth:`to` to co-locate them with the model.
    """

    def __init__(
        self,
        peft_model: nn.Module,
        config: LoRASlowHeatConfig,
    ) -> None:
        self.model = peft_model
        self.config = config
        self.modules: list[_AdaptedModule] = []
        self._handles: list[Any] = []
        self._validity_mask: Tensor | None = None
        self._task_index = 0
        self._frozen_rank: Tensor = torch.zeros(config.rank, dtype=torch.bool)
        # Plasticity floor applied to frozen rank dimensions. 0.0 is the exact
        # mechanism; the iso-plasticity controller may raise it to cost-match
        # the arm, which explicitly trades the exactness claim away.
        self._slice_floor: float = 0.0
        #: ``random_fixed``: audit of the last heat reassignment (None before).
        self.last_reassignment: dict[str, Any] | None = None
        #: ``merge_uniform``: factor applied to every row (1.0 until solved).
        self._uniform_factor: float = 1.0
        #: ``merge_magnitude``: fraction of rows kept per module (1.0 until solved).
        self._magnitude_fraction: float = 1.0
        self.merges: int = 0
        self._collect_modules()
        if config.method in MERGE_METHODS:
            # Registered BEFORE the tracker hooks and on the base layer, so the
            # LoraLayer output the tracker observes already contains the bank.
            self._install_bank_hooks()
        if config.method in TRACKED_METHODS:
            self._install_hooks()

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------

    def _collect_modules(self) -> None:
        from peft.tuners.lora import LoraLayer

        adapter = self.config.adapter_name
        for name, module in self.model.named_modules():
            if not isinstance(module, LoraLayer):
                continue
            # nn.ModuleDict has no .get(); membership must be tested first.
            if adapter not in module.lora_A or adapter not in module.lora_B:
                continue
            lora_a = module.lora_A[adapter]
            lora_b = module.lora_B[adapter]
            if not isinstance(lora_a, nn.Linear) or not isinstance(lora_b, nn.Linear):
                raise TypeError("este mecanismo requer adapters LoRA lineares")
            if lora_a.weight.shape[0] != self.config.rank:
                raise ValueError(
                    f"{name}: rank do adapter diverge da configuração "
                    f"({lora_a.weight.shape[0]} != {self.config.rank})"
                )
            units = (
                self.config.rank
                if self.config.method in RANK_SPACE_METHODS
                else lora_b.weight.shape[0]
            )
            tracker = (
                self._new_tracker(units)
                if self.config.method in TRACKED_METHODS
                else None
            )
            self.modules.append(
                _AdaptedModule(
                    name=name,
                    layer=module,
                    lora_a=lora_a,
                    lora_b=lora_b,
                    tracker=tracker,
                )
            )
        if not self.modules:
            raise RuntimeError(
                "nenhum LoraLayer encontrado; verifique target_modules e adapter_name"
            )

    def _new_tracker(self, units: int) -> SlowHeatFFNTracker:
        return SlowHeatFFNTracker(
            units,
            slow_strength=self.config.slow_strength,
            plasticity_budget=self.config.plasticity_budget,
            importance_decay=self.config.importance_decay,
            importance_eps=self.config.importance_eps,
        )

    def _install_hooks(self) -> None:
        rank_space = self.config.method in RANK_SPACE_METHODS
        for adapted in self.modules:
            tracker = adapted.tracker
            assert tracker is not None

            def observe(_module, _inputs, output, *, state=tracker):
                mask = self._validity_mask
                if not isinstance(output, Tensor):
                    raise TypeError("hook SlowHeat recebeu saída não tensorial")
                if mask is not None and mask.device != output.device:
                    # Sharded model: the module may live on another card.
                    mask = mask.to(output.device)
                state.observe(output, mask)
                return output

            # Rank-space methods watch the bottleneck (output of A); output-space
            # methods watch the module output, which is base + adapter delta.
            target = adapted.lora_a if rank_space else adapted.layer
            self._handles.append(target.register_forward_hook(observe))

    def _install_bank_hooks(self) -> None:
        for adapted in self.modules:
            base = getattr(adapted.layer, "base_layer", None)
            if not isinstance(base, nn.Module):
                raise TypeError("LoraLayer sem base_layer; o banco requer PEFT LoRA")

            def add_bank(_module, inputs, output, *, state=adapted):
                if state.bank_a is None:
                    return output
                x = inputs[0]
                delta = (x.to(state.bank_a.dtype) @ state.bank_a.T) @ state.bank_b.T
                return output + delta.to(output.dtype)

            self._handles.append(base.register_forward_hook(add_bank))

    def remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def to(self, device) -> QwenLoRASlowHeat:
        for adapted in self.modules:
            if adapted.tracker is not None:
                # Sharded models: the tracker lives with its own module.
                target = (
                    adapted.lora_b.weight.device
                    if adapted.lora_b.weight.device.type != "meta"
                    else device
                )
                adapted.tracker.to(target)
        self._frozen_rank = self._frozen_rank.to(device)
        return self

    def train(self, mode: bool = True) -> QwenLoRASlowHeat:
        for adapted in self.modules:
            if adapted.tracker is not None:
                adapted.tracker.train(mode)
        return self

    def eval(self) -> QwenLoRASlowHeat:
        return self.train(False)

    # ------------------------------------------------------------------
    # forward-time context
    # ------------------------------------------------------------------

    @contextmanager
    def validity(self, attention_mask: Tensor | None) -> Iterator[None]:
        """Scope the padding mask used to discount pad positions."""

        if attention_mask is not None and attention_mask.ndim != 2:
            raise ValueError("attention_mask deve ter forma [B, T]")
        previous = self._validity_mask
        self._validity_mask = (
            attention_mask.detach() if attention_mask is not None else None
        )
        try:
            yield
        finally:
            self._validity_mask = previous

    # ------------------------------------------------------------------
    # task lifecycle
    # ------------------------------------------------------------------

    @property
    def task_index(self) -> int:
        return self._task_index

    def begin_task(self, task_index: int) -> None:
        """Move the rank schedule to ``task_index``; other methods are no-ops."""

        if task_index < 0:
            raise ValueError("task_index deve ser >= 0")
        self._task_index = task_index
        if self.config.method != "slice":
            return
        frozen = torch.zeros(
            self.config.rank,
            dtype=torch.bool,
            device=self._frozen_rank.device,
        )
        for previous in range(min(task_index, self.config.task_count)):
            start, end = rank_slice_bounds(
                self.config.rank, self.config.task_count, previous
            )
            frozen[start:end] = True
        # Beyond the declared schedule every slice is spent; the run must not
        # silently reuse a past task's dimensions.
        if task_index >= self.config.task_count:
            raise RuntimeError(
                "schedule de slice esgotado: task_index >= task_count"
            )
        self._frozen_rank = frozen

    def consolidate(self) -> None:
        """Fold the finished task's evidence into persistent importance."""

        if self.config.method not in TRACKED_METHODS:
            return
        for adapted in self.modules:
            assert adapted.tracker is not None
            adapted.tracker.consolidate(strategy=self.config.consolidation_strategy)
        if self.config.method in RANDOM_ROW_METHODS:
            # After consolidate, which rebuilds slow_heat from importance_memory
            # at every boundary; reassigning earlier would be overwritten.
            self.last_reassignment = self._reassign_heat_to_fixed_rows()

    def fixed_row_order(self, module_index: int) -> Tensor:
        """The run's row order for one module; depends only on the seed and index."""

        adapted = self.modules[module_index]
        assert adapted.tracker is not None
        generator = torch.Generator(device="cpu").manual_seed(
            self.config.random_seed * 1009 + module_index
        )
        return torch.randperm(adapted.tracker.slow_heat.numel(), generator=generator)

    def _reassign_heat_to_fixed_rows(self) -> dict[str, Any]:
        """Move each module's heat values onto the fixed random row order.

        Sorting is stable and the order is fixed, so the hottest value always
        lands on ``order[0]``, the next on ``order[1]``, and so on: the
        protected rows are ``order[:k]`` at every boundary. The values are only
        moved, never changed, so every per-module mask statistic is preserved.
        """

        protected = 0
        kept = 0
        sum_before = 0.0
        sum_after = 0.0
        with torch.no_grad():
            for index, adapted in enumerate(self.modules):
                tracker = adapted.tracker
                assert tracker is not None
                heat = tracker.slow_heat
                order = self.fixed_row_order(index).to(heat.device)
                selected = heat > 0.0
                values = torch.sort(heat, descending=True, stable=True).values
                moved = torch.empty_like(heat)
                moved[order] = values
                sum_before += float(heat.sum().item())
                heat.copy_(moved)
                sum_after += float(heat.sum().item())
                protected += int(selected.sum().item())
                kept += int((selected & (heat > 0.0)).sum().item())
        return {
            "protected_rows": protected,
            "rows_kept_from_own_selection": kept,
            "own_selection_overlap": kept / protected if protected else None,
            "heat_sum_before": sum_before,
            "heat_sum_after": sum_after,
        }

    # ------------------------------------------------------------------
    # consolidation into the frozen bank (merge_* arms)
    # ------------------------------------------------------------------

    def merge_factor(self, adapted: _AdaptedModule) -> Tensor:
        """Per-output-row factor ``f`` applied to the finished delta."""

        method = self.config.method
        rows = adapted.lora_b.weight.shape[0]
        device = adapted.lora_b.weight.device
        if method == "merge_full":
            return torch.ones(rows, device=device)
        if method == "merge_uniform":
            return torch.full((rows,), float(self._uniform_factor), device=device)
        if method in ("merge_heat", "merge_random"):
            assert adapted.tracker is not None
            return _factor(adapted.tracker, self.config.hard).to(device).float()
        if method == "merge_magnitude":
            keep = int(round(self._magnitude_fraction * rows))
            factor = torch.zeros(rows, device=device)
            if keep >= rows:
                return factor.fill_(1.0)
            if keep <= 0:
                return factor
            b = adapted.lora_b.weight.detach().float()
            a = adapted.lora_a.weight.detach().float().to(b.device)
            norms = (b @ a).norm(dim=1).to(device)
            # Stable tie-break by index (an all-zero B keeps the first rows).
            order = torch.argsort(-norms, stable=True)
            factor[order[:keep]] = 1.0
            return factor
        raise RuntimeError(f"{method} não consolida em banco")

    def merge_plasticity(self) -> float:
        """Mean factor over every element of the merged deltas.

        Row ``i`` of module ``m`` carries ``in_features`` delta elements, so
        the mean is weighted by it. This is the fraction of the trained delta
        the arm keeps, the quantity ``merge_uniform`` is paired on.
        """

        total = 0.0
        count = 0
        for adapted in self.modules:
            factor = self.merge_factor(adapted)
            width = adapted.lora_a.weight.shape[1]
            total += float(factor.sum().item()) * width
            count += factor.numel() * width
        return total / count if count else 1.0

    def _scaling(self, adapted: _AdaptedModule) -> float:
        scaling = getattr(adapted.layer, "scaling", None)
        if isinstance(scaling, dict):
            return float(scaling[self.config.adapter_name])
        return float(self.config.alpha) / float(self.config.rank)

    @torch.no_grad()
    def merge_and_reset(self, optimizer=None) -> dict[str, float]:
        """Fold the finished adapter into the bank and start a fresh one.

        Must run BEFORE :meth:`consolidate`: the factor has to come from the
        importance of the previous tasks only.
        """

        if self.config.method not in MERGE_METHODS:
            raise RuntimeError("merge_and_reset só vale para os braços merge_*")
        retained = self.merge_plasticity()
        delta_norm = 0.0
        kept_norm = 0.0
        for adapted in self.modules:
            factor = self.merge_factor(adapted).reshape(-1, 1)
            a = adapted.lora_a.weight.detach().float().clone()
            b = adapted.lora_b.weight.detach().float() * self._scaling(adapted)
            kept = (factor.to(b.device) * b).clone()
            delta_norm += float((b @ a.to(b.device)).pow(2).sum().item())
            kept_norm += float((kept @ a.to(b.device)).pow(2).sum().item())
            a = a.to(kept.device)
            if adapted.bank_a is None:
                adapted.bank_a, adapted.bank_b = a, kept
            else:
                adapted.bank_a = torch.cat([adapted.bank_a, a], dim=0)
                adapted.bank_b = torch.cat([adapted.bank_b, kept], dim=1)
            # Fresh adapter with PEFT's own default init (Kaiming A, zero B).
            nn.init.kaiming_uniform_(adapted.lora_a.weight, a=math.sqrt(5))
            nn.init.zeros_(adapted.lora_b.weight)
            if optimizer is not None:
                optimizer.state.pop(adapted.lora_a.weight, None)
                optimizer.state.pop(adapted.lora_b.weight, None)
        self.merges += 1
        return {
            "merge_retained": retained,
            "delta_fro": math.sqrt(delta_norm),
            "kept_fro": math.sqrt(kept_norm),
            "bank_rank": float(self.modules[0].bank_a.shape[0]),
        }

    # ------------------------------------------------------------------
    # mask bindings
    # ------------------------------------------------------------------

    def _rank_factor_source(self, adapted: _AdaptedModule) -> Callable[[], Tensor]:
        tracker = adapted.tracker
        assert tracker is not None
        hard = self.config.hard

        def factor() -> Tensor:
            return _factor(tracker, hard)

        return factor

    def _leak_row_source(self, adapted: _AdaptedModule) -> Callable[[], Tensor]:
        """Plasticity of each ``A`` row, bounded by the outputs it reaches."""

        tracker = adapted.tracker
        assert tracker is not None
        hard = self.config.hard
        tau = self.config.leak_tau
        combination = self.config.leak_combination
        eps = self.config.importance_eps
        lora_b = adapted.lora_b

        def factor() -> Tensor:
            output_factor = _factor(tracker, hard)
            weight = lora_b.weight.detach()
            output_factor = output_factor.to(
                device=weight.device, dtype=weight.dtype
            )
            if combination == "min":
                reaches = weight.abs() > tau
                candidates = torch.where(
                    reaches,
                    output_factor.reshape(-1, 1),
                    torch.ones_like(weight),
                )
                rank_factor = candidates.min(dim=0).values
            else:
                weights = weight.pow(2)
                weights = weights / weights.sum(dim=0, keepdim=True).clamp_min(eps)
                rank_factor = (weights * output_factor.reshape(-1, 1)).sum(dim=0)
            return rank_factor.clamp(0.0, 1.0).reshape(-1, 1)

        return factor

    def _slice_source(self, *, columns: bool) -> Callable[[], Tensor]:
        def factor() -> Tensor:
            plastic = torch.where(
                self._frozen_rank,
                torch.full_like(self._frozen_rank, self._slice_floor, dtype=torch.float32),
                torch.ones_like(self._frozen_rank, dtype=torch.float32),
            )
            return plastic.reshape(1, -1) if columns else plastic.reshape(-1, 1)

        return factor

    # ------------------------------------------------------------------
    # declared-plasticity controller
    # ------------------------------------------------------------------

    def calibrate_to_target_plasticity(
        self,
        target: float,
        *,
        tolerance: float = 1e-4,
        iterations: int = 60,
    ) -> dict[str, float]:
        """Solve for the knob that makes measured plasticity equal ``target``.

        The method's hyperparameter becomes retained plasticity, a quantity
        measured before any accuracy is read, instead of an arbitrary
        protection strength. Which knob is solved depends on the mechanism:

        ``exact``/``rank``/``leak``
            ``slow_strength``, monotonically decreasing in plasticity.
        ``slice``
            the floor applied to frozen rank dimensions. Under a strict
            partition with ``task_count`` tasks, a frozen dimension is exactly
            zero, so the only way to raise measured plasticity is to relax that
            floor. Doing so TRADES AWAY the mechanism's exactness claim and
            exists solely to make the arm cost-matched.
        ``vanilla``
            no knob; plasticity is 1.0 by definition.
        """

        if not 0.0 < target <= 1.0:
            raise ValueError("target deve estar em (0, 1]")
        method = self.config.method
        if method == "merge_uniform":
            self._uniform_factor = float(target)
            return {"knob": float(target), "achieved": self.merge_plasticity(), "solved": 1.0}
        if method == "merge_magnitude":
            # Row counts are rounded per module, so the achieved fraction is
            # measured, not assumed; it does not depend on B (counts only).
            self._magnitude_fraction = float(target)
            achieved = self.merge_plasticity()
            return {
                "knob": float(target),
                "achieved": achieved,
                # Rounding of row counts, not a solver: V2's 0.01 band applies.
                "solved": float(abs(achieved - target) <= 0.005),
            }
        if method in ("merge_heat", "merge_random"):
            def measure_merge(value: float) -> float:
                for adapted in self.modules:
                    assert adapted.tracker is not None
                    adapted.tracker.slow_strength = value
                return self.merge_plasticity()

            low, high = 0.0, 1e6
            if measure_merge(low) < target - tolerance or measure_merge(high) > target + tolerance:
                measure_merge(self.config.slow_strength)
                return {
                    "knob": self.config.slow_strength,
                    "achieved": self.merge_plasticity(),
                    "solved": 0.0,
                }
            for _ in range(iterations):
                middle = 0.5 * (low + high)
                if measure_merge(middle) > target:
                    low = middle
                else:
                    high = middle
            solution = 0.5 * (low + high)
            return {"knob": solution, "achieved": measure_merge(solution), "solved": 1.0}
        if method in UNMASKED_METHODS:
            # lr_control removes plasticity through the learning rate, which
            # the caller applies; the mask is identity by construction.
            return {"knob": float("nan"), "achieved": 1.0, "solved": 0.0}

        if method == "slice":
            def measure(value: float) -> float:
                self._slice_floor = value
                return self.effective_plasticity()

            reset = self._slice_floor
        else:
            def measure(value: float) -> float:
                for adapted in self.modules:
                    assert adapted.tracker is not None
                    adapted.tracker.slow_strength = value
                return self.effective_plasticity()

            reset = self.config.slow_strength

        # Plasticity is monotonically INCREASING in the slice floor and
        # monotonically DECREASING in slow_strength, so the bracket differs.
        if method == "slice":
            low, high = 0.0, 1.0
            if measure(high) < target - tolerance:
                measure(reset)
                return {
                    "knob": reset,
                    "achieved": self.effective_plasticity(),
                    "solved": 0.0,
                }
            for _ in range(iterations):
                middle = 0.5 * (low + high)
                if measure(middle) < target:
                    low = middle
                else:
                    high = middle
            solution = 0.5 * (low + high)
        else:
            low, high = 0.0, 1e6
            if measure(low) < target - tolerance:
                # Even with no protection the mask is already below target:
                # the budget alone removed more than the target allows.
                measure(reset)
                return {
                    "knob": reset,
                    "achieved": self.effective_plasticity(),
                    "solved": 0.0,
                }
            if measure(high) > target + tolerance:
                measure(reset)
                return {
                    "knob": reset,
                    "achieved": self.effective_plasticity(),
                    "solved": 0.0,
                }
            for _ in range(iterations):
                middle = 0.5 * (low + high)
                if measure(middle) > target:
                    low = middle
                else:
                    high = middle
            solution = 0.5 * (low + high)

        achieved = measure(solution)
        return {"knob": solution, "achieved": achieved, "solved": 1.0}

    def mask_bindings(self) -> list[PlasticityMaskBinding]:
        """Return exactly one binding per masked trainable parameter."""

        method = self.config.method
        bindings: list[PlasticityMaskBinding] = []
        if method in UNMASKED_METHODS:
            return bindings

        for adapted in self.modules:
            prefix = f"lora_{method}_{adapted.name}"
            if method == "rank":
                source = self._rank_factor_source(adapted)

                def rows(get=source) -> Tensor:
                    return get().reshape(-1, 1)

                def columns(get=source) -> Tensor:
                    return get().reshape(1, -1)

                bindings.append(
                    PlasticityMaskBinding(
                        adapted.lora_a.weight, rows, f"{prefix}_A_rank_rows"
                    )
                )
                bindings.append(
                    PlasticityMaskBinding(
                        adapted.lora_b.weight, columns, f"{prefix}_B_rank_columns"
                    )
                )
            elif method == "leak":
                source = self._rank_factor_source(adapted)

                def output_rows(get=source) -> Tensor:
                    return get().reshape(-1, 1)

                bindings.append(
                    PlasticityMaskBinding(
                        adapted.lora_b.weight, output_rows, f"{prefix}_B_output_rows"
                    )
                )
                bindings.append(
                    PlasticityMaskBinding(
                        adapted.lora_a.weight,
                        self._leak_row_source(adapted),
                        f"{prefix}_A_leak_rows",
                    )
                )
            elif method == "slice":
                bindings.append(
                    PlasticityMaskBinding(
                        adapted.lora_a.weight,
                        self._slice_source(columns=False),
                        f"{prefix}_A_slice_rows",
                    )
                )
                bindings.append(
                    PlasticityMaskBinding(
                        adapted.lora_b.weight,
                        self._slice_source(columns=True),
                        f"{prefix}_B_slice_columns",
                    )
                )
            elif method in ("exact", "random_fixed"):
                # A is frozen by the builder, so only B carries a binding.
                source = self._rank_factor_source(adapted)

                def exact_rows(get=source) -> Tensor:
                    return get().reshape(-1, 1)

                bindings.append(
                    PlasticityMaskBinding(
                        adapted.lora_b.weight, exact_rows, f"{prefix}_B_output_rows"
                    )
                )
        return bindings

    def register_plasticity_masks(self, optimizer) -> None:
        register = getattr(optimizer, "register_mask_bindings", None)
        if not callable(register):
            raise TypeError("optimizer deve expor register_mask_bindings()")
        register(self.mask_bindings())

    # ------------------------------------------------------------------
    # diagnostics
    # ------------------------------------------------------------------

    def mask_coverage(self) -> tuple[float, int]:
        """Return ``(mean mask value, number of masked parameters)``.

        :meth:`effective_plasticity` is the first element of this pair. The
        second is what makes the measurement auditable from a manifest: a mean
        of 0.85 over 4.1M masked parameters and the same mean over 40 of them
        describe very different interventions, and only the pair distinguishes
        them. Both are needed to recompute
        :func:`surface_plasticity` offline.
        """

        bindings = self.mask_bindings()
        if not bindings:
            return 1.0, 0
        total = 0.0
        count = 0
        for binding in bindings:
            mask = binding.mask() if callable(binding.mask) else binding.mask
            expanded = torch.broadcast_to(
                mask.to(binding.parameter.device), binding.parameter.shape
            )
            total += float(expanded.sum().item())
            count += expanded.numel()
        return (total / count if count else 1.0), count

    def effective_plasticity(self) -> float:
        """Mean mask value over every masked element.

        .. warning::

           This average is scoped to the parameters that carry a mask binding.
           Parameters an arm FREEZES carry no binding and have an update factor
           of exactly zero, so they are invisible here: the ``exact`` arm
           reported 0.85 while its mean factor over the reference arm's
           trainable surface was 0.532.

           For pairing arms across a protocol use
           :func:`surface_plasticity`, which is the quantity that is comparable
           between an arm that masks and an arm that freezes.
        """

        mean, _ = self.mask_coverage()
        return mean

    def leak_collapse_fraction(self, threshold: float = 0.1) -> float | None:
        """Fraction of ``A`` rows driven below ``threshold`` by the leak bound.

        This is the falsifier for the ``leak`` mechanism: once ``B`` is dense,
        almost every rank row reaches some protected output, the bound collapses
        and the method degenerates into "freeze A" with extra cost.
        """

        if self.config.method != "leak":
            return None
        collapsed = 0
        total = 0
        for adapted in self.modules:
            factor = self._leak_row_source(adapted)().flatten()
            collapsed += int((factor < threshold).sum().item())
            total += factor.numel()
        return collapsed / total if total else 0.0

    def protected_unit_fraction(self) -> float | None:
        if self.config.method not in TRACKED_METHODS:
            return None
        protected = 0
        total = 0
        for adapted in self.modules:
            assert adapted.tracker is not None
            protected += int((adapted.tracker.slow_heat > 0.0).sum().item())
            total += adapted.tracker.slow_heat.numel()
        return protected / total if total else 0.0

    def diagnostics(self) -> dict[str, Any]:
        return {
            "method": self.config.method,
            "adapted_modules": len(self.modules),
            "tracker_units": (
                self.modules[0].tracker.units
                if self.modules[0].tracker is not None
                else None
            ),
            "effective_plasticity": self.effective_plasticity(),
            "protected_unit_fraction": self.protected_unit_fraction(),
            "leak_collapse_fraction": self.leak_collapse_fraction(),
            "frozen_rank_dims": int(self._frozen_rank.sum().item()),
            "merge_plasticity": (
                self.merge_plasticity()
                if self.config.method in MERGE_METHODS
                else None
            ),
            "config": asdict(self.config),
        }


def build_lora_slowheat(
    model: nn.Module,
    config: LoRASlowHeatConfig,
    *,
    modules_to_save: list[str] | None = None,
    task_type: Literal["SEQ_CLS", "CAUSAL_LM"] = "SEQ_CLS",
) -> tuple[nn.Module, QwenLoRASlowHeat]:
    """Wrap ``model`` with PEFT LoRA and attach the configured mechanism.

    ``modules_to_save`` keeps the randomly-initialized classification head
    trainable. Freezing it would make a Class-IL run structurally unable to
    learn any label, so it stays trainable and unmasked by design.

    ``task_type="CAUSAL_LM"`` is the generative host (TRACE). There is no new
    head to keep plastic, so ``modules_to_save`` defaults to none and every
    trainable parameter is a LoRA factor: the reference surface is exactly the
    adapter.
    """

    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as error:  # pragma: no cover - optional dependency path
        raise ImportError("LoRA SlowHeat requer o extra opcional 'nlp' (peft)") from error

    if task_type == "SEQ_CLS":
        peft_task = TaskType.SEQ_CLS
        saved = list(modules_to_save or ["score"])
    elif task_type == "CAUSAL_LM":
        peft_task = TaskType.CAUSAL_LM
        saved = list(modules_to_save) if modules_to_save else None
    else:
        raise ValueError("task_type deve ser 'SEQ_CLS' ou 'CAUSAL_LM'")

    peft_config = LoraConfig(
        task_type=peft_task,
        r=config.rank,
        lora_alpha=config.alpha,
        lora_dropout=config.dropout,
        target_modules=list(config.target_modules),
        modules_to_save=saved,
        bias="none",
    )
    wrapped = get_peft_model(model, peft_config, adapter_name=config.adapter_name)

    if config.method in FROZEN_A_METHODS:
        # Freezing A is LoRA-FA (arXiv 2308.03303). For `exact` it is the
        # precondition that makes masking row i of B protect exactly the
        # effective row of output i; for `frozen_a_control` it is the whole
        # arm, which is what lets the two be subtracted.
        found = False
        for name, parameter in wrapped.named_parameters():
            if ".lora_A." in name:
                parameter.requires_grad_(False)
                found = True
        if not found:
            raise RuntimeError("PEFT não criou matrizes LoRA A nos módulos alvo")

    instrumentation = QwenLoRASlowHeat(wrapped, config)
    return wrapped, instrumentation
