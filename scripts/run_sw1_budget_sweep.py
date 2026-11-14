#!/usr/bin/env python3
"""SW1 (exploratory): budget x beta sweep of the four-arm MLP decomposition.

Design frozen in docs/notes/sw1_budget_sweep_design.md (read it first).
One process = one (setting, cell, seed). Modeled on scripts/run_t3c_random_mlp.py:
same configs (FROZEN_CONFIG for split, hard_vs_soft suite config for permuted), same
pipeline (run_split_mnist_multi_seed), CPU only.

Cells
  split    base           : replay, derpp, replay_calibrated, er_ace (B; independent of
                            beta and budget, so run once per seed)
  split    beta<b>_p<p>    : M, U, R for each of the 4 baselines at beta b, budget p
  permuted base           : vanilla (B)
  permuted p<p>           : hard_freeze, uniform_hard_freeze, random_fixed_hard_freeze
                            with the suite budget set to p

Output: <root>/<setting>/<cell>/run_<seed>/seed_<seed>/results.json. A job whose
results.json exists is skipped (resumable).

  --list        print every planned job (setting cell seed), in launch order
  --smoke       tiny data, 1 epoch, into a throwaway output root (wiring check)
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = "results/sw1_budget_sweep"
DATA_DIR = "/mnt/B-SSD/fachel/dual-heater-mlp/data"
BASELINES = ("replay", "derpp", "replay_calibrated", "er_ace")
BUDGETS = ("0.1", "0.25", "0.5", "0.75")
BETAS = ("3", "30")
SPLIT_SEEDS = [33000013 + 6301 * k for k in range(10)]
PERMUTED_SEEDS = [33500017 + 6311 * k for k in range(10)]
# T3c anchor seeds (results in dh-uniform-ctrl/results/t3c_random_fixed_mlp).
ANCHOR_SPLIT_SEEDS = [19000033, 19008242, 19016451]
ANCHOR_PERMUTED_SEEDS = [19500017, 19508334, 19516651]
PERMUTED_ARMS = ("hard_freeze", "uniform_hard_freeze", "random_fixed_hard_freeze")


def tail(base: str, beta: str, budget: str) -> str:
    if base == "replay_calibrated":
        return f"replay_hidden_beta_{beta}_budget_{budget}_calibrated"
    return f"{base}_hidden_beta_{beta}_budget_{budget}"


def arm_names(base: str, beta: str, budget: str) -> dict[str, str]:
    """Role -> method name for one baseline in one split cell."""
    t = tail(base, beta, budget)
    return {"B": base, "M": f"slowheat_{t}", "U": f"uniform_{t}", "R": f"random_fixed_{t}"}


def split_cell(beta: str, budget: str) -> str:
    return f"beta{beta}_p{budget}"


def permuted_cell(budget: str) -> str:
    return f"p{budget}"


def cell_arms(setting: str, cell: str) -> tuple[str, ...]:
    if setting == "split":
        if cell == "base":
            return BASELINES
        beta, budget = cell.removeprefix("beta").split("_p")
        return tuple(
            arm_names(b, beta, budget)[role] for b in BASELINES for role in ("M", "U", "R")
        )
    if cell == "base":
        return ("vanilla",)
    return PERMUTED_ARMS


def cell_budget(setting: str, cell: str) -> float | None:
    if cell == "base":
        return None
    return float(cell.split("_p")[-1] if setting == "split" else cell.removeprefix("p"))


def ordered_cells() -> list[tuple[str, str]]:
    """Launch order. The stopping rule drops budget 0.1 first, then beta 3, so those
    cells run last: base, beta 30 (0.25, 0.5, 0.75), beta 3 (0.25, 0.5, 0.75),
    then budget 0.1 (beta 30, beta 3); permuted interleaved the same way."""
    cells = [("split", "base"), ("permuted", "base")]
    main = ("0.25", "0.5", "0.75")
    for budget in main:
        cells.append(("split", split_cell("30", budget)))
        cells.append(("permuted", permuted_cell(budget)))
    for budget in main:
        cells.append(("split", split_cell("3", budget)))
    cells += [("split", split_cell("30", "0.1")), ("permuted", permuted_cell("0.1")),
              ("split", split_cell("3", "0.1"))]
    return cells


def planned_jobs() -> list[tuple[str, str, int]]:
    jobs = []
    for setting, cell in ordered_cells():
        seeds = SPLIT_SEEDS if setting == "split" else PERMUTED_SEEDS
        jobs += [(setting, cell, seed) for seed in seeds]
    return jobs


def results_path(root: str | Path, setting: str, cell: str, seed: int) -> Path:
    return Path(root) / setting / cell / f"run_{seed}" / f"seed_{seed}" / "results.json"


def build_config(setting: str, cell: str):
    arms = cell_arms(setting, cell)
    budget = cell_budget(setting, cell)
    if setting == "split":
        from experiments.confirmatory_split_mnist import FROZEN_CONFIG

        # Split budgets/betas live in the arm names; config stays FROZEN_CONFIG.
        return replace(FROZEN_CONFIG, methods=arms, device="cpu"), BASELINES, None
    from experiments.hard_vs_soft import suite_config
    from experiments.visual_generalization import load_permuted_mnist

    kwargs = {} if budget is None else {"plasticity_budget": budget}
    config = replace(suite_config("permuted_mnist", "mlp", "cpu", **kwargs), methods=arms)
    return config, ("vanilla",), load_permuted_mnist


def run_job(setting: str, cell: str, seed: int, *, root: str, data_dir: str, smoke: bool) -> Path:
    from experiments.split_mnist import run_split_mnist_multi_seed

    out = results_path(root, setting, cell, seed)
    if out.is_file():
        print(f"skip (done): {out}", flush=True)
        return out
    config, refs, loader = build_config(setting, cell)
    if smoke:
        config = replace(config, train_per_class=20, validation_per_class=5,
                         test_per_class=5, epochs_per_task=1)
    kwargs = dict(seeds=[seed], data_dir=data_dir, output_dir=str(out.parent.parent),
                  download=False, verbose=True, paired_references=refs, resume=True)
    if loader is not None:
        kwargs["task_loader"] = loader
    run_split_mnist_multi_seed(config, **kwargs)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--setting", choices=("split", "permuted"))
    p.add_argument("--cell")
    p.add_argument("--seed", type=int)
    p.add_argument("--output-root", default=ROOT)
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    if a.list:
        for setting, cell, seed in planned_jobs():
            print(setting, cell, seed)
        return
    if a.setting is None or a.cell is None or a.seed is None:
        p.error("--setting, --cell and --seed are required (or --list)")
    valid = {c for s, c in ordered_cells() if s == a.setting}
    if a.cell not in valid:
        p.error(f"unknown cell {a.cell!r} for {a.setting}; valid: {sorted(valid)}")
    if a.smoke and a.output_root == ROOT:
        p.error("--smoke needs a throwaway --output-root")
    run_job(a.setting, a.cell, a.seed, root=a.output_root, data_dir=a.data_dir, smoke=a.smoke)


if __name__ == "__main__":
    sys.exit(main())
