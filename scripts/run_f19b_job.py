#!/usr/bin/env python3
"""F19b (exploratory): one UPGD sweep job = one (host, config, seed) and a list of arms.

Design: docs/notes/f19_upgd_sweep_design.md (read it first).
Hosts: split_replay (F19's host: Split-MNIST FROZEN_CONFIG, replay_upgd_* arms),
       split_noreplay (same config, upgd_* arms, no replay),
       permuted_noreplay (Permuted-MNIST, hard_vs_soft suite MLP config, upgd_* arms).
Arms are given by letter: V vanilla, M utility (UPGD), R random_fixed, U uniform.
U is chained: it runs after M in the same process with E = M's run-level factor_mean
(same seed, same config), unless --uniform-factor is given.
Writes one compact JSON (FAA, metrics, upgd_history with the dispersion log); the file is
written atomically and its existence is what the queue uses to skip finished jobs.
CPU only. Dispersion logging is always on (it does not change training: tests).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path

HOSTS = ("split_replay", "split_noreplay", "permuted_noreplay")
ARM_NAMES = {
    "split_replay": {"V": "replay_upgd_vanilla", "M": "replay_upgd", "U": "replay_upgd_uniform",
                     "R": "replay_upgd_random_fixed"},
    "split_noreplay": {"V": "upgd_vanilla", "M": "upgd", "U": "upgd_uniform", "R": "upgd_random_fixed"},
    "permuted_noreplay": {"V": "upgd_vanilla", "M": "upgd", "U": "upgd_uniform", "R": "upgd_random_fixed"},
}
KEEP = ("metrics", "accuracy_matrix", "upgd_history", "elapsed_seconds", "stage_average_accuracy",
        "validation_acquisition")


def host_config(host: str):
    if host in ("split_replay", "split_noreplay"):
        from experiments.confirmatory_split_mnist import FROZEN_CONFIG
        from experiments.split_mnist import load_split_mnist
        return replace(FROZEN_CONFIG, device="cpu"), load_split_mnist
    if host == "permuted_noreplay":
        from experiments.hard_vs_soft import suite_config
        from experiments.visual_generalization import load_permuted_mnist
        return suite_config("permuted_mnist", "mlp", "cpu"), load_permuted_mnist
    raise ValueError(host)


def build_config(host, *, lr, sigma, beta, wd, scaling, epochs, seed, methods, uniform=None):
    base, loader = host_config(host)
    cfg = replace(base, methods=tuple(methods), seed=seed, epochs_per_task=epochs,
                  upgd_lr=lr, upgd_sigma=sigma, upgd_beta_utility=beta,
                  upgd_weight_decay=wd, upgd_scaling=scaling, upgd_uniform_factor=uniform,
                  upgd_log_dispersion=True)
    return cfg, loader


def run_job(a) -> dict:
    from experiments.split_mnist import run_split_mnist
    names = ARM_NAMES[a.host]
    letters = list(a.arms)
    first = [x for x in letters if x != "U"]
    t0 = time.time()
    cfg, loader = build_config(a.host, lr=a.lr, sigma=a.sigma, beta=a.beta, wd=a.wd,
                               scaling=a.scaling, epochs=a.epochs, seed=a.seed,
                               methods=[names[x] for x in first] or [names["V"]])
    tasks = loader(cfg, data_dir=a.data_dir, download=False)
    out = {"job": vars(a).copy(), "arms": {}}
    if first:
        res = run_split_mnist(cfg, tasks)
        for x in first:
            r = res[names[x]]
            out["arms"][x] = {k: r[k] for k in KEEP if k in r}
            out["arms"][x]["method"] = names[x]
    if "U" in letters:
        if a.uniform_factor is not None:
            e = a.uniform_factor
        else:
            if "M" not in out["arms"]:
                raise ValueError("chained U needs M in the same job")
            e = out["arms"]["M"]["upgd_history"][-1]["factor_mean"]
        ucfg = replace(cfg, methods=(names["U"],), upgd_uniform_factor=float(e))
        r = run_split_mnist(ucfg, tasks)[names["U"]]
        out["arms"]["U"] = {k: r[k] for k in KEEP if k in r}
        out["arms"]["U"]["method"] = names["U"]
        out["arms"]["U"]["uniform_factor_used"] = float(e)
    out["wall_seconds"] = time.time() - t0
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", choices=HOSTS, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--sigma", type=float, required=True)
    p.add_argument("--beta", type=float, required=True)
    p.add_argument("--wd", type=float, required=True)
    p.add_argument("--scaling", choices=("global", "local"), required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--arms", required=True, help="letters from VMRU, e.g. VM or VMRU")
    p.add_argument("--uniform-factor", type=float, default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--data-dir", default="/mnt/B-SSD/fachel/dual-heater-mlp/data")
    a = p.parse_args()
    out_path = Path(a.out)
    if out_path.is_file():
        print("exists, skipping", out_path)
        return
    out = run_job(a)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    os.replace(tmp, out_path)
    print("wrote", out_path, f"{out['wall_seconds']:.1f}s",
          {k: v["metrics"]["final_average_accuracy"] for k, v in out["arms"].items()})


if __name__ == "__main__":
    main()
