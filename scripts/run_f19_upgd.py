#!/usr/bin/env python3
"""CONFIRMATORY F19: UPGD decomposed on MLP Split-MNIST (replay baseline, optimizer = UPGD).

Protocol frozen in docs/protocols/confirmatory_f19_upgd_decomp.md (read it first).
Split-MNIST FROZEN_CONFIG, replay baseline, 4 arms in one process per seed:
V replay_upgd_vanilla, M replay_upgd, U replay_upgd_uniform, R replay_upgd_random_fixed.
CPU only; every arm of a seed shares process and device.
Calibration (exploratory, T1.6) uses the same script with --seeds 29000003+7001k.
"""
from __future__ import annotations

import argparse
from dataclasses import replace

from experiments.split_mnist import run_split_mnist_multi_seed

SPLIT_ARMS = ("replay_upgd_vanilla", "replay_upgd", "replay_upgd_uniform", "replay_upgd_random_fixed")
SEEDS = [23000011 + 8501 * k for k in range(20)]
CALIBRATION_SEEDS = [29000003 + 7001 * k for k in range(3)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--data-dir", default="/mnt/B-SSD/fachel/dual-heater-mlp/data")
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--sigma", type=float, required=True)
    p.add_argument("--uniform-factor", type=float, required=True)
    p.add_argument("--smoke", action="store_true", help="tiny data, 1 epoch: wiring check only")
    a = p.parse_args()
    from experiments.confirmatory_split_mnist import FROZEN_CONFIG

    config = replace(FROZEN_CONFIG, methods=SPLIT_ARMS, device="cpu", upgd_lr=a.lr,
                     upgd_sigma=a.sigma, upgd_uniform_factor=a.uniform_factor)
    if a.smoke:
        config = replace(config, train_per_class=20, validation_per_class=5,
                         test_per_class=5, epochs_per_task=1)
    out = a.output_dir or "results/f19_upgd_decomp"
    run_split_mnist_multi_seed(config, seeds=a.seeds or SEEDS, data_dir=a.data_dir,
                               output_dir=out, download=False, verbose=True,
                               paired_references=("replay_upgd_vanilla",), resume=True)


if __name__ == "__main__":
    main()
