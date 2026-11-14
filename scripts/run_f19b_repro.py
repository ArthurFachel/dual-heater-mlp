#!/usr/bin/env python3
"""F19b Part 1: re-run 3 F19 confirmatory seeds with UPGD dispersion logging ON.

Same code path and config as scripts/run_f19_upgd.py (lr 0.03, sigma 1e-3, beta 0.999,
U = 0.499), only upgd_log_dispersion=True and a NEW output dir. FAA per arm must equal
F19's frozen results.json exactly (scripts/check_f19b_repro.py). Diagnostic only: these
seeds belong to F19's confirmatory band and are not used for anything else in F19b.
"""
from __future__ import annotations

import argparse
from dataclasses import replace

from experiments.split_mnist import run_split_mnist_multi_seed

SPLIT_ARMS = ("replay_upgd_vanilla", "replay_upgd", "replay_upgd_uniform", "replay_upgd_random_fixed")
REPRO_SEEDS = [23000011, 23008512, 23017013]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="results/f19b_part1_repro")
    p.add_argument("--data-dir", default="/mnt/B-SSD/fachel/dual-heater-mlp/data")
    p.add_argument("--seeds", nargs="+", type=int, default=REPRO_SEEDS)
    a = p.parse_args()
    from experiments.confirmatory_split_mnist import FROZEN_CONFIG

    config = replace(FROZEN_CONFIG, methods=SPLIT_ARMS, device="cpu", upgd_lr=0.03,
                     upgd_sigma=0.001, upgd_uniform_factor=0.499, upgd_log_dispersion=True)
    run_split_mnist_multi_seed(config, seeds=a.seeds, data_dir=a.data_dir,
                               output_dir=a.output_dir, download=False, verbose=True,
                               paired_references=("replay_upgd_vanilla",), resume=True)


if __name__ == "__main__":
    main()
