#!/usr/bin/env python3
"""QLM: run ONE seed of the `exact` arm with the PM configuration.

goals/protocol_qlm_exact_on_pm_seeds.md. Writes <output>/manifest.json and
summary.md via experiments/qwen_lora_slowheat.py (unmodified).
"""
from __future__ import annotations

import argparse
import subprocess
import sys

LR_SCALE = "0.6224617129892229"  # PM value; affects lr_control only, kept for config parity


def build_command(seed: int, output: str) -> list[str]:
    return [
        sys.executable, "experiments/qwen_lora_slowheat.py",
        "--output", output,
        "--arms", "exact",
        "--seed", str(seed),
        "--tasks", "10",
        "--rank", "16",
        "--alpha", "16.0",
        "--train-per-class", "50",
        "--eval-per-class", "20",
        "--epochs-per-task", "3",
        "--batch-size", "8",
        "--max-length", "48",
        "--slow-strength", "3.0",
        "--plasticity-budget", "0.5",
        "--target-plasticity", "0.85",
        "--learning-rate-scale", LR_SCALE,
        "--device", "cuda:0",
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--no-lr-scale", action="store_true",
                    help="anchor: reproduce the RC command, which had no --learning-rate-scale")
    a = ap.parse_args()
    cmd = build_command(a.seed, a.output)
    if a.no_lr_scale:
        i = cmd.index("--learning-rate-scale")
        del cmd[i:i + 2]
    print(" ".join(cmd), flush=True)
    raise SystemExit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
