#!/usr/bin/env python3
"""T3b (proposed): BERT CLINC150 soft-30, random_soft and vanilla arms paired with M and U.

Closes the shape (R - U) and plasticity (U - V) terms of the BERT-soft row of
Table 1, which so far only has M - U (F12). Four arms in ONE process per seed so
the three terms share seeds and sum to M - V:
  vanilla                        V  (reference, no SlowHeat)
  slowheat_magnitude_soft_b30    M  (selected units, soft beta 30)
  slowheat_uniform_soft_b30      U  (mean of the soft mask on every covered entry)
  slowheat_random_soft_b30       R  (same soft values as M, permuted across units)
Same config as F12 (scripts/run_confirm_bert_soft30.py): budget 0.50, FFN + attention,
magnitude criterion, 4 epochs/task. Device via --device (F12 ran on cpu; the
confirmatory run uses cuda, declared in the protocol). Fresh seed band 21.000.037 + 8.111k, k=0..19.
Protocol to be frozen in docs/protocols/confirmatory_t3b_bert_random_soft.md before any run.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

from experiments.bert_slowheat_diagnostic import DiagnosticCondition, run_diagnostic
from experiments.split_clinc150 import SplitCLINC150Config, load_clinc150_tasks

SEEDS = tuple(21_000_037 + 8_111 * k for k in range(20))
PAIRS = [('banking', 'credit_cards'), ('auto_and_commute', 'travel'), ('kitchen_and_dining', 'home'),
         ('small_talk', 'meta'), ('utility', 'work')]
CONDITIONS = (
    DiagnosticCondition("vanilla", "vanilla", 3.0, "soft"),
    DiagnosticCondition("slowheat_magnitude_soft_b30", "slowheat_ffn_attention", 30.0, "soft",
                        importance_criterion="magnitude"),
    DiagnosticCondition("slowheat_uniform_soft_b30", "slowheat_ffn_attention", 30.0, "uniform_soft",
                        importance_criterion="magnitude"),
    DiagnosticCondition("slowheat_random_soft_b30", "slowheat_ffn_attention", 30.0, "random_soft",
                        importance_criterion="magnitude"),
)
BUDGET = 0.5


def reorder(tasks, metadata, first: str, second: str):
    by_name = {t.domain: t for t in tasks}
    if first not in by_name or second not in by_name or first == second:
        raise SystemExit(f"bad pair {first} -> {second}; domains: {sorted(by_name)}")
    rest = [t for t in tasks if t.domain not in (first, second)]
    ordered = [by_name[first], by_name[second], *rest]
    meta = dict(metadata)
    meta["domain_order"] = [t.domain for t in ordered]
    meta["t3b_pair"] = [first, second]
    meta["t3b_protocol"] = "docs/protocols/confirmatory_t3b_bert_random_soft.md"
    return ordered, meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pair", nargs=2, required=True, metavar=("T1", "T2"))
    p.add_argument("--output-dir", default="results/t3b_bert_random_soft")
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS), help="smoke only")
    p.add_argument("--epochs-per-task", type=int, default=None, help="smoke only")
    p.add_argument("--device", default="cpu", help="cpu or cuda (protocol: cuda, one visible card)")
    a = p.parse_args()
    if tuple(a.pair) not in PAIRS:
        raise SystemExit(f"pair not in protocol: {a.pair}")
    base = SplitCLINC150Config(device=a.device, evaluate_test=False)
    if a.epochs_per_task is not None:
        base = replace(base, epochs_per_task=a.epochs_per_task)
    tasks, metadata = load_clinc150_tasks(base, include_test=False)
    tasks, metadata = reorder(tasks, metadata, *a.pair)
    config = replace(base, ffn_plasticity_budget=BUDGET, attention_plasticity_budget=BUDGET,
                     domain_order=tuple(metadata["domain_order"]))
    out = Path(a.output_dir) / f"{a.pair[0]}__{a.pair[1]}" / f"budget_{BUDGET:g}"
    t0 = time.time()
    run_diagnostic(config, tasks, metadata=metadata, seeds=a.seeds, output_dir=out,
                   conditions=CONDITIONS, resume=True)
    print(f"pair {a.pair[0]} -> {a.pair[1]} done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
