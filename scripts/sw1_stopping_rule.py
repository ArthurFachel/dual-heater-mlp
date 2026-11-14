#!/usr/bin/env python3
"""SW1 stopping-rule monitor (rewritten for clarity after a silent-return bug).

Drops low-priority cells if the projected wall would exceed --budget hours from the
first launch, using the pool's own measured job costs and throughput. Writes
<root>/skip_cells (one "<setting> <cell>" per line) and logs every decision with the
arithmetic to <root>/stopping_rule.log. Order of what to drop: budget 0.1 cells
(permuted, split beta 30, split beta 3), then split beta 3 cells.

  --status   print the numbers and exit without writing anything
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_sw1_budget_sweep import ordered_cells, planned_jobs  # noqa: E402

MEASURED = {("split", "base"): 180.0, ("split", "beta30_p0.25"): 725.0,
            ("permuted", "base"): 300.0, ("permuted", "p0.25"): 1500.0}
DROPPABLE = ["permuted p0.1", "split beta30_p0.1", "split beta3_p0.1",
             "split beta3_p0.75", "split beta3_p0.5", "split beta3_p0.25"]


def proxy(setting: str, cell: str) -> float:
    if cell == "base":
        return MEASURED[("split", "base")] if setting == "split" else MEASURED[("permuted", "base")]
    return MEASURED[("split", "beta30_p0.25")] if setting == "split" else MEASURED[("permuted", "p0.25")]


def evaluate(root: Path, budget: float) -> dict:
    events = [json.loads(x) for x in (root / "pool_log.jsonl").read_text().splitlines() if x.strip()]
    start = next((e for e in events if e["event"] == "pool_start"), None)
    if start is None:
        return {"ready": False, "why": "no pool_start yet"}
    elapsed = time.time() - time.mktime(time.strptime(start["t"], "%Y-%m-%dT%H:%M:%S"))
    ends = [e for e in events if e["event"] == "job_end" and e["ok"]]
    core_s = sum(e["wall_s"] for e in ends)
    throughput = core_s / max(elapsed, 1.0)
    allowed = next((e["allowed"] for e in reversed(events) if e["event"] == "allowed"), 1)
    throughput = max(throughput, 0.5 * max(allowed, 1))
    done = {(e["job"][0], e["job"][1]) for e in ends}
    skip = set()
    if (root / "skip_cells").is_file():
        skip = {tuple(x.split()) for x in (root / "skip_cells").read_text().split() if x}
    cost = {}
    for setting, cell in ordered_cells():
        seen = [e["wall_s"] for e in ends if (e["job"][0], e["job"][1]) == (setting, cell)]
        cost[(setting, cell)] = sum(seen) / len(seen) if seen else proxy(setting, cell)
    counts = {}
    for setting, cell, _ in planned_jobs():
        counts[(setting, cell)] = counts.get((setting, cell), 0) + 1
    remaining = [(s, c) for s, c in ordered_cells() if (s, c) not in done and (s, c) not in skip]
    work = sum(cost[c] * counts[c] for c in remaining)
    left = budget - elapsed
    return {"ready": len(ends) >= 6 and elapsed >= 3600, "why": "needs >=6 finished jobs and >=1 h",
            "elapsed": elapsed, "jobs": len(ends), "throughput": throughput, "allowed": allowed,
            "remaining": remaining, "cost": cost, "counts": counts, "work": work,
            "projected": work / max(throughput, 0.01), "left": left}


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--root", default="results/sw1_budget_sweep")
    a.add_argument("--budget", type=float, default=6 * 3600)
    a.add_argument("--tick", type=float, default=600)
    a.add_argument("--once", action="store_true")
    a.add_argument("--status", action="store_true")
    args = a.parse_args()
    root = Path(args.root)

    def note(text):
        with (root / "stopping_rule.log").open("a") as handle:
            handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {text}\n")

    while True:
        info = evaluate(root, args.budget)
        if not info.get("ready", False):
            print(f"NOT READY ({info.get('why')}): {info}")
            if args.once or args.status:
                return
            time.sleep(args.tick)
            continue
        print(f"elapsed {info['elapsed']/3600:.2f} h, {info['jobs']} jobs, throughput "
              f"{info['throughput']:.2f} core-s/s (allowed {info['allowed']}), "
              f"projected {info['projected']/3600:.2f} h vs left {info['left']/3600:.2f} h, "
              f"remaining {info['remaining']}")
        if args.status:
            return
        if info["projected"] <= info["left"]:
            note(f"WITHIN BUDGET: elapsed {info['elapsed']/3600:.2f} h, projected "
                 f"{info['projected']/3600:.2f} h <= left {info['left']/3600:.2f} h "
                 f"(throughput {info['throughput']:.2f} core-s/s, allowed {info['allowed']})")
            if args.once:
                return
            time.sleep(args.tick)
            continue
        remaining, work = list(info["remaining"]), info["work"]
        dropped = []
        for label in DROPPABLE:
            setting, cell = label.split()
            if (setting, cell) not in remaining:
                continue
            dropped.append(label)
            work -= info["cost"][(setting, cell)] * info["counts"][(setting, cell)]
            if work / max(info["throughput"], 0.01) <= info["left"]:
                break
        if dropped:
            (root / "skip_cells").write_text("\n".join(dropped) + "\n")
            note(f"DROP {dropped}: elapsed {info['elapsed']/3600:.2f} h, projected "
                 f"{info['projected']/3600:.2f} h > left {info['left']/3600:.2f} h, "
                 f"after drop {work / max(info['throughput'], 0.01)/3600:.2f} h "
                 f"(throughput {info['throughput']:.2f} core-s/s, allowed {info['allowed']})")
        else:
            note(f"NO-FIT: elapsed {info['elapsed']/3600:.2f} h, projected "
                 f"{info['projected']/3600:.2f} h > left {info['left']/3600:.2f} h, "
                 f"nothing left to drop")
        if args.once:
            return
        time.sleep(args.tick)


if __name__ == "__main__":
    main()
