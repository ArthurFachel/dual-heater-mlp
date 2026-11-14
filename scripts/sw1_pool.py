#!/usr/bin/env python3
"""SW1 CPU worker pool: one subprocess per (setting, cell, seed), load-aware.

Workers run `nice -n 10` with OMP/MKL_NUM_THREADS=1 and CUDA_VISIBLE_DEVICES="".
Before each launch it measures the CPU used by every process NOT in this pool
(utime+stime deltas from /proc over the last tick) and keeps
    own workers + other load <= --cap   (default 28 cores)
and own workers <= --max-workers (or the integer in <root>/max_workers, read live).
A file <root>/STOP stops new launches (running jobs finish). A file
<root>/skip_cells ("<setting> <cell>" per line) drops those cells' pending jobs
(stopping rule of the design note). Jobs whose
results.json exists are skipped; a failed job is retried once. Events go to
<root>/pool_log.jsonl, per-job stdout/stderr to <root>/logs/.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_sw1_budget_sweep import (  # noqa: E402
    ANCHOR_PERMUTED_SEEDS,
    ANCHOR_SPLIT_SEEDS,
    planned_jobs,
    results_path,
)

PY = "/mnt/B-SSD/fachel/dual-heater-mlp/.venv/bin/python"
HZ = os.sysconf("SC_CLK_TCK")


def anchor_jobs() -> list[tuple[str, str, int]]:
    jobs = [("split", c, s) for s in ANCHOR_SPLIT_SEEDS for c in ("base", "beta30_p0.25")]
    jobs += [("permuted", c, s) for s in ANCHOR_PERMUTED_SEEDS for c in ("base", "p0.25")]
    return jobs


def _cpu_ticks() -> dict[int, int]:
    ticks = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as handle:
                fields = handle.read().rsplit(")", 1)[1].split()
            ticks[int(entry)] = int(fields[11]) + int(fields[12])
        except (OSError, IndexError, ValueError):
            continue
    return ticks


def _descendants(roots: set[int]) -> set[int]:
    parents = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                with open(f"/proc/{entry}/stat") as handle:
                    parents[int(entry)] = int(handle.read().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
    found, frontier = set(roots), set(roots)
    while frontier:
        frontier = {pid for pid, ppid in parents.items() if ppid in frontier} - found
        found |= frontier
    return found


class LoadMeter:
    def __init__(self) -> None:
        self.last, self.time = _cpu_ticks(), time.monotonic()

    def other_cores(self, own_roots: set[int]) -> float:
        now, t = _cpu_ticks(), time.monotonic()
        own = _descendants(own_roots) | {os.getpid()}
        delta = sum(max(0, v - self.last.get(pid, v)) for pid, v in now.items() if pid not in own)
        cores = delta / HZ / max(t - self.time, 1e-3)
        self.last, self.time = now, t
        return cores


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/sw1_budget_sweep")
    p.add_argument("--anchor", action="store_true", help="run the T3c anchor jobs instead")
    p.add_argument("--max-workers", type=int, default=12)
    p.add_argument("--cap", type=float, default=28.0)
    p.add_argument("--tick", type=float, default=20.0)
    p.add_argument("--only", nargs="*", default=None, help="restrict to these cells")
    a = p.parse_args()
    root = Path(a.root)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    log_path = root / "pool_log.jsonl"

    def log(**event):
        event["t"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with log_path.open("a") as handle:
            handle.write(json.dumps(event) + "\n")

    jobs = anchor_jobs() if a.anchor else planned_jobs()
    if a.only:
        jobs = [j for j in jobs if j[1] in a.only]
    pending = [j for j in jobs if not results_path(root, *j).is_file()]
    log(event="pool_start", planned=len(jobs), pending=len(pending), cap=a.cap,
        max_workers=a.max_workers, pid=os.getpid())
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="", PYTHONPATH=".:src")
    running: dict[int, tuple[subprocess.Popen, tuple, float]] = {}
    attempts: dict[tuple, int] = {}
    meter = LoadMeter()
    window: list[float] = []
    time.sleep(2.0)
    last_allowed = None
    while pending or running:
        for pid, (proc, job, started) in list(running.items()):
            if proc.poll() is None:
                continue
            del running[pid]
            ok = proc.returncode == 0 and results_path(root, *job).is_file()
            log(event="job_end", job=list(job), rc=proc.returncode, ok=ok,
                wall_s=round(time.monotonic() - started, 1))
            if not ok and attempts[job] < 2:
                pending.insert(0, job)
        # F19b turns jobs over constantly; a single tick can catch it between jobs
        # and under-read its load. Use the max over the last 6 ticks (~2 min).
        window.append(meter.other_cores({pid for pid in running}))
        del window[:-6]
        other = max(window)
        cap_workers = a.max_workers
        override = root / "max_workers"
        if override.is_file():
            try:
                cap_workers = int(override.read_text().strip())
            except ValueError:
                pass
        allowed = max(0, min(cap_workers, int(a.cap - other)))
        if allowed != last_allowed:
            log(event="allowed", allowed=allowed, other_cores=round(other, 1),
                running=len(running))
            last_allowed = allowed
        skip_file = root / "skip_cells"  # stopping rule: lines "<setting> <cell>"
        if skip_file.is_file():
            skip = {tuple(x.split()) for x in skip_file.read_text().splitlines() if x.strip()}
            dropped = [j for j in pending if (j[0], j[1]) in skip]
            if dropped:
                pending = [j for j in pending if (j[0], j[1]) not in skip]
                log(event="skipped_by_stopping_rule", jobs=[list(j) for j in dropped])
        stop = (root / "STOP").is_file()
        started_now = 0
        # at most 4 launches per tick so the load measurement can catch up
        while pending and not stop and len(running) < allowed and started_now < 4:
            job = pending.pop(0)
            if results_path(root, *job).is_file():
                continue
            attempts[job] = attempts.get(job, 0) + 1
            setting, cell, seed = job
            out = open(root / "logs" / f"{setting}_{cell}_{seed}.log", "a")
            cmd = ["nice", "-n", "10", PY, "scripts/run_sw1_budget_sweep.py",
                   "--setting", setting, "--cell", cell, "--seed", str(seed),
                   "--output-root", str(root)]
            proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env,
                                    stdin=subprocess.DEVNULL)
            running[proc.pid] = (proc, job, time.monotonic())
            log(event="job_start", job=list(job), attempt=attempts[job], pid=proc.pid)
            started_now += 1
        if stop and not running:
            log(event="pool_stopped", pending=len(pending))
            return
        time.sleep(a.tick)
    log(event="pool_done")


if __name__ == "__main__":
    main()
