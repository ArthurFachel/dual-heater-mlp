#!/usr/bin/env python3
"""F19b queue (exploratory): Stage A screen / Stage B decomposition, N parallel 1-thread workers.

Design: docs/notes/f19_upgd_sweep_design.md. Resumable: a job whose JSON exists is skipped.
  python scripts/f19b_queue.py --stage A --workers 24 [--drop wd sigma0 lr0.003] [--dry]
  python scripts/f19b_queue.py --stage B --workers 24   (needs results/f19b_sweep/stageB_configs.json)
  python scripts/f19b_queue.py --stage time --host permuted_noreplay   (one M arm-run, timing only)
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "f19b_sweep"
PY = "/mnt/B-SSD/fachel/dual-heater-mlp/.venv/bin/python"
HOSTS = ("permuted_noreplay", "split_replay", "split_noreplay")  # longest first
LRS = (0.003, 0.01, 0.03, 0.1, 0.3)
SIGMAS = (0.0, 1e-4, 1e-3, 1e-2)
BETAS = (0.0, 0.9, 0.99, 0.999, 0.9999)
WDS = (0.0, 1e-3)
SCALINGS = ("global", "local")
SEED_A = 31000007
SEEDS_B = [31000007 + 6007 * k for k in (1, 2, 3)]
TIMING_SEED = 1  # timing run only; its output is deleted unread


def grid(drop):
    lrs = [x for x in LRS if not ("lr0.003" in drop and x == 0.003)]
    sig = [x for x in SIGMAS if not ("sigma0" in drop and x == 0.0)]
    wds = [x for x in WDS if not ("wd" in drop and x == 1e-3)]
    return lrs, sig, wds


def tag(lr, sigma, wd, beta=None, scaling=None, epochs=10):
    s = f"lr{lr:g}_s{sigma:g}_wd{wd:g}"
    if beta is not None:
        s += f"_b{beta:g}_{scaling}"
    return s + f"_e{epochs}"


def job(host, *, lr, sigma, beta, wd, scaling, epochs, seed, arms, out):
    return {"host": host, "lr": lr, "sigma": sigma, "beta": beta, "wd": wd, "scaling": scaling,
            "epochs": epochs, "seed": seed, "arms": arms, "out": str(out)}


def stage_a_jobs(drop):
    lrs, sig, wds = grid(drop)
    jobs = []
    for host in HOSTS:
        d = OUT / "stageA" / host
        for lr, s, wd in itertools.product(lrs, sig, wds):
            jobs.append(job(host, lr=lr, sigma=s, beta=0.999, wd=wd, scaling="global", epochs=10,
                            seed=SEED_A, arms="V", out=d / f"V_{tag(lr, s, wd)}.json"))
            for b, sc in itertools.product(BETAS, SCALINGS):
                jobs.append(job(host, lr=lr, sigma=s, beta=b, wd=wd, scaling=sc, epochs=10,
                                seed=SEED_A, arms="M", out=d / f"M_{tag(lr, s, wd, b, sc)}.json"))
    return jobs


def stage_b_jobs():
    sel = json.loads((OUT / "stageB_configs.json").read_text())
    jobs = []
    for host in HOSTS:
        for c in sel[host]:
            for seed in SEEDS_B:
                # three jobs per (config, seed) so no job chains more than 2 arms: V, M then
                # U (U chained to M's E in the same process), R. Arms are independent runs
                # (each builds its own model; schedules depend only on the seed).
                for arms in ("MU", "V", "R"):
                    out = OUT / "stageB" / host / f"{c['id']}__seed{seed}__{arms}.json"
                    jobs.append(job(host, lr=c["lr"], sigma=c["sigma"], beta=c["beta"], wd=c["wd"],
                                    scaling=c["scaling"], epochs=c["epochs"], seed=seed, arms=arms,
                                    out=out))
    return jobs


def run(j, log):
    if Path(j["out"]).is_file():
        return "skip", 0.0
    cmd = ["nice", "-n", "10", PY, "scripts/run_f19b_job.py", "--host", j["host"],
           "--lr", repr(j["lr"]), "--sigma", repr(j["sigma"]), "--beta", repr(j["beta"]),
           "--wd", repr(j["wd"]), "--scaling", j["scaling"], "--epochs", str(j["epochs"]),
           "--seed", str(j["seed"]), "--arms", j["arms"], "--out", j["out"]]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONPATH=".:src")
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    dt = time.time() - t0
    status = "ok" if r.returncode == 0 else f"FAIL{r.returncode}"
    with open(log, "a") as fh:
        fh.write(json.dumps({"t": time.strftime("%H:%M:%S"), "status": status, "sec": round(dt, 1),
                             "out": j["out"], "tail": r.stdout.strip()[-200:] if status == "ok"
                             else (r.stderr.strip()[-1500:])}) + "\n")
    return status, dt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("A", "B", "time"), required=True)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--drop", nargs="*", default=[])
    p.add_argument("--host", default=None)
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    assert a.workers <= 24, "N must be <= 24"
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "time":
        out = OUT / "_timing" / f"{a.host}.json"
        j = job(a.host, lr=0.03, sigma=1e-3, beta=0.999, wd=0.0, scaling="global", epochs=10,
                seed=TIMING_SEED, arms="M", out=out)
        status, dt = run(j, OUT / "_timing" / "timing.log")
        print(json.dumps({"host": a.host, "status": status, "seconds": round(dt, 1)}))
        return
    jobs = stage_a_jobs(a.drop) if a.stage == "A" else stage_b_jobs()
    pending = [j for j in jobs if not Path(j["out"]).is_file()]
    print(f"stage {a.stage}: {len(jobs)} jobs, {len(pending)} pending, drop={a.drop}", flush=True)
    if a.dry:
        return
    log = OUT / f"stage{a.stage}_queue.log"
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda j: run(j, log), pending))
    fails = sum(1 for s, _ in res if s.startswith("FAIL"))
    print(f"stage {a.stage} done: {len(res)} run, {fails} failed, wall {time.time() - t0:.0f}s",
          flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
