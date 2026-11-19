#!/usr/bin/env python3
"""QLM analysis (goals/protocol_qlm_exact_on_pm_seeds.md).

Pairs the new `exact` (M) manifests with the plasticity-matched (PM) manifests
(V = vanilla, U = lr_control, R = frozen_a_control) seed by seed.

Primary: M - U on FAA, exact two-sided sign test + paired t 95% CI.
Secondary (descriptive): M - R, M - V on FAA; all four endpoints.

--validate swaps M for frozen_a_control from PM; must reproduce pm.FL.faa
(+0.0992, 10 positive) before the run is launched.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
from pathlib import Path

PM_DIR = Path("/mnt/B-SSD/fachel/dual-heater-mlp/results/plasticity_matched")
QLM_DIR = Path("results/qlm_exact_pm_seeds")
SEEDS = (6000003, 6025019, 6050029, 6075041, 6100057,
         6125069, 6150077, 6175091, 6200107, 6225119)
T975 = {9: 2.2621571627982053, 11: 2.200985160082949, 19: 2.093024054408263}


def endpoints(r: dict) -> dict:
    m = r["accuracy_matrix"]
    return {"ret": m[-1][0], "acq": m[-1][-1],
            "fgt": r["average_forgetting"], "faa": r["final_average_accuracy"]}


def arms_of(path: Path) -> tuple[dict, dict]:
    man = json.loads((path / "manifest.json").read_text())
    return {r["method"]: endpoints(r) for r in man["results"]}, man


def sign_p(diffs: list[float]) -> tuple[int, int, float]:
    pos = sum(d > 0 for d in diffs)
    neg = sum(d < 0 for d in diffs)
    n = pos + neg
    k = min(pos, neg)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return pos, neg, p


def describe(diffs: list[float]) -> dict:
    n = len(diffs)
    mean = st.mean(diffs)
    half = T975[n - 1] * st.stdev(diffs) / math.sqrt(n)
    pos, neg, p = sign_p(diffs)
    return {"n": n, "mean": mean, "ci95": [mean - half, mean + half],
            "n_positive": pos, "n_negative": neg, "p_sign": p,
            "per_seed": diffs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qlm-dir", type=Path, default=QLM_DIR)
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()

    rows = {}
    for s in SEEDS:
        pm, man = arms_of(PM_DIR / f"seed_{s}")
        assert man["config"]["seed"] == s
        if a.validate:
            m = pm["frozen_a_control"]
        else:
            q, qman = arms_of(a.qlm_dir / f"seed_{s}")
            assert qman["config"]["seed"] == s
            for k in ("tasks", "train_per_class", "eval_per_class", "max_length", "batch_size",
                      "epochs_per_task", "learning_rate", "rank", "alpha", "slow_strength",
                      "plasticity_budget", "hard", "leak_combination"):
                assert qman["config"][k] == man["config"][k], (s, k)
            assert qman["config"]["target_plasticity"] == 0.85
            assert qman["data"]["dataset_fingerprints"] == man["data"]["dataset_fingerprints"], s
            m = q["exact"]
        rows[s] = {"V": pm["vanilla"], "U": pm["lr_control"], "R": pm["frozen_a_control"], "M": m}

    out = {"protocol": "goals/protocol_qlm_exact_on_pm_seeds.md",
           "mode": "validate (M := frozen_a_control)" if a.validate else "run",
           "seeds": list(SEEDS), "means": {}, "contrasts": {}}
    for arm in "VURM":
        out["means"][arm] = {ep: st.mean(rows[s][arm][ep] for s in SEEDS)
                             for ep in ("ret", "acq", "fgt", "faa")}
    for ep in ("ret", "acq", "fgt", "faa"):
        for c, (x, y) in {"M-U": ("M", "U"), "M-R": ("M", "R"), "M-V": ("M", "V")}.items():
            out["contrasts"][f"{c}.{ep}"] = describe([rows[s][x][ep] - rows[s][y][ep] for s in SEEDS])
    prim = out["contrasts"]["M-U.faa"]
    out["primary"] = {"contrast": "M-U", "endpoint": "faa", **{k: prim[k] for k in
                      ("mean", "ci95", "n_positive", "n_negative", "p_sign")},
                      "confirmed": prim["mean"] > 0 and prim["p_sign"] < 0.05}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
