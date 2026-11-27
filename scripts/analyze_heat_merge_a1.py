"""Analise pre-registrada da emenda A1 do caminho B, Qwen2.5-1.5B.

Protocolo: goals/protocol_heat_merge_a1.md (emenda de goals/protocol_heat_merge.md).

Convencao de sinal FIXADA: diferenca crua ``braco1 - braco2``. Em
average_forgetting, NEGATIVO = braco1 esquece menos = favoravel. Em FAA,
POSITIVO = favoravel.

Primarios (Holm sobre 3, sinal exato bicaudal sobre as diferencas nao nulas):
  Q1  merge_heat - frozen_a_control  final_average_accuracy (favoravel > 0)
  Q2  merge_heat - frozen_a_control  average_forgetting     (favoravel < 0)
  Q3  merge_heat - merge_magnitude   average_forgetting     (favoravel < 0)

Validade antes do primario: V1 (5 bracos no mesmo manifesto), V2
(|merge_retained_mean - 0,85| <= 0,01 e retencao 1,0 na fronteira 0 em
merge_heat e merge_magnitude), V3 (calibracao resolvida em toda fronteira
>= 1 de merge_heat e merge_magnitude).
Parada: merge_heat abaixo do vanilla em FAA media encerra a linha.

Uso:
  python scripts/analyze_heat_merge_a1.py results/heat_merge_a1
  python scripts/analyze_heat_merge_a1.py --exploratory results/heat_merge_a1_calib
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics as st

ARMS = ("vanilla", "exact", "frozen_a_control", "merge_heat", "merge_magnitude")
MERGE_PAIRED = ("merge_heat", "merge_magnitude")
TARGET = 0.85
TOL = 0.01
T975 = {1: 12.706, 2: 4.303, 4: 2.776, 9: 2.262, 14: 2.145, 19: 2.093}
PRIMARY = (
    ("Q1", "merge_heat", "frozen_a_control", "final_average_accuracy", +1),
    ("Q2", "merge_heat", "frozen_a_control", "average_forgetting", -1),
    ("Q3", "merge_heat", "merge_magnitude", "average_forgetting", -1),
)
SECONDARY = (
    ("merge_heat", "merge_magnitude", "final_average_accuracy", +1),
    ("merge_magnitude", "frozen_a_control", "final_average_accuracy", +1),
    ("merge_magnitude", "frozen_a_control", "average_forgetting", -1),
    ("merge_heat", "exact", "final_average_accuracy", +1),
    ("merge_heat", "vanilla", "final_average_accuracy", +1),
    ("frozen_a_control", "vanilla", "final_average_accuracy", +1),
    ("exact", "frozen_a_control", "average_forgetting", -1),
)


def sign_p(ds: list[float]) -> float:
    nz = [d for d in ds if d != 0]
    n = len(nz)
    if n == 0:
        return 1.0
    k = sum(1 for d in nz if d > 0)
    k = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adjusted = [0.0] * len(ps)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[index]))
        adjusted[index] = running
    return adjusted


def ci(ds: list[float]) -> tuple[float, float]:
    n = len(ds)
    if n < 2:
        return (float("nan"), float("nan"))
    t = T975.get(n - 1, 1.96)
    half = t * st.stdev(ds) / math.sqrt(n)
    return (st.mean(ds) - half, st.mean(ds) + half)


def load(root: str) -> dict[int, dict[str, dict]]:
    by_seed: dict[int, dict[str, dict]] = {}
    for path in sorted(glob.glob(os.path.join(root, "seed_*", "manifest.json"))):
        manifest = json.load(open(path))
        seed = int(manifest["config"]["seed"])
        rows = {row["method"]: row for row in manifest["results"]}
        rows["_env"] = manifest.get("environment", {})
        rows["_commit"] = manifest.get("git_commit")
        by_seed[seed] = rows
    return by_seed


def validity(rows: dict[str, dict]) -> list[str]:
    problems = []
    missing = [arm for arm in ARMS if arm not in rows]
    if missing:
        problems.append(f"V1 faltam bracos {missing}")
        return problems
    for arm in MERGE_PAIRED:
        row = rows[arm]
        merges = row.get("merges") or []
        if not merges or abs(merges[0]["merge_retained"] - 1.0) > 1e-9:
            problems.append(f"V2 {arm}: fronteira 0 nao reteve 1,0")
        mean = row.get("merge_retained_mean")
        if mean is None or abs(mean - TARGET) > TOL:
            problems.append(f"V2 {arm}: merge_retained_mean={mean}")
    for arm in ("merge_heat", "merge_magnitude"):
        unsolved = [c["stage"] for c in rows[arm].get("calibration", []) if c.get("solved") != 1.0]
        # The last boundary's calibration is never used by a merge.
        unsolved = [s for s in unsolved if s < 9]
        if unsolved:
            problems.append(f"V3 {arm}: calibracao nao resolvida nas fronteiras {unsolved}")
    return problems


def contrast(valid, a, b, metric):
    return [valid[s][a][metric] - valid[s][b][metric] for s in sorted(valid)]


def favourable(ds, direction):
    return sum(1 for d in ds if d * direction > 0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--exploratory", action="store_true")
    args = parser.parse_args()

    by_seed = load(args.root)
    print(f"raiz: {args.root}  seeds encontradas: {len(by_seed)}")
    valid = {}
    for seed, rows in sorted(by_seed.items()):
        problems = validity(rows)
        card = rows["_env"].get("cuda_device")
        status = "OK" if not problems else "INVALIDA: " + "; ".join(problems)
        print(f"  seed {seed} [{card}] commit {str(rows['_commit'])[:8]}: {status}")
        if not problems:
            valid[seed] = rows
    n = len(valid)
    print(f"seeds validas: {n}")
    if n == 0:
        return

    print("\nmedias por braco (FAA | forgetting | BWT | retencao media | seg)")
    for arm in ARMS:
        faa = st.mean(valid[s][arm]["final_average_accuracy"] for s in valid)
        fgt = st.mean(valid[s][arm]["average_forgetting"] for s in valid)
        bwt = st.mean(valid[s][arm]["backward_transfer"] for s in valid)
        ret = [valid[s][arm].get("merge_retained_mean") for s in valid]
        ret_txt = f"{st.mean(ret):.4f}" if all(r is not None for r in ret) else "  -   "
        sec = st.mean(valid[s][arm]["wall_clock_seconds"] for s in valid)
        print(f"  {arm:14s} {faa:.4f} | {fgt:.4f} | {bwt:+.4f} | {ret_txt} | {sec:.0f}")

    label = "EXPLORATORIO (sem leitura inferencial)" if args.exploratory else "PRIMARIO"
    print(f"\n{label}: sinal exato bicaudal, Holm sobre 3")
    results = []
    for name, a, b, metric, direction in PRIMARY:
        ds = contrast(valid, a, b, metric)
        results.append((name, a, b, metric, direction, ds, sign_p(ds)))
    adjusted = holm([r[-1] for r in results])
    for (name, a, b, metric, direction, ds, p), p_holm in zip(results, adjusted):
        low, high = ci(ds)
        fav = favourable(ds, direction)
        ok = st.mean(ds) * direction > 0 and p_holm < 0.05
        verdict = "CONFIRMADO" if ok else "nao confirmado"
        print(
            f"  {name} {a} - {b} [{metric}]: media {st.mean(ds):+.4f} "
            f"IC95 t [{low:+.4f}; {high:+.4f}] a favor {fav}/{n} "
            f"p {p:.4g} p_Holm {p_holm:.4g} -> {verdict}"
        )

    print("\nSECUNDARIOS (descritivos, sem correcao)")
    for a, b, metric, direction in SECONDARY:
        ds = contrast(valid, a, b, metric)
        low, high = ci(ds)
        print(
            f"  {a} - {b} [{metric}]: {st.mean(ds):+.4f} [{low:+.4f}; {high:+.4f}] "
            f"a favor {favourable(ds, direction)}/{n} p {sign_p(ds):.4g}"
        )

    heat_faa = st.mean(valid[s]["merge_heat"]["final_average_accuracy"] for s in valid)
    van_faa = st.mean(valid[s]["vanilla"]["final_average_accuracy"] for s in valid)
    stop = heat_faa < van_faa
    print(
        f"\nPARADA (§E): FAA merge_heat {heat_faa:.4f} vs vanilla {van_faa:.4f} -> "
        + ("DISPARA, linha encerra" if stop else "nao dispara")
    )


if __name__ == "__main__":
    main()
