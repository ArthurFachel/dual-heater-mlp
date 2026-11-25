"""Analise pre-registrada da varredura de rank do exact em 1.5B.

Protocolo: goals/protocol_exact_rank15b.md.

Primario: average_forgetting, contraste pareado por seed
``exact - frozen_a_control`` em cada rank. Convencao de sinal FIXADA:
diferenca crua NEGATIVA = exact esquece MENOS = favoravel. Sinal exato
bicaudal sobre as diferencas nao nulas, Holm sobre a familia de 3 ranks.

Secundarios (familia propria, Holm sobre 3, nunca promovidos):
``frozen_a_control - vanilla`` e ``exact - vanilla`` em forgetting, e os
mesmos tres contrastes em FAA (positivo = favoravel no FAA).

Uso:
  python scripts/analyze_exact_rank15b.py results/exact_rank15b
  python scripts/analyze_exact_rank15b.py --flat results/scale15b   # validacao (S15, r=16)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics as st

T975 = {9: 2.262, 14: 2.145, 19: 2.093}
ARMS = ("vanilla", "frozen_a_control", "exact")


def sign_p(ds: list[float]) -> float:
    nz = [d for d in ds if d != 0]
    n = len(nz)
    if n == 0:
        return 1.0
    k = sum(1 for d in nz if d > 0)
    k = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def holm(ps: list[float]) -> list[float]:
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj, run = [0.0] * m, 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def load(directory: str) -> tuple[dict, dict]:
    out, devices = {}, {}
    for f in sorted(glob.glob(os.path.join(directory, "seed_*", "manifest.json"))):
        m = json.load(open(f))
        s = m["config"]["seed"]
        out[s] = {r["method"]: r for r in m["results"]}
        devices[s] = m["environment"]["cuda_device"]
        out[s]["_rank"] = m["config"]["rank"]
    return out, devices


def contrast(R: dict, a: str, b: str, key: str) -> dict:
    seeds = sorted(s for s in R if a in R[s] and b in R[s])
    ds = [R[s][a][key] - R[s][b][key] for s in seeds]
    n = len(ds)
    m = st.mean(ds)
    sd = st.stdev(ds) if n > 1 else float("nan")
    h = T975.get(n - 1, 1.96) * sd / math.sqrt(n)
    return {"n": n, "d": m, "sd": sd, "lo": m - h, "hi": m + h,
            "p": sign_p(ds), "pos": sum(d > 0 for d in ds), "neg": sum(d < 0 for d in ds)}


def fmt(c: dict, padj: float) -> str:
    return (f"d={c['d']:+.4f} sd={c['sd']:.4f} IC95=[{c['lo']:+.4f};{c['hi']:+.4f}] "
            f"pos={c['pos']}/{c['n']} neg={c['neg']}/{c['n']} sign_p={c['p']:.4f} p_Holm={padj:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--flat", action="store_true", help="root ja e o dir com seed_* (um rank so)")
    a = ap.parse_args()
    if a.flat:
        dirs = {"flat": a.root}
    else:
        dirs = {r: os.path.join(a.root, f"rank_{r}") for r in (16, 32, 64)}
    data = {}
    for label, d in dirs.items():
        R, dev = load(d)
        if not R:
            print(f"[{label}] sem manifests em {d}")
            continue
        ranks = {R[s]["_rank"] for s in R}
        cnt = {x: list(dev.values()).count(x) for x in sorted(set(dev.values()))}
        print(f"[{label}] {len(R)} seeds, rank(s) {sorted(ranks)}, placas {cnt}")
        data[label] = R

    labels = list(data)
    print("\nPRIMARIO: average_forgetting, exact - frozen_a_control (negativo = favoravel), Holm sobre os ranks")
    prim = {l: contrast(data[l], "exact", "frozen_a_control", "average_forgetting") for l in labels}
    adj = holm([prim[l]["p"] for l in labels])
    for l, p in zip(labels, adj):
        c = prim[l]
        verdict = "FAVORAVEL E SIGNIFICATIVO" if (c["d"] < 0 and p < 0.05) else (
            "DESFAVORAVEL E SIGNIFICATIVO" if (c["d"] > 0 and p < 0.05) else "nao significativo")
        print(f"  r={l}: {fmt(c, p)}  -> {verdict}")

    for key, note in (("average_forgetting", "negativo = favoravel"),
                      ("final_average_accuracy", "positivo = favoravel")):
        print(f"\nSECUNDARIO {key} ({note}), Holm sobre os ranks por contraste")
        for x, y in (("frozen_a_control", "vanilla"), ("exact", "vanilla"), ("exact", "frozen_a_control")):
            if key == "average_forgetting" and (x, y) == ("exact", "frozen_a_control"):
                continue
            cs = {l: contrast(data[l], x, y, key) for l in labels}
            ad = holm([cs[l]["p"] for l in labels])
            for l, p in zip(labels, ad):
                print(f"  r={l} {x} - {y}: {fmt(cs[l], p)}")

    print("\nMEDIAS POR BRACO (FAA / forgetting / segundos / E_sup)")
    for l in labels:
        R = data[l]
        row = []
        for arm in ARMS:
            vals = [R[s][arm] for s in R if arm in R[s]]
            faa = st.mean(v["final_average_accuracy"] for v in vals)
            fg = st.mean(v["average_forgetting"] for v in vals)
            sec = [v.get("wall_clock_seconds") for v in vals if v.get("wall_clock_seconds") is not None]
            es = [v.get("surface_plasticity") for v in vals if v.get("surface_plasticity") is not None]
            row.append(f"{arm} {faa:.4f}/{fg:.4f}/{(st.mean(sec) if sec else float('nan')):.0f}s/"
                       f"{(st.mean(es) if es else float('nan')):.3f}")
        print(f"  r={l}: " + " | ".join(row))


if __name__ == "__main__":
    main()
