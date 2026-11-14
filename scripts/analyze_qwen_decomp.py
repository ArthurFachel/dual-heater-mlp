#!/usr/bin/env python3
"""Pre-declared analysis for docs/protocols/confirmatory_qwen_decomp_4arms.md (F18).

Usage: analyze_qwen_decomp.py [GLOB]   default results/f18_qwen_decomp_4arms/seed*/manifest.json
Needs scipy: run with /home/fachel/novoenv/bin/python.

Validation before the run (arms missing in the old bands are skipped, with a note):
  F14 glob (vanilla, reduced_lr, hard_b0.75): reproduces M - U +5.67 pp and U - V +1.60 pp.
  F17 glob (hard_b0.75, hard_random_fixed_b0.75): reproduces M - R +5.25 pp, 19/20.
"""
import glob, json, math, statistics as st, sys
from scipy import stats

V, U, M, R = "vanilla", "reduced_lr", "hard_b0.75", "hard_random_fixed_b0.75"
NAMES = {V: "V vanilla", U: "U reduced_lr (mean factor)", M: "M hard_b0.75", R: "R hard_random_fixed_b0.75"}

pat = sys.argv[1] if len(sys.argv) > 1 else "results/f18_qwen_decomp_4arms/seed*/manifest.json"
E, B, LRS, RMC = {}, {}, {}, {}
for f in sorted(glob.glob(pat)):
    m = json.load(open(f))
    for arm in m["families"]["0.75"]["arms"]:
        if arm["discarded"]:
            continue
        n, s = arm["arm"]["name"], m["seed"]
        E[(n, s)] = arm["endpoints"]
        B[(n, s)] = arm["boundaries"]
        LRS[(n, s)] = arm.get("learning_rate_scaled")
        RMC[(n, s)] = arm.get("registered_mask_count")
print(f"manifests: {pat}")
present = sorted({n for (n, _) in E})
print(f"braços presentes: {[NAMES.get(n, n) for n in present]}")
missing = [NAMES[n] for n in (V, U, M, R) if n not in present]
if missing:
    print(f"braços ausentes neste glob (contrastes que os usam são pulados): {missing}")


def seeds_of(*names):
    sets = [{s for (x, s) in E if x == n} for n in names]
    return sorted(set.intersection(*sets)) if sets else []


def contrast(a, b, k):
    ss = seeds_of(a, b)
    if len(ss) < 2:
        return None
    d = [E[(a, s)][k] - E[(b, s)][k] for s in ss]
    n = len(d); m = st.mean(d); h = stats.t.ppf(0.975, n - 1) * st.stdev(d) / math.sqrt(n)
    pos, nz = sum(x > 0 for x in d), sum(x != 0 for x in d)
    sp = stats.binomtest(pos, nz).pvalue if nz else 1.0
    return {"n": n, "mean": m, "lo": m - h, "hi": m + h,
            "p": stats.ttest_1samp(d, 0).pvalue, "pos": pos, "sp": sp, "seeds": ss}


# ---------- integridade (lida antes do primário; falha invalida, não se reinterpreta) ----------
print("\nINTEGRIDADE")
ss = seeds_of(V, U, M, R)
print(f"  seeds com os quatro braços: {len(ss)} {ss}")
bad = []
for s in (ss or seeds_of(M, R)):
    ok = True
    note = []
    if (M, s) in B and (R, s) in B:
        bm, br = B[(M, s)], B[(R, s)]
        ok &= len(bm) == len(br) and [x["protected_units"] for x in bm] == [x["protected_units"] for x in br]
        ok &= all(x["mask"] == "hard" for x in bm + br)
        ok &= all(x.get("random_fixed") is True for x in br)
        digests = [x["protected_digest"] for x in br]
        ok &= len(set(digests)) == 1                       # conjunto fixo para toda a run
        ok &= all(x["protected_digest"] != y["protected_digest"] for x, y in zip(bm, br))
        if not ok:
            note.append("máscara/contagem/digest de M e R")
    if (U, s) in LRS:
        ok &= RMC.get((U, s)) == 0 and B[(U, s)] == [] and LRS[(U, s)] is True
        if B[(U, s)]:
            note.append("U registrou máscara")
    if not ok:
        bad.append((s, note))
print("  OK: hard binário em M e R; mesma contagem protegida; conjunto fixo de R constante entre fronteiras e"
      " diferente do de M; U sem máscara e com lr escalado"
      if not bad else f"  FALHOU: {bad} -> RUN INVÁLIDA")

# ---------- primário ----------
print("\nPRIMÁRIO: seleção, retenção da tarefa 0, M - R(fixo), t pareado bicaudal, alfa 0,05, teste único")
c = contrast(M, R, "retention_first_task")
if c:
    verdict = ("CONFIRMADO" if (c["mean"] > 0 and c["p"] < 0.05)
               else "REFUTADO" if (c["lo"] <= 0 <= c["hi"] or c["mean"] <= 0) else "inconclusivo")
    print(f"  M - R: {100*c['mean']:+.2f} pp IC95 [{100*c['lo']:+.2f}; {100*c['hi']:+.2f}] p {c['p']:.2e}"
          f" a favor {c['pos']}/{c['n']} p sinal {c['sp']:.4f} -> {verdict}")

# ---------- secundários (descritivos, todos reportados) ----------
print("\nSECUNDÁRIOS (descritivos, sem correção; positivo = primeiro braço melhor)")
for k in ("retention_first_task", "final_average_accuracy", "acquisition_last_task"):
    print(f"  {k}")
    for a, b in ((U, V), (R, U), (M, R), (M, U), (M, V)):
        c = contrast(a, b, k)
        if c:
            print(f"    {a} - {b}: {100*c['mean']:+.2f} pp [{100*c['lo']:+.2f}; {100*c['hi']:+.2f}]"
                  f" {c['pos']}/{c['n']} p {c['p']:.3f}")
print("\n  decomposição da retenção da tarefa 0 (soma dos três termos = M - V)")
parts = {p: contrast(a, b, "retention_first_task") for p, (a, b) in
         (("plasticidade U - V", (U, V)), ("forma R - U", (R, U)), ("seleção M - R", (M, R)))}
tot = contrast(M, V, "retention_first_task")
if tot:
    acc = 0.0
    full = all(parts.values())
    for name, c in parts.items():
        if c:
            acc += c["mean"]
            share = f" ({100*c['mean']/tot['mean']:.0f}% do M - V)" if full and tot["mean"] else ""
            print(f"    {name}: {100*c['mean']:+.2f} pp{share}")
    print(f"    soma: {100*acc:+.2f} pp" + (f" vs M - V {100*tot['mean']:+.2f} pp" if full else " (parcial: faltam braços)"))

print("\n  médias por braço (retenção T0 / FAA / aquisição da última tarefa)")
for n in present:
    a = seeds_of(n)
    if a:
        print(f"    {NAMES.get(n, n)} (n {len(a)}): ret {st.mean(E[(n, s)]['retention_first_task'] for s in a):.4f}"
              f" FAA {st.mean(E[(n, s)]['final_average_accuracy'] for s in a):.4f}"
              f" aq {st.mean(E[(n, s)]['acquisition_last_task'] for s in a):.4f}")
