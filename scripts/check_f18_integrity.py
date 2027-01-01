#!/usr/bin/env python3
"""F18 integrity supplement, committed before the first F18 manifest existed.

analyze_qwen_decomp.py (frozen in 3732c52) prints the integrity gate but does not
fail when fewer than 12 seeds have the four arms, when an arm is discarded, or when
the vanilla arm is misconfigured. This script checks exactly the gate already written
in docs/protocols/confirmatory_qwen_decomp_4arms.md, plus vanilla, and exits 1 on any
failure. It reads no endpoint. Run it BEFORE the analysis:
  python scripts/check_f18_integrity.py "results/f18_qwen_decomp_4arms/seed*/manifest.json"
"""
import glob, json, sys

SEEDS = set(range(700, 712))
ARMS = {"vanilla", "reduced_lr", "hard_b0.75", "hard_random_fixed_b0.75"}
pat = sys.argv[1] if len(sys.argv) > 1 else "results/f18_qwen_decomp_4arms/seed*/manifest.json"
errs, seen = [], {}
for f in sorted(glob.glob(pat)):
    m = json.load(open(f))
    s = m["seed"]
    arms = {a["arm"]["name"]: a for a in m["families"]["0.75"]["arms"]}
    seen[s] = arms
    if set(arms) != ARMS:
        errs.append(f"seed {s}: braços {sorted(arms)}")
        continue
    for name, a in arms.items():
        if a["discarded"]:
            errs.append(f"seed {s}: {name} descartado ({a.get('reason')})")
    v, u = arms["vanilla"], arms["reduced_lr"]
    if v["registered_mask_count"] != 0 or v["boundaries"] or v["learning_rate_scaled"]:
        errs.append(f"seed {s}: vanilla com máscara ou lr escalado")
    if u["registered_mask_count"] != 0 or u["boundaries"] or not u["learning_rate_scaled"]:
        errs.append(f"seed {s}: reduced_lr com máscara ou sem lr escalado")
    if abs(u["learning_rate"] - 0.75 * v["learning_rate"]) > 1e-12:
        errs.append(f"seed {s}: lr do U {u['learning_rate']} != 0,75 x {v['learning_rate']}")
    bm, br = arms["hard_b0.75"]["boundaries"], arms["hard_random_fixed_b0.75"]["boundaries"]
    if len(bm) != 9 or len(br) != 9:
        errs.append(f"seed {s}: fronteiras M {len(bm)} R {len(br)} (esperado 9)")
    if [x["protected_units"] for x in bm] != [x["protected_units"] for x in br]:
        errs.append(f"seed {s}: contagem protegida difere entre M e R")
    if not all(x["mask"] == "hard" for x in bm + br):
        errs.append(f"seed {s}: máscara não dura")
    if not all(x.get("random_fixed") is True for x in br) or len({x["protected_digest"] for x in br}) != 1:
        errs.append(f"seed {s}: conjunto de R não fixo")
    if any(x["protected_digest"] == y["protected_digest"] for x, y in zip(bm, br)):
        errs.append(f"seed {s}: R igual a M em alguma fronteira")
missing = sorted(SEEDS - set(seen))
extra = sorted(set(seen) - SEEDS)
if missing: errs.append(f"seeds sem manifest: {missing}")
if extra: errs.append(f"seeds fora da banda: {extra}")
print(f"manifests: {len(seen)}/12")
print("INTEGRIDADE F18: OK" if not errs else "INTEGRIDADE F18: FALHOU -> RUN INVÁLIDA\n  " + "\n  ".join(errs))
sys.exit(1 if errs else 0)
