"""F19 calibration table: applies the pre-written selection rule (docs/notes/f19_calibration.md)."""
import csv
import glob
import json
import statistics as st
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results/f19_calibration"
ARMS = ("replay_upgd_vanilla", "replay_upgd", "replay_upgd_uniform", "replay_upgd_random_fixed")
rows = []
for d in sorted(glob.glob(f"{ROOT}/lr*_s*/")):
    cell = d.rstrip("/").split("/")[-1]
    lr, s = cell[2:].split("_s")
    faa = {a: [] for a in ARMS}
    e = {a: [] for a in ARMS}
    seeds = []
    for f in sorted(glob.glob(f"{d}seed_*/summary.csv")):
        seeds.append(f.split("seed_")[1].split("/")[0])
        for r in csv.DictReader(open(f)):
            if r["method"] in faa:
                faa[r["method"]].append(float(r["final_average_accuracy"]))
        res = json.load(open(f.replace("summary.csv", "results.json")))
        for a in ARMS:
            e[a].append(res[a]["upgd_history"][-1]["factor_mean"])
    rows.append((float(lr), float(s), cell, seeds, faa, e))

print("| lr | sigma | n | FAA V | FAA M | FAA U(0.5) | FAA R | E_M | E_R |")
print("|---|---|---|---|---|---|---|---|---|")
for lr, s, cell, seeds, faa, e in rows:
    m = {a: st.mean(faa[a]) for a in ARMS}
    print(f"| {lr} | {s} | {len(seeds)} | {m[ARMS[0]]:.4f} | {m[ARMS[1]]:.4f} | {m[ARMS[2]]:.4f} | "
          f"{m[ARMS[3]]:.4f} | {st.mean(e[ARMS[1]]):.4f} | {st.mean(e[ARMS[3]]):.4f} |")
best = max(rows, key=lambda r: (round(st.mean(r[4][ARMS[0]]), 4), -r[0], -r[1]))
lr, s, cell, seeds, faa, e = best
print(f"\nRULE: best mean FAA(V) = {st.mean(faa[ARMS[0]]):.4f} at lr={lr} sigma={s} (seeds {seeds})")
print(f"E_M per seed: {[round(x, 6) for x in e[ARMS[1]]]}")
print(f"E_cal = {round(st.mean(e[ARMS[1]]), 3):.3f}  (mean {st.mean(e[ARMS[1]]):.6f})")
print(f"|E_M - E_R| per seed: {[round(abs(a - b), 6) for a, b in zip(e[ARMS[1]], e[ARMS[3]])]}")
