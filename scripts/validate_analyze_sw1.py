#!/usr/bin/env python3
"""SW1 analysis validation: analyze_sw1's terms, computed on T3c's own files for the
3 anchor seeds, must equal analyze_t3c.py's secondaries (and primary M-R) for those seeds.
Usage: validate_analyze_sw1.py <t3c_subset_split> <t3c_subset_permuted>
(directories holding only the anchor seeds' seed_* dirs).
"""
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analyze_sw1 import cell_stats, families, roles  # noqa: E402
import json  # noqa: E402

split, perm = map(Path, sys.argv[1:3])
out = subprocess.run([sys.executable, "scripts/analyze_t3c.py", str(split), str(perm)],
                     capture_output=True, text=True, check=True).stdout
NAMES = {"shape R - U": "R-U", "plasticity U - B": "U-B", "M - U (replication)": "M-U", "M - B": "M-B"}
ref = {}
for line in out.splitlines():
    m = re.match(r"\s+(MLP-\S+(?: \S+)?)\s+(.+?): ([+-]\d+\.\d\d) pp \[([+-]\d+\.\d\d); ([+-]\d+\.\d\d)\] (\d+)/(\d+)", line)
    if m and m.group(2) in NAMES:
        ref[(m.group(1).strip(), NAMES[m.group(2)])] = m.group(3, 4, 5, 6, 7)
    m = re.match(r"\s+(MLP-\S+(?: \S+)?)\s+([+-]\d+\.\d\d) pp IC95 \[([+-]\d+\.\d\d); ([+-]\d+\.\d\d)\] p \S+ Holm \S+ (\d+)/(\d+)", line)
    if m:
        ref[(m.group(1).strip(), "M-R")] = m.group(2, 3, 4, 5, 6)
bad = checked = 0
for label, setting, base, cells in families():
    root = split if setting == "split" else perm
    runs = {int(d.name.split("_")[1]): json.load(open(d / "results.json")) for d in root.glob("seed_*")}
    r = cell_stats(runs, runs, roles(setting, base, "30" if setting == "split" else "-", "0.25"))
    for name in ("U-B", "R-U", "M-R", "M-U", "M-B"):
        m, lo, hi, k, n = r["terms"][name]
        mine = (f"{100*m:+.2f}", f"{100*lo:+.2f}", f"{100*hi:+.2f}", str(k), str(n))
        theirs = ref.get((label, name))
        ok = theirs == mine
        checked += 1
        bad += not ok
        print(f"{'OK  ' if ok else 'DIFF'} {label:24s} {name}: analyze_sw1 {mine} analyze_t3c {theirs}")
print(f"\n{checked - bad}/{checked} terms identical -> {'VALID' if bad == 0 else 'INVALID'}")
sys.exit(1 if bad else 0)
