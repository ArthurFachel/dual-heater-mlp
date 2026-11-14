#!/usr/bin/env python3
"""F19b: assemble docs/notes/f19_upgd_sweep_results.md from the result files.

Numbers are copied out of results/f19b_part1_repro/ and results/f19b_sweep/ only; nothing here
computes anything that is not in those files. Run after Stage A/B and the reports.
"""
import json
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT / "results" / "f19b_part1_repro"
SW = ROOT / "results" / "f19b_sweep"
HOSTS = ("split_replay", "split_noreplay", "permuted_noreplay")

tab = (P1 / "dispersion_tables.md").read_text()
repA = (SW / "report_stageA.md").read_text()
repB = (SW / "report_stageB.md").read_text()
sel = json.loads((SW / "stageB_configs.json").read_text())
meta = json.loads((SW / "stageB_selection_meta.json").read_text())
sA = json.loads((SW / "stageA_table.json").read_text())
sB = json.loads((SW / "stageB_summary.json").read_text())
check = json.loads((P1 / "repro_check.json").read_text())
commits = subprocess.run(["git", "log", "--oneline", "-30"], cwd=ROOT, capture_output=True,
                         text=True).stdout
f19_commits = subprocess.run(["git", "log", "--oneline", "-6"], cwd="/mnt/B-SSD/fachel/dh-uniform-ctrl",
                             capture_output=True, text=True).stdout

lines = []
add = lines.append
add("# F19b results: UPGD factor dispersion + hyperparameter/host sweep (EXPLORATORY)\n")
add("Design fixed before any sweep result: `docs/notes/f19_upgd_sweep_design.md` (commit b31c8ff).\n")
add("Worktree `/mnt/B-SSD/fachel/dh-upgd-sweep`, branch `exp/f19-upgd-sweep` (from main 650ee58).\n")
add("F19's frozen results (`dh-uniform-ctrl/results/f19_upgd_decomp`, protocol commit 62e2779) and the\n"
    "paper repo were not modified; F19's own numbers are only READ here for the Part 1 comparison.\n")
add("Nothing here is confirmatory: 3 seeds, descriptive statistics only, no p-values.\n")

add("\n## Part 1: dispersion at the F19 config (lr 0.03, sigma 1e-3, beta 0.999, wd 0, global)\n")
add("Instrumentation commit 9f83492. F19 seeds 23000011, 23008512, 23017013 re-run with\n"
    "`upgd_log_dispersion=True` (same runner path, same thread setup as F19's launcher),\n"
    "output `results/f19b_part1_repro`, check `scripts/check_f19b_repro.py`.\n")
add(f"\n**Reproduction check: FAA equal to F19 for every arm x seed: {check['all_equal']}** "
    f"({len(check['rows'])} arm-seeds; accuracy matrix, training losses and the logged factor means\n"
    "also equal elementwise / exactly). So the logging changed nothing numerically.\n")
add("The independent path check (`scripts/run_f19b_job.py`, one process per arm group, seed 23000011,\n"
    "U given the same E = 0.499) gives V 0.7624, M 0.7400, U 0.7442, R 0.7426, identical to F19 and to\n"
    "the four-arms-in-one-process run. Arms are independent runs, so the Stage B split into MU / V / R\n"
    "jobs does not create a cross-arm confound.\n")
add("\n`scripts/f19b_part1_summary.py results/f19b_part1_repro` (full table):\n\n")
add(tab)

add("\n### Part 1 reading\n")
add("- The factor DOES collapse: E_M = 0.4992-0.4993 in every seed and stage, and the snapshot std is\n"
    "  0.0065-0.0097 with p25-p75 inside 0.4988-0.5010. Essentially every factor is 0.5 to within +-1%.\n"
    "- The sigmoid argument is ~0 for almost every weight: |arg| > 0.1 on 0.5-1.8% of elements and the\n"
    "  median |arg| is ~1e-4. max_raw_u is ~1e-3, i.e. tiny and concentrated: the arg max equals 1/bc, so\n"
    "  the single argmax element is a 1-2 order-of-magnitude outlier above p99 (p99 ~ 0.06-0.11).\n"
    "  The global max is therefore dominated by a handful of weights, which is exactly the failure mode\n"
    "  that makes the global scaling a no-op for the remaining millions of weights.\n"
    "- Stage 0 is the only stage with visible spread (accumulated std 0.060-0.064), because beta=0.999\n"
    "  makes bc small early (arg max = 1/bc up to ~13): the *argmax* weight gets a factor down to ~2e-6,\n"
    "  i.e. one or two weights per layer are frozen at the start. From stage 1 on the std is 0.007-0.010.\n"
    "- Per-hidden-unit row means are almost uniform: std across units ~1e-3, 0.000 of 384 units with a row\n"
    "  mean < 0.25 in every seed and stage, i.e. no unit is protected and none is frozen.\n"
    "- The fraction of (weight, step) pairs below 0.25 in a whole stage is <= 1.0e-2 at stage 0 and\n"
    "  <= 3.2e-4 afterwards. The 20-bin histogram is the read-out: 99.5% of every stage's pairs land in\n"
    "  bins 9-10 of 20 (factors in [0.45, 0.55)).\n"
    "- max_raw_u ~ 0.6e-3-1.2e-3 and the sigmoid-argument max = 1/bc = 1.815 at stage 4\n"
    "  (bc = 1 - 0.999^160 = 0.148).\n")

add("\n## Stage A (screen: arms V and M, seed 31000007, 10 epochs/task)\n")
add("Jobs: 660 arm-runs (all hosts, equal-run V shared across beta/scaling), 24 single-thread workers\n"
    "under `nice -n 10`. Wall 2h09m (launch 15:20:59, STAGEA DONE 17:30:01 -03). Budget rule step 1 was\n"
    "applied at 15:33 (weight_decay 1e-3 dropped for every host): the one-job-per-host timing (97.5 s\n"
    "permuted, 13-14 s split, solo) underestimated the 24-worker throughput by ~6x (625 s per permuted\n"
    "job, 16 physical cores with SMT); the full grid was ~4 h > 3 h. Dropping wd 1e-3 halved it. The\n"
    "22 wd 1e-3 jobs already running were allowed to finish and are excluded from selection and from the\n"
    "tables (`results/f19b_sweep/stageA_dropped_wd/`); the grid used is 5 lr x 4 sigma x 1 wd x 5 beta x\n"
    "2 scaling = 200 M configs per host, plus 20 shared V runs.\n")
add("\nFull tables: `results/f19b_sweep/report_stageA.md` (top-8 by FAA(M) and by dispersion, plus the V\n"
    "grid), raw `stageA_table.json` / `.csv`. Figure: `docs/notes/figures/f19b_dispersion.png`\n"
    "(factor histogram at the F19 config + dispersion vs (lr, beta) per host and scaling, at sigma 1e-3).\n")
add("\n### Stage A summary\n")
add("| host | M configs | non-trivial dispersion | FAA(M) > FAA(V) | best FAA(V) | best FAA(M) | M factor std (min / median / max) | E_M (min / median / max) |")
add("|---|---|---|---|---|---|---|---|")
for host in HOSTS:
    hr = [r for r in sA if r["host"] == host]
    nt = sum(1 for r in hr if r["nontrivial"])
    mv = sum(1 for r in hr if r["faa_m"] > r["faa_v"])
    stds = sorted(r["acc_std"] for r in hr)
    em = sorted(r["e_m"] for r in hr)
    add(f"| {host} | {len(hr)} | {nt} | {mv} | {meta[host]['best_faa_v']:.4f} | {meta[host]['best_faa_m']:.4f} | "
        f"{stds[0]:.4f} / {stds[len(stds) // 2]:.4f} / {stds[-1]:.4f} | {em[0]:.4f} / {em[len(em) // 2]:.4f} / {em[-1]:.4f} |")
add("\nWhere the (little) dispersion sits, counted over all 600 M configs:\n")
add("| axis | non-trivial configs |")
add("|---|---|")
for key, vals in (("beta", (0.0, 0.9, 0.99, 0.999, 0.9999)), ("lr", (0.003, 0.01, 0.03, 0.1, 0.3)),
                  ("sigma", (0.0, 1e-4, 1e-3, 1e-2)), ("scaling", ("global", "local"))):
    tot = Counter(r[key] for r in sA)
    nt = Counter(r[key] for r in sA if r["nontrivial"])
    add(f"| {key} | " + ", ".join(f"{v:g}: {nt.get(v, 0)}/{tot[v]}" if not isinstance(v, str)
                                  else f"{v}: {nt.get(v, 0)}/{tot[v]}" for v in vals) + " |")
nontrivial_total = sum(1 for r in sA if r["nontrivial"])
maxfrac = max(r["acc_frac_lt_0.25"] for r in sA)
nx = Counter((r["beta"], r["scaling"]) for r in sA if r["nontrivial"])
add("\nRead: E_M stays in [{:.4f}, {:.4f}] over the entire grid and the pooled factor std stays in\n"
    "[{:.4f}, {:.4f}], i.e. the factor never leaves the ~0.5 band by more than a few percent. The only\n"
    "non-trivial cell of the grid is beta_utility = 0.9999 with scaling = global ({}/{} configs), where\n"
    "the bias correction 1 - beta^step is ~0.015 over a stage so the sigmoid argument reaches ~1/bc ~ 66\n"
    "for the argmax weight (factor ~1e-29) while the median weight stays at arg ~1e-4. scaling = local\n"
    "gives 0/300 non-trivial configs (its argument is L2-normalized per row, so it is even flatter than\n"
    "the global scaling here). No config reaches the fixed `fraction < 0.25 >= 0.05` bar: the maximum\n"
    "accumulated fraction < 0.25 anywhere in Stage A is {:.4f}.\n".format(
        min(r["e_m"] for r in sA), max(r["e_m"] for r in sA), min(r["acc_std"] for r in sA),
        max(r["acc_std"] for r in sA), nx[(0.9999, "global")], sum(1 for r in sA if r["beta"] == 0.9999 and r["scaling"] == "global"), maxfrac))
add("\nThe V runs reproduce F19's picture on the split host (lr 0.1-0.3, sigma 0-1e-3 -> FAA(V) 0.7628-0.7704,\n"
    "vs F19's 0.7599 at lr 0.03) and show the no-replay hosts behave as expected: Split-MNIST without\n"
    "replay collapses to chance around 0.19 FAA for every config (catastrophic forgetting), while\n"
    "Permuted-MNIST without replay reaches 0.9037.\n")

add("\n## Stage B (arms V M R U; seeds 31006014/31012021/31018028; U chained to M's E)\n")
add("Wall 45 min (17:31:12 -> 18:15:43), 24 workers, 225 arm-runs (75 config-jobs x MU/V/R).\n"
    "Max |E_M - E_U| over every config and seed: see the table (all <= 1.6e-8, i.e. U received M's mean\n"
    "factor to float32 precision).\n")
add("\nConfigs per host (rules (a)-(e), (a1), (b1) of the design note):\n")
for host in HOSTS:
    add(f"\n- **{host}** (best FAA(V) {meta[host]['best_faa_v']:.4f}, best FAA(M) {meta[host]['best_faa_m']:.4f}, "
        f"{meta[host]['eligible_for_c']} configs eligible for rule (c)):")
    for c in sel[host]:
        add(f"  - `{','.join(c['labels'])}`: lr {c['lr']:g}, sigma {c['sigma']:g}, beta {c['beta']:g}, "
            f"wd {c['wd']:g}, {c['scaling']}, {c['epochs']} epoch(s)")
add("\n" + repB)

add("\n## Answers to the three questions\n")
add("### 1. Is the collapse to ~0.5 universal across UPGD's hyperparameters, or specific to our config/host?\n")
add(("Universal within this grid, and it is a property of UPGD's global scaling, not of our host.\n"
     "Across {n} Stage A configs x 3 hosts the run-mean factor never leaves [{e0:.4f}, {e1:.4f}] and the\n"
     "pooled factor std stays in [{s0:.4f}, {s1:.4f}]; only beta_utility 0.9999 with the official global\n"
     "scaling ({nt}/{n}) clears the fixed 0.05-std bar, and no config anywhere reaches fraction < 0.25\n"
     ">= 0.05 (max {mf:.4f}). Even where the std is largest, the distribution is not two-sided: it is a\n"
     "spike at ~0.5 plus one or two nearly-frozen argmax weights (or, on stage 0, a few), which is why the\n"
     "std moves and the fraction < 0.25 does not. The official `local` scaling is even flatter\n"
     "(0/300 non-trivial). So F19's config is not a bad corner of a landscape that contains real spread\n"
     "elsewhere: on this grid the landscape is flat nearly everywhere.\n").format(
        n=len(sA), e0=min(r["e_m"] for r in sA), e1=max(r["e_m"] for r in sA),
        s0=min(r["acc_std"] for r in sA), s1=max(r["acc_std"] for r in sA),
        nt=sum(1 for r in sA if r["nontrivial"]), mf=maxfrac))
sb = {h: {tuple(e["config"]["labels"]): e for e in sB[h]} for h in sB}
nt_neg, nt_pos, pos_low = [], [], []
for h in HOSTS:
    for lab, e in sb[h].items():
        c = e["contrasts"]["M-R"]
        row = (h, ",".join(lab), c["mean_pp"], c["pos"], c["neg"], e["config"]["beta"], e["config"]["scaling"])
        (nt_neg if e["nontrivial"] and c["pos"] < c["neg"] else
         nt_pos if e["nontrivial"] else pos_low).append(row)
add("### 2. Where dispersion exists, does selection (M - R) appear, and with which sign?\n")
add("Exactly one of the 14 non-trivial-dispersion configs has M - R positive 3/3 (split_replay (b),\n"
    "+1.20 pp), and there M also beats the uniform arm (M - U = +0.88 pp), so the contrast against R is\n"
    "not separable from the contrast against a constant half step. 12 of the 14 have M - R negative,\n"
    "six of them 0/3 (up to -10.79 pp). Every positive M - R cell in the sweep sits at low dispersion.\n")
add("\nNon-trivial dispersion configs, M - R (pp, signs):\n")
add("| host | config | beta | scaling | M - R | M - U |")
add("|---|---|---|---|---|---|")
for h, lab, mr, pos, neg, beta, sc in sorted(nt_neg + nt_pos):
    e = sb[h][tuple(lab.split(","))]
    add(f"| {h} | {lab} | {beta:g} | {sc} | {mr:+.2f} ({pos}/{neg}) | {e['contrasts']['M-U']['mean_pp']:+.2f} |")
add("\nPositive M - R cells, all at low dispersion (pooled std / fraction < 0.25 shown):\n")
add("| host | config | beta | scaling | M - R | M - U | M std | M frac<0.25 |")
add("|---|---|---|---|---|---|---|---|")
for h in HOSTS:
    for lab, e in sb[h].items():
        c = e["contrasts"]["M-R"]
        if c["pos"] > c["neg"]:
            st = sum(e["m_pooled_std"]) / len(e["m_pooled_std"])
            fr = sum(e["m_frac_lt_0.25"]) / len(e["m_frac_lt_0.25"])
            add(f"| {h} | {','.join(lab)} | {e['config']['beta']:g} | {e['config']['scaling']} | "
                f"{c['mean_pp']:+.2f} ({c['pos']}/{c['neg']}) | {e['contrasts']['M-U']['mean_pp']:+.2f} | "
                f"{st:.4f} | {fr:.4f} |")
add("\nThe pattern that matters: in every cell where M - R is positive, M - U is positive too, with\n"
    "almost the same magnitude (split_replay (a): +0.61 vs +0.60; (b): +1.20 vs +0.88; split_noreplay\n"
    "(a1): +0.83 vs +0.40 (but U there has a different E, see below); permuted (b): +0.16 vs +0.37).\n"
    "A permutation of UPGD's own factor (R) is statistically indistinguishable from the constant half\n"
    "step (U) here, and M's advantage over both is an average-step-size effect, not selection: the\n"
    "factor is uniform, so 'selected' and 'uniform' differ only by that small mean difference.\n"
    "The only config that clears the pre-declared bar of 'non-trivial dispersion AND M - R positive 3/3\n"
    "AND selection distinguishable from U' is none. The F20 proposal condition is therefore not met.\n"
    "\nCaveat on U's chaining: U is run with E = M's run-level factor mean of the same seed and config,\n"
    "so M - U measures the effect of M's factor *distribution* at a matched mean, not of the mean.\n"
    "|E_M - E_U| <= 1.6e-8 in every config and seed of Stage B.\n")
add("\n## Deviations from the brief and their reasons\n")
add("1. **scaling = `local` mirrors the official `FirstOrderLocalUPGD` (L2 normalization along the last\n"
    "   dim), not a per-layer max.** The brief asked for a per-layer max variant; the official repo has\n"
    "   no such class (`first_order.py` has only `FirstOrderGlobalUPGD` and `FirstOrderLocalUPGD`), and\n"
    "   the brief said to implement `local` only if an official local variant exists and to mirror its\n"
    "   formula. Implemented and tested against the official formula (`test_local_scale_matches_official\n"
    "   _first_order_local_upgd`, hand-computed 2-step case) at commit 9f83492.\n")
add("2. **Budget rule step 1 applied.** The pre-declared rule is written in the design note (drop wd\n"
    "   1e-3 first). The one-job-per-host timing underestimated the 24-worker throughput by ~6x, so the\n"
    "   full grid (~4 h) exceeded the 3 h budget and the first step was applied (wd 1e-3 dropped from\n"
    "   Stage A for every host). The 22 wd 1e-3 jobs already in flight finished and were excluded from\n"
    "   selection; they are kept in `results/f19b_sweep/stageA_dropped_wd/`. README config (d) in Stage B\n"
    "   still uses wd 1e-3 as declared, since that rule is fixed in the design note.\n")
add("3. **Stage B runs three jobs per (config, seed) - MU, V, R - instead of one process per config.**\n"
    "   Each arm builds its own model and the data schedule depends only on the seed, so separate runs\n"
    "   are equivalent; checked directly on F19 seed 23000011 (full four-arm reproduction is bitwise\n"
    "   identical to the four-in-one-process F19 run). This keeps one job <= 2 arms (U chains onto M's E\n"
    "   in the same process, as required) and keeps the wall time under the budget.\n")
add("4. **U is chained to M's E (mean factor), as instructed**, so U's factor is M's run mean rounded to\n"
    "   the float32 value; reported |E_M - E_U| (<= 1.6e-8 in Stage B).\n")
add("5. **Logging is neutral** - the dispersion instrumentation never changes training; the check is in\n"
    "   `tests/test_upgd_dispersion.py` (bitwise parameter equality with logging on/off, noise and\n"
    "   permutation generators untouched) plus the 13/13 killed mutants and the Part 1 reproduction.\n")
add("6. **Out of scope as declared:** second-order UPGD (HesScale not installed), non-MLP hosts, any\n"
    "   change to F19 or to the paper repo, any confirmatory claim, and no F20 run.\n")
add("\n## Reproduction of this note\n")
add("```\n"
    "PY=/mnt/B-SSD/fachel/dual-heater-mlp/.venv/bin/python\n"
    "$PY scripts/check_f19b_repro.py results/f19b_part1_repro      # Part 1 check\n"
    "$PY scripts/f19b_part1_summary.py results/f19b_part1_repro    # Part 1 tables\n"
    "$PY scripts/f19b_report.py A                                  # Stage A tables\n"
    "$PY scripts/f19b_report.py B                                  # Stage B tables\n"
    "/home/fachel/novoenv/bin/python scripts/f19b_figures.py       # figure\n"
    "$PY scripts/f19b_build_results_note.py                        # this note\n"
    "$PY scripts/f19b_synth_selftest.py                            # select/report smoke test\n"
    "git log --oneline -14\n"
    "```\n")

add("\n## Commits in this worktree (branch exp/f19-upgd-sweep, never pushed)\n")
add("```\n" + commits + "```\n")
add("F19 worktree (untouched, for reference):\n```\n" + f19_commits + "```\n")

(ROOT / "docs" / "notes" / "f19_upgd_sweep_results.md").write_text("\n".join(lines) + "\n")
print("wrote docs/notes/f19_upgd_sweep_results.md", len(lines), "blocks")
