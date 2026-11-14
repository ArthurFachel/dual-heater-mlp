# F19b design: UPGD factor dispersion + hyperparameter/host sweep (EXPLORATORY)

Written and committed BEFORE any sweep result (Stage A or B) was produced or read.
Status: exploratory. Nothing here changes F19 (confirmatory, frozen, REFUTED:
M - R = -0.24 pp [-0.37; -0.11]); F19's results, protocol and the paper repo are untouched.
Worktree `/mnt/B-SSD/fachel/dh-upgd-sweep`, branch `exp/f19-upgd-sweep` (from main 650ee58).
Instrumentation commit: 9f83492 (dispersion logging, local scaling, no-replay arms, tests).

## Question

F19 logged only the MEAN UPGD factor (0.4992 in every seed and stage). Hypothesis: UPGD
collapsed into a uniform half step (sigmoid argument u_hat / max_raw_u ~ 0 for almost every
weight). Is that collapse a property of UPGD, or of F19's config/host?

## Part 1 (diagnostic, F19 config)

- Re-run F19 seeds 23000011, 23008512, 23017013 (F19 confirmatory band; used ONLY here) with
  `upgd_log_dispersion=True`, same runner path (`scripts/run_f19b_repro.py` = F19's config:
  lr 0.03, sigma 1e-3, beta 0.999, wd 0, U = 0.499, OMP/MKL 6 threads as F19's launcher),
  output `results/f19b_part1_repro`.
- Pass condition: FAA per arm (and accuracy matrix, training losses, factor means) equal to
  F19's `results.json` with `==` (`scripts/check_f19b_repro.py`). If not equal, the
  instrumentation is suspect and nothing downstream is read until explained.

## Logged dispersion (per stage end, every arm; `dual_heater/upgd.py`)

- Snapshot of the factors applied at the last step of the stage, over ALL elements: mean,
  std, min, max; fractions < 0.1, < 0.25, < 0.4, > 0.6; quantiles p1..p99 (exact
  `torch.quantile` on a seeded uniform subsample of <= 2M elements, size recorded; the MLPs
  here have < 2M parameters so the "subsample" is the full set).
- Accumulated over EVERY step of the stage: 20-bin histogram on [0, 1], exact mean, std and
  the four fractions.
- Per layer mean/std; per hidden unit (row of every weight matrix except the output layer):
  std across units of the row-mean factor and fraction of units with row mean < 0.25.
- Sigmoid argument at stage end: quantiles, min, max, mean, fraction |arg| > 0.1, count
  arg > 1; plus `max_raw_u` (the raw global max that divides everything).

## Sweep axes

- lr {0.003, 0.01, 0.03, 0.1, 0.3}; sigma {0, 1e-4, 1e-3, 1e-2};
  beta_utility {0, 0.9, 0.99, 0.999, 0.9999}; weight_decay {0, 1e-3};
  scaling {global (FirstOrderGlobalUPGD, the paper), local}.
- `local` = official `FirstOrderLocalUPGD` (checked in the official repo
  `core/optim/weight_upgd/first_order.py` on 14/11/2026): `sigmoid(F.normalize(avg_u/bc,
  dim=-1))`, i.e. L2 normalization per row (per vector for biases). It is NOT a per-layer
  max; we mirror the official formula, not the brief's wording. Test:
  `test_local_scale_matches_official_first_order_local_upgd` (hand-computed, 2 steps).
- Second-order UPGD (HesScale) is OUT OF SCOPE (extra dependency, not installed).
- Hosts (all MLP, CPU):
  1. `split_replay`: F19's host (Split-MNIST class-incremental, FROZEN_CONFIG 256-128,
     replay 20/class), arms `replay_upgd_*`.
  2. `split_noreplay`: same config, arms `upgd_vanilla/upgd/upgd_uniform/upgd_random_fixed`.
  3. `permuted_noreplay`: Permuted-MNIST domain-incremental, `hard_vs_soft.suite_config(
     "permuted_mnist", "mlp")` (512-256, 5 tasks, 1000/class), arms `upgd_*`. Closest to the
     UPGD paper's input-permuted MNIST.
- epochs per task {10, 1}: 10 in Stage A; 1 only for Stage B's (a) and (b) configs.

## Seeds

Exploratory band `31000007 + 6007k`. Stage A: k = 0 (31000007). Stage B: k = 1, 2, 3
(31006014, 31012021, 31018028), disjoint from the seed that made the selection.
Checked unused with `scripts/check_f19b_seeds.sh` (k = 0..9, word-boundary greps over seed
dirs, JSON seed fields and code/docs of every worktree + dual-heat-direcoes): no hit.

## Stage A (screen)

- Arms V and M only, 1 seed, full grid per host at 10 epochs.
- V does not depend on beta_utility or scaling (factor = 1; the utility trace is computed but
  never used; test `test_vanilla_trajectory_does_not_depend_on_beta_or_scaling` checks bitwise
  equality). So V runs once per (lr, sigma, wd) and is shared by the 10 (beta, scaling)
  configs: per host 40 V runs + 400 M runs.
- Execution: `scripts/f19b_queue.py`, N = 24 single-thread workers (`nice -n 10`,
  `CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=MKL_NUM_THREADS=1`), one subprocess per job,
  resumable (a job whose JSON exists is skipped), longest host first.
- Budget rule (fixed now): time ONE M arm-run per host first, estimate the total wall as
  sum(runs x time) / 24. If > 3 h, shrink the grid of ALL hosts by dropping, in this order and
  only as far as needed: weight_decay 1e-3, then sigma 0, then lr 0.003.
- Per config: FAA(V), FAA(M), M's run-level factor mean, accumulated std, accumulated
  fraction < 0.25, final-stage max_raw_u.

Dispersion metric used everywhere below (fixed now): M's factor std ACCUMULATED over every
step of every stage (pooled exact sums), ties by accumulated fraction < 0.25.
"Non-trivial dispersion" (fixed now): accumulated std >= 0.05 OR accumulated fraction
< 0.25 >= 0.05. "Collapse": both below.

## Stage B (decomposition; arms V, M, R, U; 3 seeds; per host)

Configs per host, chosen from Stage A by these rules (applied by `scripts/f19b_select.py`):
- (a) best FAA(V): argmax over (lr, sigma, wd); UPGD's own knobs at the paper's defaults
  (beta 0.999, global). Ties (4 decimals): smaller lr, smaller sigma, wd 0.
- (b) best FAA(M) over the whole grid. Ties: smaller lr, smaller sigma, wd 0, global, smaller beta.
- (c) the 3 configs with the largest dispersion (above), among configs whose FAA(V) is within
  5 pp of that host's best FAA(V) (FAA(V) >= best - 0.05). Ties: fraction < 0.25, then FAA(M).
- (d) official README defaults as-is: lr 1e-5, wd 1e-3, beta 0.999, sigma 1e-3, global.
  (README's class uses alpha = -2 lr; we use first_order.py's alpha = -lr, so this is half
  the README step; both are near-frozen at 10 epochs.)
- (e) F19's config: lr 0.03, sigma 1e-3, beta 0.999, wd 0, global (the anchor).
- (a1), (b1): (a) and (b) at epochs_per_task = 1.
Duplicates are merged (a config that wins two rules runs once, labelled with both);
no replacement picks. All at 10 epochs except (a1), (b1).

Arm U is chained: within the same job, after M finishes, U runs with E = M's run-level
factor_mean of the SAME seed and config. Reported: |E_M - E_U| per seed.

Report per config: FAA contrasts M - R, U - V, R - U, M - U, M - V (mean, min..max, sign
counts over 3 seeds) plus M's dispersion summary. With 3 seeds this is descriptive: no
p-values, means, ranges and sign counts only.

## Reading the three questions (fixed now)

1. Collapse universal? Count, per host, Stage A configs with non-trivial dispersion. If none
   anywhere: universal within this grid. Otherwise say where (lr, beta, scaling, host).
2. Selection where dispersion exists? Look at Stage B configs with non-trivial dispersion:
   M - R sign over 3 seeds and mean. "Clear selection effect" = same sign 3/3 AND non-trivial
   dispersion.
3. UPGD beats V? Stage B M - V > 0 in 3/3 seeds with mean > 0 in any config; Stage A
   (1 seed) only as context.

## Stopping rule

Stage A runs its (possibly shrunk) grid to completion; no early stop on results. Stage B runs
exactly the selected configs x 3 seeds; no extra configs, seeds or arms after seeing
results. If some config "shows" a clear selection effect, F20 is only PROPOSED in fila.md
(status `proposto`, fresh band, draft rule) and NOT run. If the session ends before Stage B
completes, partial results are committed with the exact resume command.

## Out of scope

Second-order UPGD; non-MLP hosts; any change to F19; any confirmatory claim.
