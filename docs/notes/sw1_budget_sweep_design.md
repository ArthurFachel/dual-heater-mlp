# SW1 design note: budget x beta sweep of the four-arm MLP decomposition (EXPLORATORY)

Status: frozen before any sweep cell runs. The launcher (`scripts/launch_sw1.sh`)
refuses to start unless HEAD is the commit that last touched this file and the tree
is clean. Queue item: `### SW1` in `dual-heat-direcoes/fila.md` (Fachel's ok 14/11/2026).

## Question

Each MLP host was measured at one operating point (budget p = 0.25, beta 30; T3c).
Does the decomposition plasticity / shape / selection move with the operating point?
In particular, does the selection share (M - R)/(M - B) vary with the budget, and
does any term change sign? Reading is descriptive (E); nothing here is promoted.

## Arms (as T3c, same code path)

Per baseline B in {replay, derpp, replay_calibrated, er_ace} (Split-MNIST, MLP-S,
`FROZEN_CONFIG` of `experiments/confirmatory_split_mnist.py`, CPU):

- B: the baseline itself (independent of beta and p).
- M: `slowheat_<tail>`; U: `uniform_<tail>`; R: `random_fixed_<tail>`, with
  `<tail>` = `<base>_hidden_beta_<b>_budget_<p>` (`replay_hidden_beta_<b>_budget_<p>_calibrated`
  for replay_calibrated). Since commit 1f1f9c8 these names resolve for any b, p
  (`DECOMPOSITION_METHOD` in `experiments/split_mnist.py`); the 20 T3c names resolve
  to exactly the MethodSpec they had (snapshot test `tests/test_sw1_generalized_controls.py`).

Permuted-MNIST hard (MLP-P, `suite_config("permuted_mnist", "mlp", "cpu", plasticity_budget=p)`):
B = vanilla, M = hard_freeze, U = uniform_hard_freeze, R = random_fixed_hard_freeze.
beta does not apply to a binary mask.

## Grid

- Split: p in {0.1, 0.25, 0.5, 0.75} x beta in {3, 30}, 4 baselines, 4 arms each
  (8 cells x 12 M/U/R arms, plus one B cell with the 4 baselines).
- Permuted hard: p in {0.1, 0.25, 0.5, 0.75} (4 cells x 3 arms, plus one vanilla cell).
- Anchor: p 0.25 / beta 30 is the T3c point (Split) and p 0.25 the T3c point (Permuted).

Execution unit: one process per (setting, cell, seed), `scripts/run_sw1_budget_sweep.py`.
B (and vanilla) does not depend on p or beta, so it runs once per seed in the `base`
cell and pairs with every cell by seed. This is safe because the pipeline is
deterministic per (arm, seed) independent of process and arm set: the anchor
reproduction below ran B and M/U/R in separate single-thread processes and matched
T3c (all 16 + 4 arms in one 6-thread process per seed) bit for bit.
Output: `results/sw1_budget_sweep/<setting>/<cell>/run_<seed>/seed_<seed>/results.json`;
existing results.json is skipped (resumable). 140 jobs in total (90 split, 50 permuted).

## Seeds (new exploratory band)

- Split: 33000013 + 6301 k, k = 0..9.
- Permuted: 33500017 + 6311 k, k = 0..9.

Verified unused with `scripts/check_sw1_seeds.sh` (word-boundary regex over seed_<n>
directories under /mnt/B-SSD/fachel, `"seed": <n>` in every dh-*/dual-heater-mlp/ncp
results JSON, and bare integers in scripts/experiments/goals/docs of every worktree
and dual-heat-direcoes): no hit for any of the 20 seeds nor the two base offsets
(run 14/11/2026 before this commit).

## Metrics (per host x baseline x cell)

Endpoint: final average accuracy (FAA, `metrics.final_average_accuracy`), paired by seed.

- Paired differences U-B (plasticity), R-U (shape), M-R (selection), M-U, M-B:
  mean, 95% Student-t CI, k/n (k = seeds with a positive difference).
- Realized mean plasticity E of M, U and R: `surface_plasticity_history` (new,
  read-only; mean plasticity factor over every entry of every masked parameter,
  logged after each consolidation; for U it is the uniform level it applies),
  averaged over the boundaries that precede a training task (all but the last).
  Also the plastic unit fraction from `capacity_history`.
- Selection share (M-R)/(M-B), only when |M-B| > 0.5 pp; otherwise "n/a".

Analysis: `scripts/analyze_sw1.py` (validated on the anchor run, see below), writes
`results/sw1_budget_sweep/analysis.txt`, `tables.md` and the figure `sw1_terms.{pdf,png}`
(per host/baseline panel, U-B, R-U, M-R and M-B against p, beta 30 solid, beta 3 dashed).

## Reading rule

Descriptive only. Every planned cell is reported, including null and adverse ones.
No cell is promoted to a main result, no configuration chosen from the sweep becomes
the headline, and no conclusion is drawn from p-values (none are reported). If a cell
suggests something new it becomes a separate confirmatory proposal with fresh seeds.
Destination: Appendix G (robustness) plus one sentence in the main text.

## Compute and stopping rule

CPU only (Lab, sheet row CPU = Fachel), shared with the F19b sweep. Load-aware pool
(`scripts/sw1_pool.py`): own workers + CPU used by all other processes <= 28 cores,
re-measured every 20 s; workers `nice -n 10`, `OMP_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`.
Launch order puts budget 0.1 cells last and beta 3 cells right before them.

Stopping rule if time explodes (projected wall > ~6 h from the measured job times):
drop budget 0.1 first (split beta 30 and beta 3, permuted), then beta 3. Dropped
cells are reported as "not run (stopping rule)", never silently omitted.

## Anchor reproduction (done before this note was committed)

Code at 1f1f9c8, T3c seeds split 19000033, 19008242, 19016451 and permuted 19500017,
19508334, 19516651, cells base + beta30_p0.25 (split) and base + p0.25 (permuted).

Finding: FAA depends on the torch CPU thread count (float reduction order), not on
the code. At `OMP_NUM_THREADS=1` (the sweep's worker setting) the replay, ER-ACE and
calibrated-replay B/M/R arms matched T3c bit for bit, but every DER++ arm, every U arm
and permuted vanilla differed (e.g. permuted vanilla seed 19508334: 0.68216 vs T3c
0.65248). Re-running the same jobs with the new code at T3c's own thread count
(`OMP_NUM_THREADS=6`, results/sw1_anchor_omp6) reproduced T3c exactly for every arm
checked (split base seed 19008242: 4/4; split beta30_p0.25 seed 19000033: 12/12 M/U/R;
permuted vanilla seed 19508334; permuted p0.25 seed 19500017: see anchor_check.txt).
So the pipeline is unchanged; the literal comparison is in
`results/sw1_anchor/anchor_check.txt` and `results/sw1_anchor_omp6/anchor_check.txt`.

Declared deviation: the sweep runs at 1 thread per worker (CPU sharing), so its
numbers are not bit-comparable to T3c's 6-thread runs at the same seed. This does not
affect the sweep, which uses new seeds and pairs only arms run at the same setting
(B in the base cell and M/U/R in each cell are all 1-thread, deterministic per arm
and seed; checked by re-running permuted vanilla seed 19508334 at 1 thread in a fresh
process: results/sw1_anchor_rep, see anchor_check.txt).

Analysis validation: `scripts/validate_analyze_sw1.py` runs analyze_sw1's term code on
T3c's own files for the 3 anchor seeds and compares with `scripts/analyze_t3c.py` on the
same files: 25/25 terms identical (results/sw1_anchor/analysis_validation.txt).

## Measured cost and projected wall (input to the stopping rule)

1 thread per job under the shared load: split base (4 arms) ~175 s, split cell
(12 arms) ~725 s, permuted vanilla ~300 s; permuted hard cell (3 arms) > 745 s
(the anchor job was stopped there to respect the CPU cap) and estimated ~1500 s.
Total ~34 core-hours. With F19b using ~23-25 of the 28 cores, ~3-5 workers are
available, i.e. ~7-11 h wall for the full grid, above the ~6 h limit. The stopping
rule is therefore expected to bind: the pool runs cells in the order above, and
before the budget 0.1 cells (then the beta 3 cells) start, the projected remaining
wall is re-computed from the measured job times and the current worker count; cells
that do not fit are skipped (`<root>/skip_cells`, logged in pool_log.jsonl as
`skipped_by_stopping_rule`) and reported as "not run (stopping rule)".
