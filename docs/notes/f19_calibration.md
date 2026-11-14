# F19 calibration (exploratory, T1.6)

Written and committed BEFORE any grid result was read.

## Design
- Runner: `scripts/run_f19_upgd.py` (same code path as the confirmatory run).
- Seeds: `29000003 + 7001k`, k = 0..2 (29000003, 29007004, 29014005). Exploratory,
  never reused in the confirmatory band (`23000011 + 8501k`).
- Grid: lr in {0.01, 0.03} x sigma in {1e-4, 1e-3}; beta_utility 0.999; all four arms;
  `--uniform-factor 0.5` (placeholder, U is not read here).
- Output: `results/f19_calibration/lr{lr}_s{sigma}`.
- CPU only, `nice -n 10`, `OMP_NUM_THREADS=6`, `CUDA_VISIBLE_DEVICES=""`.

## Selection rule (fixed before looking)
1. Pick the (lr, sigma) with the highest mean over the 3 seeds of
   `final_average_accuracy` of **V** (`replay_upgd_vanilla`). The baseline is tuned, not
   the method. Ties (equal to 4 decimals) go to the smaller lr, then the smaller sigma.
2. At that (lr, sigma): `E_cal` = mean over the 3 seeds of M's (`replay_upgd`)
   `upgd_history[-1]["factor_mean"]`, rounded to 3 decimals.
3. Nothing else from the grid (M, R or U accuracies) feeds a choice.

## Results

Run 14/11/2026 02:38-02:40 (-03), commit e8d6704 + uncommitted runner
`scripts/run_f19_upgd.py` (sha256 prefix 9187b18f2fca8fb4, the same file committed with the
protocol). 4 cells x 3 seeds x 4 arms, all exit 0. Table by
`scripts/f19_calibration_table.py results/f19_calibration` (means over 3 seeds):

| lr | sigma | n | FAA V | FAA M | FAA U(0.5) | FAA R | E_M | E_R |
|---|---|---|---|---|---|---|---|---|
| 0.01 | 0.0001 | 3 | 0.7093 | 0.5680 | 0.5804 | 0.5776 | 0.4994 | 0.4996 |
| 0.01 | 0.001 | 3 | 0.7095 | 0.5679 | 0.5809 | 0.5779 | 0.4994 | 0.4996 |
| 0.03 | 0.0001 | 3 | 0.7596 | 0.7369 | 0.7420 | 0.7411 | 0.4992 | 0.4995 |
| 0.03 | 0.001 | 3 | 0.7599 | 0.7368 | 0.7423 | 0.7407 | 0.4992 | 0.4995 |

Rule applied:
- best mean FAA(V) = 0.7599 at **lr = 0.03, sigma = 0.001** (beta_utility 0.999).
- E_M per seed at that cell: 0.499144, 0.499195, 0.499308 -> mean 0.499216 ->
  **E_cal = 0.499**.
- |E_M - E_R| per seed: 0.000398, 0.000267, 0.000335.

Observations (descriptive, they change nothing):
- The UPGD factor sits at ~0.5 almost everywhere: with the official global scaling the
  sigmoid argument is near 0 for nearly every weight, so M is close to "half the step
  plus a few frozen top-utility weights". U at 0.5 is therefore already near-matched.
- FAA(V) is still rising at lr = 0.03, the edge of the grid; the baseline may be
  under-tuned at higher lr. The grid was fixed in the plan and is not extended.
- In these 3 exploratory seeds M < R < U on FAA. Exploratory only.
- E_R differs from E_M by ~3e-4: R permutes ITS OWN utility factor each step (its
  trajectory differs from M's), so the means are close but not identical. The plan's
  gate "M and R factor_mean equal within 1e-6" cannot hold; the protocol replaces it by
  |E_M - E_R| <= 0.01 (about 30x the calibration spread), plus a fixed-permutation check.
