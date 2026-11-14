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
Filled in after the grid finished, see below.
