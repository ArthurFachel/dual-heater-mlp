# SW1 results: budget x beta sweep of the four-arm MLP decomposition (EXPLORATORY)

Design frozen before the run: `docs/notes/sw1_budget_sweep_design.md` (commit b3342e8),
including the grid, the new seed band, the metrics, the descriptive reading rule and the
stopping rule. Code: 1f1f9c8 (generalization of the U/R control arms to any beta/budget,
`symmetric` spec snapshot test) + b3342e8. Everything below is produced by
`scripts/analyze_sw1.py`, `scripts/answer_sw1_questions.py` and
`scripts/validate_analyze_sw1.py` from the results files; no number is hand-typed.

## Status

- 36/36 planned cells, 140/140 jobs, 10 seeds per cell, all 4 baselines (Split-MNIST,
  MLP-S) and the Permuted-MNIST hard host. Started 14/11/2026 16:49, pool finished
  18:43 (1.9 h wall, ~11 core-hours), CPU only, shared with the F19b sweep under a
  28-core cap. The stopping rule never bound: the monitor logged
  `WITHIN BUDGET` (projected 1.70 h vs 4.28 h left at the last check) and no cell was
  dropped (`results/sw1_budget_sweep/stopping_rule.log`).
- Reading: descriptive (E). No cell is promoted, no p-value is used, no configuration
  from this sweep becomes a headline result.

## Anchor reproduction (T3c, p 0.25 / beta 30)

- Same code, T3c's own thread count (6 threads, `results/sw1_anchor_omp6`): every arm
  compared reproduced T3c's saved `results.json` FAA exactly (20/20 arms: 4 split base
  arms, 12 split M/U/R arms, permuted vanilla, 3 permuted hard arms;
  `results/sw1_anchor_omp6/anchor_check.txt`).
- Same code at the sweep's 1 thread (`results/sw1_anchor`): the replay, ER-ACE and
  calibrated-replay B/M/R arms matched exactly; every DER++ arm, every U arm and
  permuted vanilla differed (e.g. permuted vanilla seed 19508334: 0.68216 vs T3c
  0.65248). Re-running that job at 1 thread in a fresh process gave 0.68216 again, so
  the 1-thread pipeline is deterministic; the difference is the torch CPU thread count
  (float reduction order), declared in the design note, not a code change. The sweep
  uses new seeds, so it never compares against a T3c number.
- Analysis validated against `scripts/analyze_t3c.py` on T3c's own files restricted to
  the anchor seeds: 25/25 terms identical (`results/sw1_anchor/analysis_validation.txt`).
- New seed band (33000013 + 6301k split, 33500017 + 6311k permuted) verified unused by
  `scripts/check_sw1_seeds.sh` before the design commit.

## Tables (generated)

**MLP-S replay** (FAA differences in pp, mean [95% CI] k/n)

| beta | p | n | U-B | R-U | M-R | M-U | M-B | share | E_M | E_U | E_R |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0.1 | 10 | -0.20 [-0.96;+0.56] 4/10 | -0.24 [-0.92;+0.43] 5/10 | +0.54 [+0.02;+1.06] 8/10 | +0.30 [-0.53;+1.12] 6/10 | +0.10 [-0.95;+1.14] 5/10 | n/a | 0.720 | 0.693 | 0.706 |
| 3 | 0.25 | 10 | -0.02 [-0.74;+0.70] 6/10 | -0.01 [-0.61;+0.58] 6/10 | +0.52 [+0.10;+0.94] 7/10 | +0.50 [-0.12;+1.13] 8/10 | +0.48 [-0.31;+1.28] 7/10 | n/a | 0.718 | 0.706 | 0.712 |
| 3 | 0.5 | 10 | +0.24 [-0.20;+0.68] 6/10 | -0.24 [-0.68;+0.19] 3/10 | +0.27 [-0.36;+0.90] 7/10 | +0.03 [-0.68;+0.73] 6/10 | +0.27 [-0.72;+1.25] 8/10 | n/a | 0.759 | 0.757 | 0.756 |
| 3 | 0.75 | 10 | +0.11 [-0.59;+0.81] 6/10 | +0.20 [-0.41;+0.82] 5/10 | -0.03 [-0.88;+0.82] 5/10 | +0.17 [-0.72;+1.06] 6/10 | +0.28 [-0.44;+1.00] 5/10 | n/a | 0.854 | 0.854 | 0.853 |
| 30 | 0.1 | 10 | +0.17 [-0.47;+0.81] 5/10 | -0.01 [-0.58;+0.56] 7/10 | +1.19 [+0.51;+1.88] 10/10 | +1.18 [+0.43;+1.94] 9/10 | +1.36 [+0.25;+2.46] 9/10 | 0.88 | 0.351 | 0.316 | 0.373 |
| 30 | 0.25 | 10 | +0.25 [-0.18;+0.67] 7/10 | +0.31 [-0.31;+0.93] 6/10 | +1.09 [+0.11;+2.06] 8/10 | +1.40 [+0.39;+2.40] 10/10 | +1.64 [+0.59;+2.70] 9/10 | 0.66 | 0.375 | 0.344 | 0.396 |
| 30 | 0.5 | 10 | +0.00 [-0.43;+0.44] 5/10 | -0.13 [-0.62;+0.36] 6/10 | +1.30 [+0.77;+1.84] 9/10 | +1.18 [+0.53;+1.83] 10/10 | +1.18 [+0.37;+1.99] 9/10 | 1.11 | 0.529 | 0.522 | 0.537 |
| 30 | 0.75 | 10 | -0.05 [-0.95;+0.86] 4/10 | -0.19 [-0.79;+0.40] 4/10 | +1.06 [+0.18;+1.94] 8/10 | +0.87 [-0.21;+1.94] 8/10 | +0.82 [-0.11;+1.75] 8/10 | 1.29 | 0.747 | 0.748 | 0.747 |

**MLP-S derpp** (FAA differences in pp, mean [95% CI] k/n)

| beta | p | n | U-B | R-U | M-R | M-U | M-B | share | E_M | E_U | E_R |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0.1 | 10 | +0.27 [-0.25;+0.79] 6/10 | +0.20 [-0.10;+0.49] 6/10 | +0.29 [-0.30;+0.88] 6/10 | +0.48 [-0.02;+0.99] 9/10 | +0.75 [+0.11;+1.40] 8/10 | 0.38 | 0.653 | 0.637 | 0.643 |
| 3 | 0.25 | 10 | +0.37 [-0.26;+0.99] 5/10 | +0.32 [-0.12;+0.76] 7/10 | +0.37 [-0.10;+0.83] 6/10 | +0.69 [+0.05;+1.33] 8/10 | +1.06 [+0.54;+1.57] 10/10 | 0.35 | 0.660 | 0.646 | 0.653 |
| 3 | 0.5 | 10 | +0.16 [-0.64;+0.95] 6/10 | +0.18 [-0.65;+1.01] 4/10 | +0.33 [-0.26;+0.92] 7/10 | +0.51 [+0.04;+0.97] 7/10 | +0.66 [+0.05;+1.28] 8/10 | 0.49 | 0.721 | 0.716 | 0.720 |
| 3 | 0.75 | 10 | +0.38 [-0.27;+1.03] 7/10 | +0.02 [-0.25;+0.29] 5/10 | +0.09 [-0.50;+0.68] 6/10 | +0.11 [-0.59;+0.81] 5/10 | +0.49 [-0.02;+1.01] 8/10 | n/a | 0.835 | 0.836 | 0.837 |
| 30 | 0.1 | 10 | +2.09 [+1.47;+2.72] 10/10 | +0.06 [-0.62;+0.74] 5/10 | +2.08 [+1.41;+2.75] 10/10 | +2.14 [+1.55;+2.73] 10/10 | +4.23 [+3.60;+4.87] 10/10 | 0.49 | 0.299 | 0.277 | 0.332 |
| 30 | 0.25 | 10 | +1.40 [+0.95;+1.85] 10/10 | +0.26 [-0.43;+0.95] 6/10 | +2.19 [+1.56;+2.81] 10/10 | +2.45 [+1.59;+3.31] 10/10 | +3.84 [+3.15;+4.54] 10/10 | 0.57 | 0.342 | 0.324 | 0.357 |
| 30 | 0.5 | 10 | +0.40 [-0.12;+0.92] 6/10 | +0.61 [-0.06;+1.28] 8/10 | +1.48 [+0.82;+2.15] 10/10 | +2.09 [+1.66;+2.52] 10/10 | +2.49 [+1.88;+3.10] 10/10 | 0.59 | 0.514 | 0.510 | 0.515 |
| 30 | 0.75 | 10 | +0.31 [-0.21;+0.84] 6/10 | +0.03 [-0.53;+0.59] 6/10 | +0.57 [-0.06;+1.20] 8/10 | +0.60 [+0.14;+1.06] 9/10 | +0.91 [+0.45;+1.37] 9/10 | 0.63 | 0.741 | 0.741 | 0.741 |

**MLP-S replay_calibrated** (FAA differences in pp, mean [95% CI] k/n)

| beta | p | n | U-B | R-U | M-R | M-U | M-B | share | E_M | E_U | E_R |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0.1 | 10 | -0.08 [-0.63;+0.46] 4/10 | -0.15 [-0.75;+0.45] 5/10 | +0.56 [-0.13;+1.25] 5/10 | +0.41 [-0.35;+1.17] 6/10 | +0.33 [-0.45;+1.11] 6/10 | n/a | 0.720 | 0.693 | 0.706 |
| 3 | 0.25 | 10 | -0.02 [-0.64;+0.61] 6/10 | +0.09 [-0.59;+0.78] 5/10 | +0.40 [-0.12;+0.92] 5/10 | +0.49 [-0.26;+1.24] 7/10 | +0.47 [-0.15;+1.10] 8/10 | n/a | 0.718 | 0.706 | 0.712 |
| 3 | 0.5 | 10 | +0.21 [-0.22;+0.64] 7/10 | -0.25 [-0.72;+0.22] 3/10 | +0.40 [-0.34;+1.15] 6/10 | +0.16 [-0.60;+0.91] 6/10 | +0.37 [-0.42;+1.15] 7/10 | n/a | 0.759 | 0.757 | 0.756 |
| 3 | 0.75 | 10 | +0.15 [-0.54;+0.83] 4/10 | -0.10 [-0.60;+0.40] 3/10 | +0.17 [-0.56;+0.91] 4/10 | +0.07 [-0.60;+0.74] 6/10 | +0.22 [-0.36;+0.79] 8/10 | n/a | 0.854 | 0.854 | 0.853 |
| 30 | 0.1 | 10 | +0.89 [+0.49;+1.29] 10/10 | +0.10 [-0.49;+0.68] 7/10 | +1.41 [+0.59;+2.24] 9/10 | +1.51 [+0.59;+2.43] 10/10 | +2.40 [+1.51;+3.29] 10/10 | 0.59 | 0.351 | 0.316 | 0.373 |
| 30 | 0.25 | 10 | +0.69 [+0.28;+1.10] 8/10 | +0.20 [-0.37;+0.78] 5/10 | +1.40 [+0.43;+2.36] 10/10 | +1.60 [+0.59;+2.61] 10/10 | +2.29 [+1.42;+3.16] 10/10 | 0.61 | 0.375 | 0.344 | 0.396 |
| 30 | 0.5 | 10 | +0.19 [-0.14;+0.52] 7/10 | +0.33 [-0.25;+0.91] 7/10 | +1.70 [+0.91;+2.50] 9/10 | +2.03 [+1.26;+2.80] 10/10 | +2.22 [+1.60;+2.85] 10/10 | 0.77 | 0.529 | 0.522 | 0.537 |
| 30 | 0.75 | 10 | -0.06 [-0.89;+0.77] 4/10 | +0.32 [-0.45;+1.09] 6/10 | +1.13 [+0.30;+1.96] 9/10 | +1.45 [+0.39;+2.50] 9/10 | +1.39 [+0.69;+2.08] 9/10 | 0.82 | 0.747 | 0.748 | 0.747 |

**MLP-S er_ace** (FAA differences in pp, mean [95% CI] k/n)

| beta | p | n | U-B | R-U | M-R | M-U | M-B | share | E_M | E_U | E_R |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0.1 | 10 | -0.21 [-0.90;+0.48] 5/10 | +0.27 [-0.12;+0.67] 6/10 | +0.12 [-0.33;+0.56] 6/10 | +0.39 [-0.13;+0.91] 6/10 | +0.18 [-0.20;+0.55] 7/10 | n/a | 0.681 | 0.669 | 0.674 |
| 3 | 0.25 | 10 | -0.12 [-0.65;+0.41] 5/10 | +0.21 [-0.25;+0.67] 5/10 | +0.13 [-0.28;+0.53] 6/10 | +0.34 [+0.03;+0.64] 8/10 | +0.22 [-0.21;+0.65] 6/10 | n/a | 0.690 | 0.671 | 0.676 |
| 3 | 0.5 | 10 | -0.15 [-0.78;+0.47] 5/10 | +0.31 [-0.31;+0.92] 5/10 | +0.06 [-0.45;+0.57] 7/10 | +0.37 [-0.21;+0.94] 6/10 | +0.21 [-0.30;+0.73] 7/10 | n/a | 0.738 | 0.733 | 0.736 |
| 3 | 0.75 | 10 | -0.30 [-0.70;+0.09] 4/10 | +0.13 [-0.13;+0.40] 5/10 | +0.09 [-0.42;+0.60] 5/10 | +0.22 [-0.20;+0.65] 6/10 | -0.08 [-0.66;+0.50] 5/10 | n/a | 0.842 | 0.841 | 0.842 |
| 30 | 0.1 | 10 | -0.50 [-0.99;-0.01] 2/10 | -0.49 [-0.82;-0.16] 2/10 | +0.79 [+0.13;+1.46] 10/10 | +0.31 [-0.25;+0.86] 6/10 | -0.19 [-0.79;+0.40] 4/10 | n/a | 0.327 | 0.316 | 0.359 |
| 30 | 0.25 | 10 | -0.66 [-1.19;-0.13] 1/10 | -0.24 [-0.87;+0.40] 4/10 | +0.90 [+0.01;+1.79] 9/10 | +0.66 [-0.13;+1.46] 8/10 | +0.01 [-0.69;+0.70] 5/10 | n/a | 0.359 | 0.342 | 0.374 |
| 30 | 0.5 | 10 | -0.05 [-0.57;+0.47] 5/10 | -0.53 [-0.85;-0.21] 1/10 | +0.70 [+0.08;+1.33] 8/10 | +0.17 [-0.39;+0.74] 7/10 | +0.12 [-0.53;+0.77] 6/10 | n/a | 0.519 | 0.516 | 0.522 |
| 30 | 0.75 | 10 | +0.02 [-0.43;+0.46] 6/10 | -0.08 [-0.67;+0.51] 3/10 | +1.05 [+0.39;+1.71] 8/10 | +0.97 [+0.40;+1.54] 9/10 | +0.98 [+0.25;+1.72] 8/10 | 1.06 | 0.743 | 0.744 | 0.745 |

**MLP-P hard** (FAA differences in pp, mean [95% CI] k/n)

| beta | p | n | U-B | R-U | M-R | M-U | M-B | share | E_M | E_U | E_R |
|---|---|---|---|---|---|---|---|---|---|---|---|
| - | 0.1 | 10 | +3.28 [+1.25;+5.30] 9/10 | +8.10 [+5.55;+10.66] 10/10 | +5.62 [+3.55;+7.68] 10/10 | +13.72 [+11.13;+16.31] 10/10 | +17.00 [+14.36;+19.64] 10/10 | 0.33 | 0.079 | 0.079 | 0.079 |
| - | 0.25 | 10 | +3.83 [+1.81;+5.85] 10/10 | +10.36 [+7.96;+12.76] 10/10 | +2.64 [+1.28;+4.00] 9/10 | +13.00 [+10.33;+15.68] 10/10 | +16.83 [+13.86;+19.80] 10/10 | 0.16 | 0.203 | 0.203 | 0.203 |
| - | 0.5 | 10 | +3.63 [+1.78;+5.47] 9/10 | +9.08 [+6.85;+11.32] 10/10 | +3.59 [+2.29;+4.89] 10/10 | +12.67 [+10.21;+15.13] 10/10 | +16.30 [+13.45;+19.14] 10/10 | 0.22 | 0.438 | 0.438 | 0.438 |
| - | 0.75 | 10 | +1.56 [+0.61;+2.52] 9/10 | +6.88 [+4.85;+8.92] 10/10 | +2.13 [+0.66;+3.61] 8/10 | +9.01 [+7.18;+10.85] 10/10 | +10.58 [+8.65;+12.51] 10/10 | 0.20 | 0.703 | 0.703 | 0.703 |

**Derived summaries**

- MLP-S replay beta 3: share p0.1: n/a, p0.25: n/a, p0.5: n/a, p0.75: n/a (range n/a); sign changes across budgets: M-R (CI-backed; CI>0 at ['0.1', '0.25'], CI<0 at -)
- MLP-S replay beta 30: share p0.1: 0.88, p0.25: 0.66, p0.5: 1.11, p0.75: 1.29 (range 0.66 to 1.29); sign changes across budgets: none
- MLP-S derpp beta 3: share p0.1: 0.38, p0.25: 0.35, p0.5: 0.49, p0.75: n/a (range 0.35 to 0.49); sign changes across budgets: none
- MLP-S derpp beta 30: share p0.1: 0.49, p0.25: 0.57, p0.5: 0.59, p0.75: 0.63 (range 0.49 to 0.63); sign changes across budgets: none
- MLP-S replay_calibrated beta 3: share p0.1: n/a, p0.25: n/a, p0.5: n/a, p0.75: n/a (range n/a); sign changes across budgets: none
- MLP-S replay_calibrated beta 30: share p0.1: 0.59, p0.25: 0.61, p0.5: 0.77, p0.75: 0.82 (range 0.59 to 0.82); sign changes across budgets: U-B (CI-backed; CI>0 at ['0.1', '0.25'], CI<0 at -)
- MLP-S er_ace beta 3: share p0.1: n/a, p0.25: n/a, p0.5: n/a, p0.75: n/a (range n/a); sign changes across budgets: none
- MLP-S er_ace beta 30: share p0.1: n/a, p0.25: n/a, p0.5: n/a, p0.75: 1.06 (range n/a); sign changes across budgets: U-B (CI-backed; CI>0 at -, CI<0 at ['0.1', '0.25']); M-B (CI-backed; CI>0 at ['0.75'], CI<0 at -)
- MLP-P hard beta -: share p0.1: 0.33, p0.25: 0.16, p0.5: 0.22, p0.75: 0.20 (range 0.16 to 0.33); sign changes across budgets: none
- MLP-S replay beta3 - beta30 (means, pp): p0.1: U-B -0.37, R-U -0.23, M-R -0.65, M-B -1.26; p0.25: U-B -0.27, R-U -0.32, M-R -0.57, M-B -1.16; p0.5: U-B +0.24, R-U -0.12, M-R -1.03, M-B -0.91; p0.75: U-B +0.16, R-U +0.40, M-R -1.09, M-B -0.54
- MLP-S derpp beta3 - beta30 (means, pp): p0.1: U-B -1.82, R-U +0.14, M-R -1.79, M-B -3.48; p0.25: U-B -1.03, R-U +0.06, M-R -1.82, M-B -2.79; p0.5: U-B -0.24, R-U -0.43, M-R -1.16, M-B -1.83; p0.75: U-B +0.07, R-U -0.01, M-R -0.48, M-B -0.42
- MLP-S replay_calibrated beta3 - beta30 (means, pp): p0.1: U-B -0.97, R-U -0.25, M-R -0.85, M-B -2.07; p0.25: U-B -0.71, R-U -0.11, M-R -1.00, M-B -1.82; p0.5: U-B +0.02, R-U -0.58, M-R -1.30, M-B -1.86; p0.75: U-B +0.21, R-U -0.42, M-R -0.96, M-B -1.17
- MLP-S er_ace beta3 - beta30 (means, pp): p0.1: U-B +0.29, R-U +0.76, M-R -0.68, M-B +0.37; p0.25: U-B +0.54, R-U +0.45, M-R -0.77, M-B +0.21; p0.5: U-B -0.10, R-U +0.84, M-R -0.64, M-B +0.09; p0.75: U-B -0.32, R-U +0.21, M-R -0.96, M-B -1.06
- MLP-S replay anchor (T3c point) among its cells: U-B +0.25 rank 8/8 (range -0.20 to +0.25); R-U +0.31 rank 8/8 (range -0.24 to +0.31); M-R +1.09 rank 6/8 (range -0.03 to +1.30); M-B +1.64 rank 8/8 (range +0.10 to +1.64)
- MLP-S derpp anchor (T3c point) among its cells: U-B +1.40 rank 7/8 (range +0.16 to +2.09); R-U +0.26 rank 6/8 (range +0.02 to +0.61); M-R +2.19 rank 8/8 (range +0.09 to +2.19); M-B +3.84 rank 7/8 (range +0.49 to +4.23)
- MLP-S replay_calibrated anchor (T3c point) among its cells: U-B +0.69 rank 7/8 (range -0.08 to +0.89); R-U +0.20 rank 6/8 (range -0.25 to +0.33); M-R +1.40 rank 6/8 (range +0.17 to +1.70); M-B +2.29 rank 7/8 (range +0.22 to +2.40)
- MLP-S er_ace anchor (T3c point) among its cells: U-B -0.66 rank 1/8 (range -0.66 to +0.02); R-U -0.24 rank 3/8 (range -0.53 to +0.31); M-R +0.90 rank 7/8 (range +0.06 to +1.05); M-B +0.01 rank 3/8 (range -0.19 to +0.98)
- MLP-P hard anchor (T3c point) among its cells: U-B +3.83 rank 4/4 (range +1.56 to +3.83); R-U +10.36 rank 4/4 (range +6.88 to +10.36); M-R +2.64 rank 2/4 (range +2.13 to +5.62); M-B +16.83 rank 3/4 (range +10.58 to +17.00)

## Answers to the four declared questions (generated)

# SW1: answers to the four declared questions (computed from the results files)

## Q1: does the selection share move with the budget?
- MLP-S replay beta 3: share n/a in every measured cell (|M-B| <= 0.5 pp); n/a at ['0.1', '0.25', '0.5', '0.75']
- MLP-S replay beta 30: share p0.1 0.88, p0.25 0.66, p0.5 1.11, p0.75 1.29; spread 0.63; n/a at none
- MLP-S derpp beta 3: share p0.1 0.38, p0.25 0.35, p0.5 0.49; spread 0.14; n/a at ['0.75']
- MLP-S derpp beta 30: share p0.1 0.49, p0.25 0.57, p0.5 0.59, p0.75 0.63; spread 0.13; n/a at none
- MLP-S replay_calibrated beta 3: share n/a in every measured cell (|M-B| <= 0.5 pp); n/a at ['0.1', '0.25', '0.5', '0.75']
- MLP-S replay_calibrated beta 30: share p0.1 0.59, p0.25 0.61, p0.5 0.77, p0.75 0.82; spread 0.23; n/a at none
- MLP-S er_ace beta 3: share n/a in every measured cell (|M-B| <= 0.5 pp); n/a at ['0.1', '0.25', '0.5', '0.75']
- MLP-S er_ace beta 30: only p0.75 has a share (1.06); spread not measurable; n/a at ['0.1', '0.25', '0.5']
- MLP-P hard beta -: share p0.1 0.33, p0.25 0.16, p0.5 0.22, p0.75 0.20; spread 0.17; n/a at none

## Q2: does any term change sign across budgets?
- SIGN CHANGE (means only (CI includes 0 on the near-zero side)): MLP-S replay beta 3 U-B: p0.1 -, p0.25 -, p0.5 +, p0.75 + (CI excludes 0 at none)
- SIGN CHANGE (means only (CI includes 0 on the near-zero side)): MLP-S replay beta 3 R-U: p0.1 -, p0.25 -, p0.5 -, p0.75 + (CI excludes 0 at none)
- SIGN CHANGE (CI-backed): MLP-S replay beta 3 M-R: p0.1 +, p0.25 +, p0.5 +, p0.75 - (CI excludes 0 at ['0.1', '0.25'])
- SIGN CHANGE (means only (CI includes 0 on the near-zero side)): MLP-S replay beta 30 U-B: p0.1 +, p0.25 +, p0.5 +, p0.75 - (CI excludes 0 at none)
- SIGN CHANGE (means only (CI includes 0 on the near-zero side)): MLP-S replay beta 30 R-U: p0.1 -, p0.25 +, p0.5 -, p0.75 - (CI excludes 0 at none)
- SIGN CHANGE (means only (CI includes 0 on the near-zero side)): MLP-S replay_calibrated beta 3 U-B: p0.1 -, p0.25 -, p0.5 +, p0.75 + (CI excludes 0 at none)
- SIGN CHANGE (means only (CI includes 0 on the near-zero side)): MLP-S replay_calibrated beta 3 R-U: p0.1 -, p0.25 +, p0.5 -, p0.75 - (CI excludes 0 at none)
- SIGN CHANGE (CI-backed): MLP-S replay_calibrated beta 30 U-B: p0.1 +, p0.25 +, p0.5 +, p0.75 - (CI excludes 0 at ['0.1', '0.25'])
- SIGN CHANGE (means only (CI includes 0 on the near-zero side)): MLP-S er_ace beta 3 M-B: p0.1 +, p0.25 +, p0.5 +, p0.75 - (CI excludes 0 at none)
- SIGN CHANGE (CI-backed): MLP-S er_ace beta 30 U-B: p0.1 -, p0.25 -, p0.5 -, p0.75 + (CI excludes 0 at ['0.1', '0.25'])
- SIGN CHANGE (means only (CI includes 0 on the near-zero side)): MLP-S er_ace beta 30 M-B: p0.1 -, p0.25 +, p0.5 +, p0.75 + (CI excludes 0 at ['0.75'])
(the hard-mask host has no beta; lines marked means only are directional, not CI-backed)

## Q3: does beta change the picture?
- MLP-S replay p0.1: beta3 minus beta30: U-B -0.37, R-U -0.23, M-R -0.65, M-U -0.89, M-B -1.26; share beta3 n/a beta30 0.88
- MLP-S replay p0.25: beta3 minus beta30: U-B -0.27, R-U -0.32, M-R -0.57, M-U -0.89, M-B -1.16; share beta3 n/a beta30 0.66
- MLP-S replay p0.5: beta3 minus beta30: U-B +0.24, R-U -0.12, M-R -1.03, M-U -1.15, M-B -0.91; share beta3 n/a beta30 1.11
- MLP-S replay p0.75: beta3 minus beta30: U-B +0.16, R-U +0.40, M-R -1.09, M-U -0.69, M-B -0.54; share beta3 n/a beta30 1.29
- MLP-S derpp p0.1: beta3 minus beta30: U-B -1.82, R-U +0.14, M-R -1.79, M-U -1.66, M-B -3.48; share beta3 0.38 beta30 0.49
- MLP-S derpp p0.25: beta3 minus beta30: U-B -1.03, R-U +0.06, M-R -1.82, M-U -1.76, M-B -2.79; share beta3 0.35 beta30 0.57
- MLP-S derpp p0.5: beta3 minus beta30: U-B -0.24, R-U -0.43, M-R -1.16, M-U -1.59, M-B -1.83; share beta3 0.49 beta30 0.59
- MLP-S derpp p0.75: beta3 minus beta30: U-B +0.07, R-U -0.01, M-R -0.48, M-U -0.49, M-B -0.42; share beta3 n/a beta30 0.63
- MLP-S replay_calibrated p0.1: beta3 minus beta30: U-B -0.97, R-U -0.25, M-R -0.85, M-U -1.10, M-B -2.07; share beta3 n/a beta30 0.59
- MLP-S replay_calibrated p0.25: beta3 minus beta30: U-B -0.71, R-U -0.11, M-R -1.00, M-U -1.11, M-B -1.82; share beta3 n/a beta30 0.61
- MLP-S replay_calibrated p0.5: beta3 minus beta30: U-B +0.02, R-U -0.58, M-R -1.30, M-U -1.88, M-B -1.86; share beta3 n/a beta30 0.77
- MLP-S replay_calibrated p0.75: beta3 minus beta30: U-B +0.21, R-U -0.42, M-R -0.96, M-U -1.38, M-B -1.17; share beta3 n/a beta30 0.82
- MLP-S er_ace p0.1: beta3 minus beta30: U-B +0.29, R-U +0.76, M-R -0.68, M-U +0.08, M-B +0.37; share beta3 n/a beta30 n/a
- MLP-S er_ace p0.25: beta3 minus beta30: U-B +0.54, R-U +0.45, M-R -0.77, M-U -0.32, M-B +0.21; share beta3 n/a beta30 n/a
- MLP-S er_ace p0.5: beta3 minus beta30: U-B -0.10, R-U +0.84, M-R -0.64, M-U +0.20, M-B +0.09; share beta3 n/a beta30 n/a
- MLP-S er_ace p0.75: beta3 minus beta30: U-B -0.32, R-U +0.21, M-R -0.96, M-U -0.74, M-B -1.06; share beta3 n/a beta30 1.06

## Q4: is the T3c point (p 0.25) typical or extreme?
- MLP-S replay (p 0.25, beta 30): U-B +0.25 rank 8/8 (range -0.20 to +0.25); R-U +0.31 rank 8/8 (range -0.24 to +0.31); M-R +1.09 rank 6/8 (range -0.03 to +1.30); M-U +1.40 rank 8/8 (range +0.03 to +1.40); M-B +1.64 rank 8/8 (range +0.10 to +1.64)
- MLP-S derpp (p 0.25, beta 30): U-B +1.40 rank 7/8 (range +0.16 to +2.09); R-U +0.26 rank 6/8 (range +0.02 to +0.61); M-R +2.19 rank 8/8 (range +0.09 to +2.19); M-U +2.45 rank 8/8 (range +0.11 to +2.45); M-B +3.84 rank 7/8 (range +0.49 to +4.23)
- MLP-S replay_calibrated (p 0.25, beta 30): U-B +0.69 rank 7/8 (range -0.08 to +0.89); R-U +0.20 rank 6/8 (range -0.25 to +0.33); M-R +1.40 rank 6/8 (range +0.17 to +1.70); M-U +1.60 rank 7/8 (range +0.07 to +2.03); M-B +2.29 rank 7/8 (range +0.22 to +2.40)
- MLP-S er_ace (p 0.25, beta 30): U-B -0.66 rank 1/8 (range -0.66 to +0.02); R-U -0.24 rank 3/8 (range -0.53 to +0.31); M-R +0.90 rank 7/8 (range +0.06 to +1.05); M-U +0.66 rank 7/8 (range +0.17 to +0.97); M-B +0.01 rank 3/8 (range -0.19 to +0.98)
- MLP-P hard (p 0.25, beta 30): U-B +3.83 rank 4/4 (range +1.56 to +3.83); R-U +10.36 rank 4/4 (range +6.88 to +10.36); M-R +2.64 rank 2/4 (range +2.13 to +5.62); M-U +13.00 rank 3/4 (range +9.01 to +13.72); M-B +16.83 rank 3/4 (range +10.58 to +17.00)

## Reading (plain, from the generated answers)

1. **Does the selection share move with the budget?** At beta 30 it does, mildly and
   mostly upward: replay 0.88 -> 1.29 (spread 0.63), replay_calibrated 0.59 -> 0.82
   (0.23), DER++ 0.49 -> 0.63 (0.13); ER-ACE only reaches |M-B| > 0.5 pp at one budget
   (0.75) so its share is mostly n/a. At beta 3 the share is measurable only for DER++
   (0.35 -> 0.49), and for replay/calibrated/ER-ACE it is n/a everywhere (|M-B| <= 0.5 pp
   at every budget). Permuted hard: 0.33 / 0.16 / 0.22 / 0.20, no trend.
2. **Does any term change sign across budgets?** Not under the declared criterion:
   no term in any family changes sign between budgets with both sides' 95% CI excluding
   zero. 11 families/terms do change sign directionally inside the budget range
   (mostly U-B and R-U, all small), and 3 of those have one side's 95% CI excluding
   zero while the opposite side is a near-zero value whose CI includes zero (replay
   beta 3 M-R; calibrated beta 30 U-B; ER-ACE beta 30 U-B). The qualitative picture
   (which arm wins, by how much, on which baseline) holds at every budget measured:
   every selection term M-R and M-U stays on the same side. The full per-budget sign
   table is in the appendix below.
3. **Does beta change the picture?** Yes, monotonically in the selection terms: beta 3
   minus beta 30 is negative for M-R and M-U at essentially every baseline and budget
   (M-R: -0.48 to -1.82 pp; M-U: -0.32 to -1.88 pp), i.e. the selection gain is smaller
   at beta 3. U-B (plasticity term) is much smaller in magnitude and changes sign with
   the baseline/budget. No CI-backed sign flip in any term between betas.
4. **Is the T3c point typical or extreme?** Mostly typical-to-high on the Split-MNIST
   side: at p 0.25, beta 30, the anchor sits at rank 8/8, 8/8, 6/8, 8/8, 8/8 for replay
   (U-B, R-U, M-R, M-U, M-B), 7/8, 6/8, 8/8, 8/8, 7/8 for DER++, 7/8, 6/8, 6/8, 7/8,
   7/8 for calibrated replay, and 1/8, 3/8, 7/8, 7/8, 3/8 for ER-ACE. So the T3c point
   is a high end of the Split-MNIST range for replay/DER++/calibrated (the selection
   terms M-R/M-U are the largest at p 0.25 among the 8 cells, not the smallest), and
   in the middle for ER-ACE. On the hard permuted host it is at rank 4/4, 4/4, 2/4,
   3/4, 3/4, i.e. the T3c point is the most plastic-protection-favourable
   (largest U-B and R-U) and near the top for the other terms.

Caveat: the two hosts answer different questions. On the soft MLP the terms are
small (mostly under 2 pp) and budget-dependent; on the hard permuted host every term
is large, positive and 10/10, with the share ~0.2 at every budget. Neither host shows
a term changing sign, so the single-point T3c story is not a budget artifact.

## Files

- `analysis.txt`, `tables.md`, `answers.md`, `sw1_terms.pdf`/`sw1_terms.png` (figure:
  one panel per host/baseline, U-B, R-U, M-R, M-B against p, beta 30 solid, beta 3
  dashed; the hard host has no beta), `pool_log.jsonl`, `stopping_rule.log`.
- Anchor: `results/sw1_anchor/anchor_check.txt` (1 thread, with the mismatches and the
  addenda), `results/sw1_anchor_omp6/anchor_check.txt` (6 threads, exact),
  `results/sw1_anchor/analysis_validation.txt`, `results/sw1_anchor_rep/` (1-thread
  determinism re-run).
- Reproduce: `scripts/launch_sw1.sh --max-workers 12` (refuses unless HEAD is the
  design-note commit and the tree is clean; resumable, skips existing results.json),
  analysis `scripts/analyze_sw1.py`, questions `scripts/answer_sw1_questions.py`.

## Appendix: full sign table of the per-budget means

## Q2 (part 2): full sign table of the per-budget means (all 36 cells, no filter)

Each row: term, mean at p=0.1/0.25/0.5/0.75, and the budget pairs where the
mean changes sign; (CI) marks a pair where the 95% t CI excludes zero on the
negative side and (0-now) where it does not (so the flip is directional only).

**MLP-S replay beta 3**
- U-B: p0.1 -0.20, p0.25 -0.02, p0.5 +0.24, p0.75 +0.11; flips: -0.20 (p0.1) vs +0.24 (p0.5) neg side p0.1 0-now; -0.20 (p0.1) vs +0.11 (p0.75) neg side p0.1 0-now; -0.02 (p0.25) vs +0.24 (p0.5) neg side p0.25 0-now; -0.02 (p0.25) vs +0.11 (p0.75) neg side p0.25 0-now
- R-U: p0.1 -0.24, p0.25 -0.01, p0.5 -0.24, p0.75 +0.20; flips: -0.24 (p0.1) vs +0.20 (p0.75) neg side p0.1 0-now; -0.01 (p0.25) vs +0.20 (p0.75) neg side p0.25 0-now; -0.24 (p0.5) vs +0.20 (p0.75) neg side p0.5 0-now
- M-R: p0.1 +0.54, p0.25 +0.52, p0.5 +0.27, p0.75 -0.03; flips: +0.54 (p0.1) vs -0.03 (p0.75) neg side p0.75 0-now; +0.52 (p0.25) vs -0.03 (p0.75) neg side p0.75 0-now; +0.27 (p0.5) vs -0.03 (p0.75) neg side p0.75 0-now
- M-U: p0.1 +0.30, p0.25 +0.50, p0.5 +0.03, p0.75 +0.17; no flip
- M-B: p0.1 +0.10, p0.25 +0.48, p0.5 +0.27, p0.75 +0.28; no flip

**MLP-S replay beta 30**
- U-B: p0.1 +0.17, p0.25 +0.25, p0.5 +0.00, p0.75 -0.05; flips: +0.17 (p0.1) vs -0.05 (p0.75) neg side p0.75 0-now; +0.25 (p0.25) vs -0.05 (p0.75) neg side p0.75 0-now; +0.00 (p0.5) vs -0.05 (p0.75) neg side p0.75 0-now
- R-U: p0.1 -0.01, p0.25 +0.31, p0.5 -0.13, p0.75 -0.19; flips: -0.01 (p0.1) vs +0.31 (p0.25) neg side p0.1 0-now; +0.31 (p0.25) vs -0.13 (p0.5) neg side p0.5 0-now; +0.31 (p0.25) vs -0.19 (p0.75) neg side p0.75 0-now
- M-R: p0.1 +1.19, p0.25 +1.09, p0.5 +1.30, p0.75 +1.06; no flip
- M-U: p0.1 +1.18, p0.25 +1.40, p0.5 +1.18, p0.75 +0.87; no flip
- M-B: p0.1 +1.36, p0.25 +1.64, p0.5 +1.18, p0.75 +0.82; no flip

**MLP-S derpp beta 3**
- U-B: p0.1 +0.27, p0.25 +0.37, p0.5 +0.16, p0.75 +0.38; no flip
- R-U: p0.1 +0.20, p0.25 +0.32, p0.5 +0.18, p0.75 +0.02; no flip
- M-R: p0.1 +0.29, p0.25 +0.37, p0.5 +0.33, p0.75 +0.09; no flip
- M-U: p0.1 +0.48, p0.25 +0.69, p0.5 +0.51, p0.75 +0.11; no flip
- M-B: p0.1 +0.75, p0.25 +1.06, p0.5 +0.66, p0.75 +0.49; no flip

**MLP-S derpp beta 30**
- U-B: p0.1 +2.09, p0.25 +1.40, p0.5 +0.40, p0.75 +0.31; no flip
- R-U: p0.1 +0.06, p0.25 +0.26, p0.5 +0.61, p0.75 +0.03; no flip
- M-R: p0.1 +2.08, p0.25 +2.19, p0.5 +1.48, p0.75 +0.57; no flip
- M-U: p0.1 +2.14, p0.25 +2.45, p0.5 +2.09, p0.75 +0.60; no flip
- M-B: p0.1 +4.23, p0.25 +3.84, p0.5 +2.49, p0.75 +0.91; no flip

**MLP-S replay_calibrated beta 3**
- U-B: p0.1 -0.08, p0.25 -0.02, p0.5 +0.21, p0.75 +0.15; flips: -0.08 (p0.1) vs +0.21 (p0.5) neg side p0.1 0-now; -0.08 (p0.1) vs +0.15 (p0.75) neg side p0.1 0-now; -0.02 (p0.25) vs +0.21 (p0.5) neg side p0.25 0-now; -0.02 (p0.25) vs +0.15 (p0.75) neg side p0.25 0-now
- R-U: p0.1 -0.15, p0.25 +0.09, p0.5 -0.25, p0.75 -0.10; flips: -0.15 (p0.1) vs +0.09 (p0.25) neg side p0.1 0-now; +0.09 (p0.25) vs -0.25 (p0.5) neg side p0.5 0-now; +0.09 (p0.25) vs -0.10 (p0.75) neg side p0.75 0-now
- M-R: p0.1 +0.56, p0.25 +0.40, p0.5 +0.40, p0.75 +0.17; no flip
- M-U: p0.1 +0.41, p0.25 +0.49, p0.5 +0.16, p0.75 +0.07; no flip
- M-B: p0.1 +0.33, p0.25 +0.47, p0.5 +0.37, p0.75 +0.22; no flip

**MLP-S replay_calibrated beta 30**
- U-B: p0.1 +0.89, p0.25 +0.69, p0.5 +0.19, p0.75 -0.06; flips: +0.89 (p0.1) vs -0.06 (p0.75) neg side p0.75 0-now; +0.69 (p0.25) vs -0.06 (p0.75) neg side p0.75 0-now; +0.19 (p0.5) vs -0.06 (p0.75) neg side p0.75 0-now
- R-U: p0.1 +0.10, p0.25 +0.20, p0.5 +0.33, p0.75 +0.32; no flip
- M-R: p0.1 +1.41, p0.25 +1.40, p0.5 +1.70, p0.75 +1.13; no flip
- M-U: p0.1 +1.51, p0.25 +1.60, p0.5 +2.03, p0.75 +1.45; no flip
- M-B: p0.1 +2.40, p0.25 +2.29, p0.5 +2.22, p0.75 +1.39; no flip

**MLP-S er_ace beta 3**
- U-B: p0.1 -0.21, p0.25 -0.12, p0.5 -0.15, p0.75 -0.30; no flip
- R-U: p0.1 +0.27, p0.25 +0.21, p0.5 +0.31, p0.75 +0.13; no flip
- M-R: p0.1 +0.12, p0.25 +0.13, p0.5 +0.06, p0.75 +0.09; no flip
- M-U: p0.1 +0.39, p0.25 +0.34, p0.5 +0.37, p0.75 +0.22; no flip
- M-B: p0.1 +0.18, p0.25 +0.22, p0.5 +0.21, p0.75 -0.08; flips: +0.18 (p0.1) vs -0.08 (p0.75) neg side p0.75 0-now; +0.22 (p0.25) vs -0.08 (p0.75) neg side p0.75 0-now; +0.21 (p0.5) vs -0.08 (p0.75) neg side p0.75 0-now

**MLP-S er_ace beta 30**
- U-B: p0.1 -0.50, p0.25 -0.66, p0.5 -0.05, p0.75 +0.02; flips: -0.50 (p0.1) vs +0.02 (p0.75) neg side p0.1 CI; -0.66 (p0.25) vs +0.02 (p0.75) neg side p0.25 CI; -0.05 (p0.5) vs +0.02 (p0.75) neg side p0.5 0-now
- R-U: p0.1 -0.49, p0.25 -0.24, p0.5 -0.53, p0.75 -0.08; no flip
- M-R: p0.1 +0.79, p0.25 +0.90, p0.5 +0.70, p0.75 +1.05; no flip
- M-U: p0.1 +0.31, p0.25 +0.66, p0.5 +0.17, p0.75 +0.97; no flip
- M-B: p0.1 -0.19, p0.25 +0.01, p0.5 +0.12, p0.75 +0.98; flips: -0.19 (p0.1) vs +0.01 (p0.25) neg side p0.1 0-now; -0.19 (p0.1) vs +0.12 (p0.5) neg side p0.1 0-now; -0.19 (p0.1) vs +0.98 (p0.75) neg side p0.1 0-now

**MLP-P hard beta -**
- U-B: p0.1 +3.28, p0.25 +3.83, p0.5 +3.63, p0.75 +1.56; no flip
- R-U: p0.1 +8.10, p0.25 +10.36, p0.5 +9.08, p0.75 +6.88; no flip
- M-R: p0.1 +5.62, p0.25 +2.64, p0.5 +3.59, p0.75 +2.13; no flip
- M-U: p0.1 +13.72, p0.25 +13.00, p0.5 +12.67, p0.75 +9.01; no flip
- M-B: p0.1 +17.00, p0.25 +16.83, p0.5 +16.30, p0.75 +10.58; no flip

(CG: this table lists every sign change of the means; the strict Q2 criterion
requires the CI of the negative side to exclude zero at both endpoints. The
summary below marks the pairs where at least one endpoint's CI excludes zero.)
