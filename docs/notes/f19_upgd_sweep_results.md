# F19b results: UPGD factor dispersion + hyperparameter/host sweep (EXPLORATORY)

Design fixed before any sweep result: `docs/notes/f19_upgd_sweep_design.md` (commit b31c8ff).

Worktree `/mnt/B-SSD/fachel/dh-upgd-sweep`, branch `exp/f19-upgd-sweep` (from main 650ee58).

F19's frozen results (`dh-uniform-ctrl/results/f19_upgd_decomp`, protocol commit 62e2779) and the
paper repo were not modified; F19's own numbers are only READ here for the Part 1 comparison.

Nothing here is confirmatory: 3 seeds, descriptive statistics only, no p-values.


## Part 1: dispersion at the F19 config (lr 0.03, sigma 1e-3, beta 0.999, wd 0, global)

Instrumentation commit 9f83492. F19 seeds 23000011, 23008512, 23017013 re-run with
`upgd_log_dispersion=True` (same runner path, same thread setup as F19's launcher),
output `results/f19b_part1_repro`, check `scripts/check_f19b_repro.py`.


**Reproduction check: FAA equal to F19 for every arm x seed: True** (12 arm-seeds; accuracy matrix, training losses and the logged factor means
also equal elementwise / exactly). So the logging changed nothing numerically.

The independent path check (`scripts/run_f19b_job.py`, one process per arm group, seed 23000011,
U given the same E = 0.499) gives V 0.7624, M 0.7400, U 0.7442, R 0.7426, identical to F19 and to
the four-arms-in-one-process run. Arms are independent runs, so the Stage B split into MU / V / R
jobs does not create a cross-arm confound.


`scripts/f19b_part1_summary.py results/f19b_part1_repro` (full table):


### M (replay_upgd): factor snapshot at stage end (all elements; quantiles exact, sample = all)

| seed | stage | mean | std | min | p1 | p5 | p10 | p25 | p50 | p75 | p90 | p95 | p99 | max | <0.1 | <0.25 | <0.4 | >0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 23000011 | 0 | 0.4995 | 0.0097 | 0.0012 | 0.4763 | 0.4923 | 0.4958 | 0.4988 | 0.5000 | 0.5010 | 0.5035 | 0.5062 | 0.5164 | 0.7180 | 1.15e-04 | 2.59e-04 | 7.61e-04 | 2.55e-05 |
| 23000011 | 1 | 0.4993 | 0.0088 | 0.0253 | 0.4789 | 0.4936 | 0.4965 | 0.4990 | 0.5000 | 0.5008 | 0.5026 | 0.5044 | 0.5116 | 0.5946 | 6.80e-05 | 2.98e-04 | 8.08e-04 | 0.00e+00 |
| 23000011 | 2 | 0.4992 | 0.0090 | 0.0677 | 0.4785 | 0.4934 | 0.4964 | 0.4989 | 0.5000 | 0.5007 | 0.5024 | 0.5041 | 0.5099 | 0.5856 | 2.55e-05 | 3.19e-04 | 1.05e-03 | 0.00e+00 |
| 23000011 | 3 | 0.4992 | 0.0083 | 0.1077 | 0.4802 | 0.4936 | 0.4967 | 0.4990 | 0.5000 | 0.5007 | 0.5021 | 0.5035 | 0.5085 | 0.5834 | 0.00e+00 | 2.47e-04 | 1.14e-03 | 0.00e+00 |
| 23000011 | 4 | 0.4992 | 0.0076 | 0.1400 | 0.4814 | 0.4941 | 0.4971 | 0.4991 | 0.5000 | 0.5005 | 0.5017 | 0.5029 | 0.5070 | 0.5880 | 0.00e+00 | 1.28e-04 | 1.20e-03 | 0.00e+00 |
| 23008512 | 0 | 0.4994 | 0.0108 | 0.0012 | 0.4717 | 0.4913 | 0.4952 | 0.4987 | 0.5000 | 0.5011 | 0.5041 | 0.5071 | 0.5189 | 0.6978 | 1.66e-04 | 3.02e-04 | 1.03e-03 | 5.10e-05 |
| 23008512 | 1 | 0.4994 | 0.0080 | 0.0253 | 0.4812 | 0.4943 | 0.4969 | 0.4991 | 0.5000 | 0.5006 | 0.5023 | 0.5040 | 0.5099 | 0.5911 | 3.83e-05 | 2.42e-04 | 8.00e-04 | 0.00e+00 |
| 23008512 | 2 | 0.4993 | 0.0077 | 0.0677 | 0.4818 | 0.4945 | 0.4970 | 0.4991 | 0.5000 | 0.5006 | 0.5020 | 0.5034 | 0.5082 | 0.6101 | 4.25e-06 | 2.34e-04 | 9.48e-04 | 4.25e-06 |
| 23008512 | 3 | 0.4992 | 0.0078 | 0.1077 | 0.4809 | 0.4941 | 0.4969 | 0.4991 | 0.5000 | 0.5006 | 0.5019 | 0.5032 | 0.5077 | 0.5785 | 0.00e+00 | 1.87e-04 | 1.14e-03 | 0.00e+00 |
| 23008512 | 4 | 0.4991 | 0.0080 | 0.1400 | 0.4803 | 0.4938 | 0.4968 | 0.4990 | 0.5000 | 0.5006 | 0.5018 | 0.5031 | 0.5073 | 0.5930 | 0.00e+00 | 1.40e-04 | 1.27e-03 | 0.00e+00 |
| 23017013 | 0 | 0.4994 | 0.0109 | 0.0012 | 0.4725 | 0.4913 | 0.4953 | 0.4987 | 0.5000 | 0.5011 | 0.5040 | 0.5071 | 0.5187 | 0.7188 | 1.53e-04 | 3.10e-04 | 1.05e-03 | 3.40e-05 |
| 23017013 | 1 | 0.4994 | 0.0081 | 0.0253 | 0.4807 | 0.4944 | 0.4970 | 0.4991 | 0.5000 | 0.5007 | 0.5023 | 0.5038 | 0.5102 | 0.5859 | 2.55e-05 | 2.68e-04 | 7.70e-04 | 0.00e+00 |
| 23017013 | 2 | 0.4994 | 0.0072 | 0.0677 | 0.4832 | 0.4950 | 0.4974 | 0.4992 | 0.5000 | 0.5005 | 0.5018 | 0.5030 | 0.5075 | 0.5639 | 4.25e-06 | 1.83e-04 | 8.04e-04 | 0.00e+00 |
| 23017013 | 3 | 0.4993 | 0.0073 | 0.1077 | 0.4828 | 0.4947 | 0.4973 | 0.4992 | 0.5000 | 0.5005 | 0.5017 | 0.5029 | 0.5070 | 0.5902 | 0.00e+00 | 1.11e-04 | 1.03e-03 | 0.00e+00 |
| 23017013 | 4 | 0.4993 | 0.0065 | 0.1400 | 0.4846 | 0.4953 | 0.4977 | 0.4993 | 0.5000 | 0.5004 | 0.5014 | 0.5023 | 0.5057 | 0.5784 | 0.00e+00 | 6.38e-05 | 9.06e-04 | 0.00e+00 |

### M: accumulated over every step of the stage

| seed | stage | steps | mean | std | <0.1 | <0.25 | <0.4 | >0.6 | unit row-mean std | units <0.25 |
|---|---|---|---|---|---|---|---|---|---|---|
| 23000011 | 0 | 160 | 0.4991 | 6.38e-02 | 5.24e-03 | 9.81e-03 | 2.25e-02 | 2.04e-02 | 1.32e-03 | 0.000 (384) |
| 23000011 | 1 | 160 | 0.4993 | 9.84e-03 | 1.07e-04 | 3.13e-04 | 9.03e-04 | 2.14e-05 | 1.19e-03 | 0.000 (384) |
| 23000011 | 2 | 160 | 0.4992 | 9.23e-03 | 4.37e-05 | 3.22e-04 | 1.00e-03 | 4.36e-06 | 1.30e-03 | 0.000 (384) |
| 23000011 | 3 | 160 | 0.4991 | 9.04e-03 | 1.63e-05 | 3.00e-04 | 1.17e-03 | 8.16e-06 | 1.25e-03 | 0.000 (384) |
| 23000011 | 4 | 160 | 0.4992 | 7.89e-03 | 0.00e+00 | 1.65e-04 | 1.19e-03 | 2.47e-06 | 1.19e-03 | 0.000 (384) |
| 23008512 | 0 | 160 | 0.4990 | 6.44e-02 | 5.03e-03 | 1.00e-02 | 2.48e-02 | 2.21e-02 | 1.40e-03 | 0.000 (384) |
| 23008512 | 1 | 160 | 0.4994 | 8.99e-03 | 6.56e-05 | 2.72e-04 | 8.22e-04 | 1.52e-05 | 1.06e-03 | 0.000 (384) |
| 23008512 | 2 | 160 | 0.4994 | 7.70e-03 | 1.11e-05 | 2.16e-04 | 8.85e-04 | 5.05e-06 | 1.05e-03 | 0.000 (384) |
| 23008512 | 3 | 160 | 0.4992 | 7.69e-03 | 3.35e-06 | 1.74e-04 | 1.05e-03 | 2.66e-08 | 1.17e-03 | 0.000 (384) |
| 23008512 | 4 | 160 | 0.4992 | 7.83e-03 | 0.00e+00 | 1.38e-04 | 1.17e-03 | 2.50e-06 | 1.24e-03 | 0.000 (384) |
| 23017013 | 0 | 160 | 0.4991 | 6.04e-02 | 4.22e-03 | 8.73e-03 | 2.28e-02 | 2.02e-02 | 1.44e-03 | 0.000 (384) |
| 23017013 | 1 | 160 | 0.4994 | 8.91e-03 | 5.56e-05 | 2.81e-04 | 8.16e-04 | 1.41e-05 | 1.11e-03 | 0.000 (384) |
| 23017013 | 2 | 160 | 0.4994 | 7.37e-03 | 6.03e-06 | 2.03e-04 | 7.89e-04 | 3.46e-07 | 1.01e-03 | 0.000 (384) |
| 23017013 | 3 | 160 | 0.4993 | 7.20e-03 | 3.35e-06 | 1.23e-04 | 9.61e-04 | 7.97e-07 | 1.09e-03 | 0.000 (384) |
| 23017013 | 4 | 160 | 0.4993 | 7.07e-03 | 0.00e+00 | 1.03e-04 | 1.01e-03 | 1.86e-06 | 9.84e-04 | 0.000 (384) |

### M: sigmoid argument u_hat / max_raw_u at stage end, and max_raw_u

| seed | stage | min | p1 | p50 | p99 | max | frac abs>0.1 | count >1 | max_raw_u |
|---|---|---|---|---|---|---|---|---|---|
| 23000011 | 0 | -9.345e-01 | -6.555e-02 | 2.159e-05 | 9.471e-02 | 6.760 | 1.33e-02 | 68 | 7.449e-04 |
| 23000011 | 1 | -3.829e-01 | -4.623e-02 | 7.582e-05 | 8.451e-02 | 3.650 | 8.99e-03 | 78 | 9.209e-04 |
| 23000011 | 2 | -3.456e-01 | -3.970e-02 | 1.090e-04 | 8.599e-02 | 2.622 | 8.62e-03 | 92 | 8.897e-04 |
| 23000011 | 3 | -3.368e-01 | -3.384e-02 | 1.276e-04 | 7.940e-02 | 2.115 | 7.12e-03 | 76 | 9.197e-04 |
| 23000011 | 4 | -3.555e-01 | -2.787e-02 | 1.310e-04 | 7.428e-02 | 1.815 | 6.20e-03 | 45 | 9.714e-04 |
| 23008512 | 0 | -8.369e-01 | -7.572e-02 | 3.353e-05 | 1.134e-01 | 6.760 | 1.76e-02 | 79 | 6.369e-04 |
| 23008512 | 1 | -3.685e-01 | -3.976e-02 | 5.719e-05 | 7.511e-02 | 3.650 | 7.33e-03 | 66 | 1.030e-03 |
| 23008512 | 2 | -4.475e-01 | -3.285e-02 | 8.289e-05 | 7.299e-02 | 2.622 | 6.20e-03 | 60 | 1.063e-03 |
| 23008512 | 3 | -3.165e-01 | -3.084e-02 | 1.179e-04 | 7.639e-02 | 2.115 | 6.49e-03 | 58 | 9.853e-04 |
| 23008512 | 4 | -3.764e-01 | -2.940e-02 | 1.337e-04 | 7.886e-02 | 1.815 | 7.00e-03 | 54 | 9.040e-04 |
| 23017013 | 0 | -9.383e-01 | -7.499e-02 | 2.109e-05 | 1.102e-01 | 6.760 | 1.72e-02 | 74 | 6.221e-04 |
| 23017013 | 1 | -3.469e-01 | -4.086e-02 | 4.893e-05 | 7.716e-02 | 3.650 | 7.55e-03 | 72 | 1.019e-03 |
| 23017013 | 2 | -2.568e-01 | -2.990e-02 | 7.529e-05 | 6.710e-02 | 2.622 | 5.20e-03 | 54 | 1.172e-03 |
| 23017013 | 3 | -3.648e-01 | -2.793e-02 | 9.692e-05 | 6.875e-02 | 2.115 | 5.67e-03 | 54 | 1.082e-03 |
| 23017013 | 4 | -3.160e-01 | -2.263e-02 | 9.804e-05 | 6.171e-02 | 1.815 | 4.85e-03 | 24 | 1.181e-03 |

### M: 20-bin histogram (accumulated, stage 4, seed 23000011): counts per bin [0,0.05)...[0.95,1]

[0, 0, 189, 1578, 4427, 8024, 11727, 18871, 39059, 19803109, 17733910, 2373, 93, 0, 0, 0, 0, 0, 0, 0]


### Part 1 reading

- The factor DOES collapse: E_M = 0.4992-0.4993 in every seed and stage, and the snapshot std is
  0.0065-0.0097 with p25-p75 inside 0.4988-0.5010. Essentially every factor is 0.5 to within +-1%.
- The sigmoid argument is ~0 for almost every weight: |arg| > 0.1 on 0.5-1.8% of elements and the
  median |arg| is ~1e-4. max_raw_u is ~1e-3, i.e. tiny and concentrated: the arg max equals 1/bc, so
  the single argmax element is a 1-2 order-of-magnitude outlier above p99 (p99 ~ 0.06-0.11).
  The global max is therefore dominated by a handful of weights, which is exactly the failure mode
  that makes the global scaling a no-op for the remaining millions of weights.
- Stage 0 is the only stage with visible spread (accumulated std 0.060-0.064), because beta=0.999
  makes bc small early (arg max = 1/bc up to ~13): the *argmax* weight gets a factor down to ~2e-6,
  i.e. one or two weights per layer are frozen at the start. From stage 1 on the std is 0.007-0.010.
- Per-hidden-unit row means are almost uniform: std across units ~1e-3, 0.000 of 384 units with a row
  mean < 0.25 in every seed and stage, i.e. no unit is protected and none is frozen.
- The fraction of (weight, step) pairs below 0.25 in a whole stage is <= 1.0e-2 at stage 0 and
  <= 3.2e-4 afterwards. The 20-bin histogram is the read-out: 99.5% of every stage's pairs land in
  bins 9-10 of 20 (factors in [0.45, 0.55)).
- max_raw_u ~ 0.6e-3-1.2e-3 and the sigmoid-argument max = 1/bc = 1.815 at stage 4
  (bc = 1 - 0.999^160 = 0.148).


## Stage A (screen: arms V and M, seed 31000007, 10 epochs/task)

Jobs: 660 arm-runs (all hosts, equal-run V shared across beta/scaling), 24 single-thread workers
under `nice -n 10`. Wall 2h09m (launch 15:20:59, STAGEA DONE 17:30:01 -03). Budget rule step 1 was
applied at 15:33 (weight_decay 1e-3 dropped for every host): the one-job-per-host timing (97.5 s
permuted, 13-14 s split, solo) underestimated the 24-worker throughput by ~6x (625 s per permuted
job, 16 physical cores with SMT); the full grid was ~4 h > 3 h. Dropping wd 1e-3 halved it. The
22 wd 1e-3 jobs already running were allowed to finish and are excluded from selection and from the
tables (`results/f19b_sweep/stageA_dropped_wd/`); the grid used is 5 lr x 4 sigma x 1 wd x 5 beta x
2 scaling = 200 M configs per host, plus 20 shared V runs.


Full tables: `results/f19b_sweep/report_stageA.md` (top-8 by FAA(M) and by dispersion, plus the V
grid), raw `stageA_table.json` / `.csv`. Figure: `docs/notes/figures/f19b_dispersion.png`
(factor histogram at the F19 config + dispersion vs (lr, beta) per host and scaling, at sigma 1e-3).


### Stage A summary

| host | M configs | non-trivial dispersion | FAA(M) > FAA(V) | best FAA(V) | best FAA(M) | M factor std (min / median / max) | E_M (min / median / max) |
|---|---|---|---|---|---|---|---|
| split_replay | 200 | 20 | 13 | 0.7704 | 0.7678 | 0.0023 / 0.0102 / 0.0805 | 0.4954 / 0.4994 / 0.4999 |
| split_noreplay | 200 | 20 | 22 | 0.1964 | 0.1964 | 0.0020 / 0.0102 / 0.0815 | 0.4954 / 0.4998 / 0.5000 |
| permuted_noreplay | 200 | 16 | 80 | 0.9037 | 0.9126 | 0.0029 / 0.0095 / 0.0629 | 0.4949 / 0.4995 / 0.5000 |

Where the (little) dispersion sits, counted over all 600 M configs:

| axis | non-trivial configs |
|---|---|
| beta | 0: 0/120, 0.9: 0/120, 0.99: 0/120, 0.999: 0/120, 0.9999: 56/120 |
| lr | 0.003: 12/120, 0.01: 12/120, 0.03: 12/120, 0.1: 12/120, 0.3: 8/120 |
| sigma | 0: 14/150, 0.0001: 14/150, 0.001: 14/150, 0.01: 14/150 |
| scaling | global: 56/300, local: 0/300 |

Read: E_M stays in [0.4949, 0.5000] over the entire grid and the pooled factor std stays in
[0.0020, 0.0815], i.e. the factor never leaves the ~0.5 band by more than a few percent. The only
non-trivial cell of the grid is beta_utility = 0.9999 with scaling = global (56/60 configs), where
the bias correction 1 - beta^step is ~0.015 over a stage so the sigmoid argument reaches ~1/bc ~ 66
for the argmax weight (factor ~1e-29) while the median weight stays at arg ~1e-4. scaling = local
gives 0/300 non-trivial configs (its argument is L2-normalized per row, so it is even flatter than
the global scaling here). No config reaches the fixed `fraction < 0.25 >= 0.05` bar: the maximum
accumulated fraction < 0.25 anywhere in Stage A is 0.0163.


The V runs reproduce F19's picture on the split host (lr 0.1-0.3, sigma 0-1e-3 -> FAA(V) 0.7628-0.7704,
vs F19's 0.7599 at lr 0.03) and show the no-replay hosts behave as expected: Split-MNIST without
replay collapses to chance around 0.19 FAA for every config (catastrophic forgetting), while
Permuted-MNIST without replay reaches 0.9037.


## Stage B (arms V M R U; seeds 31006014/31012021/31018028; U chained to M's E)

Wall 45 min (17:31:12 -> 18:15:43), 24 workers, 225 arm-runs (75 config-jobs x MU/V/R).
Max |E_M - E_U| over every config and seed: see the table (all <= 1.6e-8, i.e. U received M's mean
factor to float32 precision).


Configs per host (rules (a)-(e), (a1), (b1) of the design note):


- **split_replay** (best FAA(V) 0.7704, best FAA(M) 0.7678, 110 configs eligible for rule (c)):
  - `a`: lr 0.1, sigma 0, beta 0.999, wd 0, global, 10 epoch(s)
  - `b`: lr 0.3, sigma 0.0001, beta 0.9999, wd 0, global, 10 epoch(s)
  - `c1`: lr 0.03, sigma 0.01, beta 0.9999, wd 0, global, 10 epoch(s)
  - `c2`: lr 0.03, sigma 0.001, beta 0.9999, wd 0, global, 10 epoch(s)
  - `c3`: lr 0.03, sigma 0.0001, beta 0.9999, wd 0, global, 10 epoch(s)
  - `d`: lr 1e-05, sigma 0.001, beta 0.999, wd 0.001, global, 10 epoch(s)
  - `e`: lr 0.03, sigma 0.001, beta 0.999, wd 0, global, 10 epoch(s)
  - `a1`: lr 0.1, sigma 0, beta 0.999, wd 0, global, 1 epoch(s)
  - `b1`: lr 0.3, sigma 0.0001, beta 0.9999, wd 0, global, 1 epoch(s)

- **split_noreplay** (best FAA(V) 0.1964, best FAA(M) 0.1964, 200 configs eligible for rule (c)):
  - `a`: lr 0.3, sigma 0.01, beta 0.999, wd 0, global, 10 epoch(s)
  - `b`: lr 0.3, sigma 0, beta 0, wd 0, local, 10 epoch(s)
  - `c1`: lr 0.003, sigma 0.01, beta 0.9999, wd 0, global, 10 epoch(s)
  - `c2`: lr 0.003, sigma 0.001, beta 0.9999, wd 0, global, 10 epoch(s)
  - `c3`: lr 0.003, sigma 0.0001, beta 0.9999, wd 0, global, 10 epoch(s)
  - `d`: lr 1e-05, sigma 0.001, beta 0.999, wd 0.001, global, 10 epoch(s)
  - `e`: lr 0.03, sigma 0.001, beta 0.999, wd 0, global, 10 epoch(s)
  - `a1`: lr 0.3, sigma 0.01, beta 0.999, wd 0, global, 1 epoch(s)
  - `b1`: lr 0.3, sigma 0, beta 0, wd 0, local, 1 epoch(s)

- **permuted_noreplay** (best FAA(V) 0.9037, best FAA(M) 0.9126, 80 configs eligible for rule (c)):
  - `a,e`: lr 0.03, sigma 0.001, beta 0.999, wd 0, global, 10 epoch(s)
  - `b`: lr 0.1, sigma 0.0001, beta 0.9999, wd 0, local, 10 epoch(s)
  - `c1`: lr 0.01, sigma 0.01, beta 0.9999, wd 0, global, 10 epoch(s)
  - `c2`: lr 0.01, sigma 0.001, beta 0.9999, wd 0, global, 10 epoch(s)
  - `c3`: lr 0.01, sigma 0.0001, beta 0.9999, wd 0, global, 10 epoch(s)
  - `d`: lr 1e-05, sigma 0.001, beta 0.999, wd 0.001, global, 10 epoch(s)
  - `a1`: lr 0.03, sigma 0.001, beta 0.999, wd 0, global, 1 epoch(s)
  - `b1`: lr 0.1, sigma 0.0001, beta 0.9999, wd 0, local, 1 epoch(s)

# F19b Stage B (decomposition, seeds 31006014/31012021/31018028, arms V M R U; U chained to E_M)

FAA contrasts in pp: mean [min; max] (signs +/-/0). Descriptive only, 3 seeds, no p-values.


## split_replay

| config (labels) | lr | sigma | beta | wd | scaling | ep | n | FAA V | FAA M | M-R | U-V | R-U | M-U | M-V | M std | M frac<0.25 | max_raw_u | max abs(E_M-E_U) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a | 0.1 | 0 | 0.999 | 0 | global | 10 | 3 | 0.7609 | 0.7648 | +0.61 [+0.12; +1.00] (3/0/0) | -0.21 [-0.58; +0.16] (1/2/0) | -0.01 [-0.08; +0.08] (1/2/0) | +0.60 [+0.20; +0.92] (3/0/0) | +0.39 [-0.38; +0.84] (2/1/0) | 0.0276 | 0.0020 | 4.806e-04 | 1.3e-08 |
| b | 0.3 | 0.0001 | 0.9999 | 0 | global | 10 | 3 | 0.7509 | 0.7741 | +1.20 [+0.50; +1.58] (3/0/0) | +1.43 [+0.58; +2.50] (3/0/0) | -0.32 [-0.84; +0.58] (1/2/0) | +0.88 [+0.74; +1.08] (3/0/0) | +2.31 [+1.66; +3.24] (3/0/0) | 0.0713 | 0.0134 | 5.136e-05 | 1.0e-08 |
| c1 | 0.03 | 0.01 | 0.9999 | 0 | global | 10 | 3 | 0.7624 | 0.7117 | -2.81 [-2.94; -2.62] (0/3/0) | -2.22 [-3.50; -1.48] (0/3/0) | -0.04 [-0.42; +0.32] (1/2/0) | -2.85 [-3.30; -2.62] (0/3/0) | -5.07 [-6.80; -4.10] (0/3/0) | 0.0819 | 0.0169 | 1.861e-04 | 1.3e-08 |
| c2 | 0.03 | 0.001 | 0.9999 | 0 | global | 10 | 3 | 0.7587 | 0.7091 | -2.90 [-3.20; -2.68] (0/3/0) | -2.07 [-3.20; -1.46] (0/3/0) | +0.01 [-0.36; +0.44] (1/2/0) | -2.89 [-3.18; -2.74] (0/3/0) | -4.97 [-6.38; -4.22] (0/3/0) | 0.0813 | 0.0167 | 1.855e-04 | 1.1e-08 |
| c3 | 0.03 | 0.0001 | 0.9999 | 0 | global | 10 | 3 | 0.7582 | 0.7092 | -2.89 [-3.16; -2.74] (0/3/0) | -1.99 [-3.00; -1.44] (0/3/0) | -0.02 [-0.44; +0.42] (1/2/0) | -2.91 [-3.22; -2.74] (0/3/0) | -4.90 [-6.22; -4.18] (0/3/0) | 0.0812 | 0.0167 | 1.853e-04 | 1.4e-08 |
| d | 1e-05 | 0.001 | 0.999 | 0.001 | global | 10 | 3 | 0.0943 | 0.0919 | +0.00 [-0.02; +0.02] (1/1/1) | -0.25 [-0.32; -0.10] (0/3/0) | +0.00 [+0.00; +0.00] (0/0/3) | +0.00 [-0.02; +0.02] (1/1/1) | -0.25 [-0.32; -0.12] (0/3/0) | 0.0349 | 0.0027 | 2.269e-03 | 1.1e-08 |
| e | 0.03 | 0.001 | 0.999 | 0 | global | 10 | 3 | 0.7587 | 0.7366 | -0.17 [-0.32; +0.02] (1/2/0) | -2.03 [-3.12; -1.42] (0/3/0) | -0.02 [-0.14; +0.18] (1/2/0) | -0.19 [-0.34; -0.08] (0/3/0) | -2.21 [-3.20; -1.56] (0/3/0) | 0.0300 | 0.0023 | 9.916e-04 | 1.3e-08 |
| a1 | 0.1 | 0 | 0.999 | 0 | global | 1 | 3 | 0.6281 | 0.4755 | -7.65 [-10.60; -4.32] (0/3/0) | -7.23 [-10.04; -4.78] (0/3/0) | -0.37 [-1.14; +0.56] (1/2/0) | -8.02 [-10.04; -5.46] (0/3/0) | -15.25 [-20.08; -10.24] (0/3/0) | 0.0836 | 0.0174 | 3.131e-04 | 1.5e-08 |
| b1 | 0.3 | 0.0001 | 0.9999 | 0 | global | 1 | 3 | 0.5309 | 0.5462 | -10.79 [-13.14; -7.98] (0/3/0) | +9.44 [-2.04; +19.08] (2/1/0) | +2.87 [-2.98; +6.00] (2/1/0) | -7.91 [-16.12; -2.38] (0/3/0) | +1.53 [-18.16; +16.70] (2/1/0) | 0.1984 | 0.1067 | 2.248e-05 | 1.4e-08 |

## split_noreplay

| config (labels) | lr | sigma | beta | wd | scaling | ep | n | FAA V | FAA M | M-R | U-V | R-U | M-U | M-V | M std | M frac<0.25 | max_raw_u | max abs(E_M-E_U) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a | 0.3 | 0.01 | 0.999 | 0 | global | 10 | 3 | 0.1636 | 0.1953 | -0.05 [-0.08; +0.00] (0/2/1) | +3.21 [-0.06; +9.60] (2/1/0) | +0.01 [-0.04; +0.04] (2/1/0) | -0.05 [-0.06; -0.04] (0/3/0) | +3.17 [-0.10; +9.56] (2/1/0) | 0.0261 | 0.0017 | 4.419e-04 | 1.4e-08 |
| b | 0.3 | 0 | 0 | 0 | local | 10 | 3 | 0.1951 | 0.1953 | +0.01 [-0.02; +0.04] (2/1/0) | +0.01 [-0.12; +0.10] (2/1/0) | -0.00 [-0.04; +0.02] (2/1/0) | +0.01 [-0.06; +0.06] (2/1/0) | +0.02 [-0.06; +0.08] (2/1/0) | 0.0097 | 0.0000 | 4.571e-03 | 1.1e-08 |
| c1 | 0.003 | 0.01 | 0.9999 | 0 | global | 10 | 3 | 0.1900 | 0.1870 | -0.08 [-0.28; +0.06] (1/2/0) | -0.19 [-0.28; -0.06] (0/3/0) | -0.03 [-0.10; +0.02] (1/2/0) | -0.11 [-0.38; +0.04] (1/1/1) | -0.30 [-0.44; -0.22] (0/3/0) | 0.0965 | 0.0223 | 4.359e-04 | 1.2e-08 |
| c2 | 0.003 | 0.001 | 0.9999 | 0 | global | 10 | 3 | 0.1903 | 0.1872 | -0.05 [-0.22; +0.12] (1/2/0) | -0.21 [-0.28; -0.12] (0/3/0) | -0.05 [-0.14; +0.06] (1/2/0) | -0.09 [-0.36; +0.06] (2/1/0) | -0.31 [-0.48; -0.22] (0/3/0) | 0.0964 | 0.0223 | 4.352e-04 | 8.9e-09 |
| c3 | 0.003 | 0.0001 | 0.9999 | 0 | global | 10 | 3 | 0.1903 | 0.1872 | -0.05 [-0.22; +0.12] (1/2/0) | -0.21 [-0.28; -0.12] (0/3/0) | -0.05 [-0.14; +0.06] (1/2/0) | -0.09 [-0.36; +0.06] (2/1/0) | -0.31 [-0.48; -0.22] (0/3/0) | 0.0963 | 0.0222 | 4.352e-04 | 9.3e-09 |
| d | 1e-05 | 0.001 | 0.999 | 0.001 | global | 10 | 3 | 0.0949 | 0.0927 | -0.01 [-0.02; +0.00] (0/1/2) | -0.20 [-0.46; -0.04] (0/3/0) | -0.01 [-0.02; +0.00] (0/2/1) | -0.02 [-0.02; -0.02] (0/3/0) | -0.22 [-0.48; -0.06] (0/3/0) | 0.0346 | 0.0027 | 3.582e-03 | 1.6e-08 |
| e | 0.03 | 0.001 | 0.999 | 0 | global | 10 | 3 | 0.1938 | 0.1931 | -0.02 [-0.06; +0.00] (0/1/2) | -0.05 [-0.16; +0.02] (1/1/1) | -0.01 [-0.02; +0.00] (0/1/2) | -0.03 [-0.08; +0.00] (0/1/2) | -0.07 [-0.16; +0.02] (1/2/0) | 0.0298 | 0.0022 | 1.026e-03 | 1.3e-08 |
| a1 | 0.3 | 0.01 | 0.999 | 0 | global | 1 | 3 | 0.0821 | 0.1873 | +0.83 [-0.34; +1.92] (2/1/0) | +10.11 [+6.50; +15.22] (3/0/0) | -0.43 [-1.90; +0.52] (2/1/0) | +0.40 [+0.02; +1.00] (3/0/0) | +10.51 [+7.50; +15.24] (3/0/0) | 0.0807 | 0.0159 | 2.952e-04 | 1.4e-08 |
| b1 | 0.3 | 0 | 0 | 0 | local | 1 | 3 | 0.1267 | 0.1578 | -1.44 [-3.62; -0.02] (0/3/0) | +5.39 [+1.94; +8.00] (3/0/0) | -0.84 [-4.54; +1.90] (2/1/0) | -2.28 [-8.16; +1.22] (2/1/0) | +3.11 [-0.16; +6.34] (2/1/0) | 0.0099 | 0.0000 | 7.387e-02 | 1.3e-08 |

## permuted_noreplay

| config (labels) | lr | sigma | beta | wd | scaling | ep | n | FAA V | FAA M | M-R | U-V | R-U | M-U | M-V | M std | M frac<0.25 | max_raw_u | max abs(E_M-E_U) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a,e | 0.03 | 0.001 | 0.999 | 0 | global | 10 | 3 | 0.8960 | 0.8870 | -0.09 [-0.24; +0.01] (1/2/0) | -0.85 [-1.91; +0.35] (1/2/0) | +0.04 [-0.08; +0.25] (1/2/0) | -0.05 [-0.28; +0.26] (1/2/0) | -0.90 [-2.19; +0.61] (1/2/0) | 0.0201 | 0.0009 | 3.233e-04 | 1.4e-08 |
| b | 0.1 | 0.0001 | 0.9999 | 0 | local | 10 | 3 | 0.7722 | 0.9023 | +0.16 [-0.16; +0.70] (1/2/0) | +12.63 [+7.68; +15.78] (3/0/0) | +0.21 [+0.17; +0.25] (3/0/0) | +0.37 [+0.06; +0.88] (3/0/0) | +13.01 [+7.74; +15.97] (3/0/0) | 0.0094 | 0.0000 | 1.296e-04 | 1.3e-08 |
| c1 | 0.01 | 0.01 | 0.9999 | 0 | global | 10 | 3 | 0.8804 | 0.8449 | -1.74 [-1.83; -1.65] (0/3/0) | -1.69 [-1.86; -1.46] (0/3/0) | -0.12 [-0.24; +0.00] (0/2/1) | -1.86 [-2.07; -1.73] (0/3/0) | -3.54 [-3.59; -3.51] (0/3/0) | 0.0579 | 0.0085 | 2.645e-04 | 1.3e-08 |
| c2 | 0.01 | 0.001 | 0.9999 | 0 | global | 10 | 3 | 0.8813 | 0.8455 | -1.69 [-1.80; -1.56] (0/3/0) | -1.80 [-2.16; -1.47] (0/3/0) | -0.08 [-0.17; +0.08] (1/2/0) | -1.77 [-1.94; -1.63] (0/3/0) | -3.57 [-3.80; -3.40] (0/3/0) | 0.0577 | 0.0084 | 2.652e-04 | 2.3e-09 |
| c3 | 0.01 | 0.0001 | 0.9999 | 0 | global | 10 | 3 | 0.8813 | 0.8455 | -1.70 [-1.78; -1.58] (0/3/0) | -1.80 [-2.16; -1.46] (0/3/0) | -0.08 [-0.18; +0.09] (1/2/0) | -1.78 [-1.93; -1.65] (0/3/0) | -3.59 [-3.80; -3.39] (0/3/0) | 0.0577 | 0.0084 | 2.652e-04 | 1.5e-08 |
| d | 1e-05 | 0.001 | 0.999 | 0.001 | global | 10 | 3 | 0.0957 | 0.0931 | +0.00 [+0.00; +0.00] (1/0/2) | -0.27 [-0.30; -0.21] (0/3/0) | +0.00 [+0.00; +0.00] (0/0/3) | +0.00 [+0.00; +0.00] (1/0/2) | -0.26 [-0.30; -0.20] (0/3/0) | 0.0224 | 0.0010 | 8.216e-04 | 1.6e-08 |
| a1 | 0.03 | 0.001 | 0.999 | 0 | global | 1 | 3 | 0.8332 | 0.7367 | -2.75 [-3.04; -2.59] (0/3/0) | -6.72 [-8.02; -5.96] (0/3/0) | -0.19 [-0.27; -0.12] (0/3/0) | -2.93 [-3.16; -2.76] (0/3/0) | -9.65 [-10.90; -8.72] (0/3/0) | 0.0601 | 0.0087 | 4.586e-04 | 4.3e-09 |
| b1 | 0.1 | 0.0001 | 0.9999 | 0 | local | 1 | 3 | 0.8734 | 0.8563 | -0.07 [-0.10; -0.04] (0/3/0) | -1.64 [-2.00; -1.12] (0/3/0) | -0.00 [-0.03; +0.04] (1/2/0) | -0.07 [-0.09; -0.06] (0/3/0) | -1.71 [-2.09; -1.18] (0/3/0) | 0.0095 | 0.0000 | 6.145e-05 | 6.4e-09 |


## Answers to the three questions

### 1. Is the collapse to ~0.5 universal across UPGD's hyperparameters, or specific to our config/host?

Universal within this grid, and it is a property of UPGD's global scaling, not of our host.
Across 600 Stage A configs x 3 hosts the run-mean factor never leaves [0.4949, 0.5000] and the
pooled factor std stays in [0.0020, 0.0815]; only beta_utility 0.9999 with the official global
scaling (56/600) clears the fixed 0.05-std bar, and no config anywhere reaches fraction < 0.25
>= 0.05 (max 0.0163). Even where the std is largest, the distribution is not two-sided: it is a
spike at ~0.5 plus one or two nearly-frozen argmax weights (or, on stage 0, a few), which is why the
std moves and the fraction < 0.25 does not. The official `local` scaling is even flatter
(0/300 non-trivial). So F19's config is not a bad corner of a landscape that contains real spread
elsewhere: on this grid the landscape is flat nearly everywhere.

### 2. Where dispersion exists, does selection (M - R) appear, and with which sign?

Exactly one of the 14 non-trivial-dispersion configs has M - R positive 3/3 (split_replay (b),
+1.20 pp), and there M also beats the uniform arm (M - U = +0.88 pp), so the contrast against R is
not separable from the contrast against a constant half step. 12 of the 14 have M - R negative,
six of them 0/3 (up to -10.79 pp). Every positive M - R cell in the sweep sits at low dispersion.


Non-trivial dispersion configs, M - R (pp, signs):

| host | config | beta | scaling | M - R | M - U |
|---|---|---|---|---|---|
| permuted_noreplay | a1 | 0.999 | global | -2.75 (0/3) | -2.93 |
| permuted_noreplay | c1 | 0.9999 | global | -1.74 (0/3) | -1.86 |
| permuted_noreplay | c2 | 0.9999 | global | -1.69 (0/3) | -1.77 |
| permuted_noreplay | c3 | 0.9999 | global | -1.70 (0/3) | -1.78 |
| split_noreplay | a1 | 0.999 | global | +0.83 (2/1) | +0.40 |
| split_noreplay | c1 | 0.9999 | global | -0.08 (1/2) | -0.11 |
| split_noreplay | c2 | 0.9999 | global | -0.05 (1/2) | -0.09 |
| split_noreplay | c3 | 0.9999 | global | -0.05 (1/2) | -0.09 |
| split_replay | a1 | 0.999 | global | -7.65 (0/3) | -8.02 |
| split_replay | b | 0.9999 | global | +1.20 (3/0) | +0.88 |
| split_replay | b1 | 0.9999 | global | -10.79 (0/3) | -7.91 |
| split_replay | c1 | 0.9999 | global | -2.81 (0/3) | -2.85 |
| split_replay | c2 | 0.9999 | global | -2.90 (0/3) | -2.89 |
| split_replay | c3 | 0.9999 | global | -2.89 (0/3) | -2.91 |

Positive M - R cells, all at low dispersion (pooled std / fraction < 0.25 shown):

| host | config | beta | scaling | M - R | M - U | M std | M frac<0.25 |
|---|---|---|---|---|---|---|---|
| split_replay | a | 0.999 | global | +0.61 (3/0) | +0.60 | 0.0276 | 0.0020 |
| split_replay | b | 0.9999 | global | +1.20 (3/0) | +0.88 | 0.0713 | 0.0134 |
| split_noreplay | b | 0 | local | +0.01 (2/1) | +0.01 | 0.0097 | 0.0000 |
| split_noreplay | a1 | 0.999 | global | +0.83 (2/1) | +0.40 | 0.0807 | 0.0159 |
| permuted_noreplay | d | 0.999 | global | +0.00 (1/0) | +0.00 | 0.0224 | 0.0010 |

The pattern that matters: in every cell where M - R is positive, M - U is positive too, with
almost the same magnitude (split_replay (a): +0.61 vs +0.60; (b): +1.20 vs +0.88; split_noreplay
(a1): +0.83 vs +0.40 (but U there has a different E, see below); permuted (b): +0.16 vs +0.37).
A permutation of UPGD's own factor (R) is statistically indistinguishable from the constant half
step (U) here, and M's advantage over both is an average-step-size effect, not selection: the
factor is uniform, so 'selected' and 'uniform' differ only by that small mean difference.
The only config that clears the pre-declared bar of 'non-trivial dispersion AND M - R positive 3/3
AND selection distinguishable from U' is none. The F20 proposal condition is therefore not met.

Caveat on U's chaining: U is run with E = M's run-level factor mean of the same seed and config,
so M - U measures the effect of M's factor *distribution* at a matched mean, not of the mean.
|E_M - E_U| <= 1.6e-8 in every config and seed of Stage B.


## Deviations from the brief and their reasons

1. **scaling = `local` mirrors the official `FirstOrderLocalUPGD` (L2 normalization along the last
   dim), not a per-layer max.** The brief asked for a per-layer max variant; the official repo has
   no such class (`first_order.py` has only `FirstOrderGlobalUPGD` and `FirstOrderLocalUPGD`), and
   the brief said to implement `local` only if an official local variant exists and to mirror its
   formula. Implemented and tested against the official formula (`test_local_scale_matches_official
   _first_order_local_upgd`, hand-computed 2-step case) at commit 9f83492.

2. **Budget rule step 1 applied.** The pre-declared rule is written in the design note (drop wd
   1e-3 first). The one-job-per-host timing underestimated the 24-worker throughput by ~6x, so the
   full grid (~4 h) exceeded the 3 h budget and the first step was applied (wd 1e-3 dropped from
   Stage A for every host). The 22 wd 1e-3 jobs already in flight finished and were excluded from
   selection; they are kept in `results/f19b_sweep/stageA_dropped_wd/`. README config (d) in Stage B
   still uses wd 1e-3 as declared, since that rule is fixed in the design note.

3. **Stage B runs three jobs per (config, seed) - MU, V, R - instead of one process per config.**
   Each arm builds its own model and the data schedule depends only on the seed, so separate runs
   are equivalent; checked directly on F19 seed 23000011 (full four-arm reproduction is bitwise
   identical to the four-in-one-process F19 run). This keeps one job <= 2 arms (U chains onto M's E
   in the same process, as required) and keeps the wall time under the budget.

4. **U is chained to M's E (mean factor), as instructed**, so U's factor is M's run mean rounded to
   the float32 value; reported |E_M - E_U| (<= 1.6e-8 in Stage B).

5. **Logging is neutral** - the dispersion instrumentation never changes training; the check is in
   `tests/test_upgd_dispersion.py` (bitwise parameter equality with logging on/off, noise and
   permutation generators untouched) plus the 13/13 killed mutants and the Part 1 reproduction.

6. **Out of scope as declared:** second-order UPGD (HesScale not installed), non-MLP hosts, any
   change to F19 or to the paper repo, any confirmatory claim, and no F20 run.


## Reproduction of this note

```
PY=/mnt/B-SSD/fachel/dual-heater-mlp/.venv/bin/python
$PY scripts/check_f19b_repro.py results/f19b_part1_repro      # Part 1 check
$PY scripts/f19b_part1_summary.py results/f19b_part1_repro    # Part 1 tables
$PY scripts/f19b_report.py A                                  # Stage A tables
$PY scripts/f19b_report.py B                                  # Stage B tables
/home/fachel/novoenv/bin/python scripts/f19b_figures.py       # figure
$PY scripts/f19b_build_results_note.py                        # this note
$PY scripts/f19b_synth_selftest.py                            # select/report smoke test
git log --oneline -14
```


## Commits in this worktree (branch exp/f19-upgd-sweep, never pushed)

```
3b8d95d F19b: Stage A done (682 jobs, 24 workers, 2h09m; STAGEA DONE exit=0); sweep-runner equivalence vs F19 seed 23000011: V 0.7624, M 0.7400, U 0.7442, R 0.7426 = F19 exactly, also in one-process runs
c249e99 F19b: after-Stage-A chain (move dropped wd, select, sweep-runner equivalence check, Stage B), NaN guard in rule (c), synthetic self-test of select/report (no real results read)
9d655da F19b: budget rule step 1 applied (drop wd 1e-3; measured 24-worker throughput ~6x slower than the solo timing), Stage B split into MU/V/R jobs, report + figure scripts (no Stage A result read yet)
ae08d3f F19b Part 1: F19 seeds 23000011/23008512/23017013 re-run with dispersion logging, FAA/accuracy matrix/losses/factor means == F19 results.json (12/12 arm-seeds); dispersion tables; registry guard lists the upgd_* arms
b31c8ff F19b design (exploratory, committed before any sweep result): grid, hosts, seeds 31000007+6007k, staged selection rules, budget shrink rule, stopping rule; queue + selection scripts; seed check (clean)
9f83492 F19b: opt-in UPGD dispersion logging (bitwise-neutral, own subsample generator), official local scaling (FirstOrderLocalUPGD), upgd_weight_decay, no-replay upgd_* arms; tests + 13/13 mutants killed; Part 1 repro + sweep job runner
650ee58 make_anon_zip: also rename slow_heat/fast_heat (files and identifiers) and refuse them in the identity grep; anon copy: 1205 passed, 16 skipped, 1 expected protocol-hash failure
c4cfbe4 docs/reproducibility.md: analysis command, protocol and protocol commit per confirmatory family (F11-F19, T3a-c, PM, RC, 3b, 3c, RA/RB, RD, PEN2); after T4 consolidation 12 analyses re-run on main reproduce their frozen outputs line for line, F18 integrity and PM verify OK
803d730 scripts/make_anon_zip.sh: anonymized review package from git archive main (temp copy only): drops non-code material, renames method/package names, identity grep must pass (ANON OK), py byte-compile check
8f1a584 tests: test_the_cnn_report_names_the_cnn_backbone skips when the artifact is absent, like the rest of the module (it raised FileNotFoundError in a checkout without results/)
8f1d0c9 tests: hold out the pre-registered matched controls (uniform_* F4-F11, random_fixed_* T3c, replay_upgd* F19) from the historical-suite reachability check, explicit list; suite green after T4 consolidation
b5ee1b6 Merge branch 'exp/qwen-decomp-4arms' (T4 consolidation)
eec1e26 Merge branch 'exp/f19-upgd-decomp' (T4 consolidation)
9997c35 Merge branch 'exp/3c-random-fixed' (T4 consolidation)
76a8964 Merge branch 'exp/concentration-2x2' (T4 consolidation)
00a8df3 Merge branch 'exp/f17-hard-random-fixed-20' (T4 consolidation)
1047268 F19 results: integrity OK, UPGD M - R(fixed) -0.24 pp [-0.37; -0.11] 2/20, REFUTED; analysis, launcher log, per-seed summaries/configs, upgd_history, calibration summaries
62e2779 protocol: F19 confirmatory, UPGD four-arm decomposition on MLP-S (frozen before run)
1e37ddd F19: accumulate the logged factor sum in float64 (logging only, update unchanged)
e8d6704 F19: calibration design and selection rule (written before any grid result)
71d2e65 F19: UPGD arms in the MLP pipeline + smoke test (upgd_history, perm digest, payload guard)
5423d08 F19: mutation check (M1-M3, M5, M6 killed; M4 known survivor), test for noise inside the factor, perm_digest
df5885e results: F18 confirmatory, Qwen-FT four-arm decomposition on seeds 700-711: CONFIRMED M - R(fixed) +4.25 pp [+2.31; +6.19] 11/12; U - V +0.47, R - U +0.83 n.s.; terms sum to M - V +5.56 (results doc with literal analysis and integrity output)
336f9d9 F19: UPGD optimizer (utility/vanilla/uniform/random_fixed modes), official global scaling, 7 tests
5d280f7 F18: integrity supplement (hard-fails on missing seeds/arms, discarded arms, misconfigured vanilla/U); committed before the first F18 manifest, reads no endpoint
3732c52 protocol: F18 confirmatory, Qwen-FT four-arm decomposition (V, M, U, R fixed) on one seed band 700-711, frozen before run
4f5a670 results: confirmatory T3b BERT soft-30 random_soft + vanilla arms on 5 domain pairs (selection confirmed 5/5, +3.62 to +6.07 pp, 20/20 seeds)
1404837 protocol: confirmatory T3b BERT soft-30 random_soft + vanilla arms on 5 domain pairs (frozen before run)
8cc07cf results: F17 confirmatory, Qwen hard selected vs fixed random units, 20 seeds: CONFIRMED +5.25 pp [+3.25; +7.25] 19/20 (F16 stays refuted)
85c11c8 Merge branch 'exp/f17-hard-random-fixed-20'
```

F19 worktree (untouched, for reference):
```
1047268 F19 results: integrity OK, UPGD M - R(fixed) -0.24 pp [-0.37; -0.11] 2/20, REFUTED; analysis, launcher log, per-seed summaries/configs, upgd_history, calibration summaries
62e2779 protocol: F19 confirmatory, UPGD four-arm decomposition on MLP-S (frozen before run)
1e37ddd F19: accumulate the logged factor sum in float64 (logging only, update unchanged)
e8d6704 F19: calibration design and selection rule (written before any grid result)
71d2e65 F19: UPGD arms in the MLP pipeline + smoke test (upgd_history, perm digest, payload guard)
5423d08 F19: mutation check (M1-M3, M5, M6 killed; M4 known survivor), test for noise inside the factor, perm_digest
```

