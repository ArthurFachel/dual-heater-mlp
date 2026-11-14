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
