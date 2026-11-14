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
