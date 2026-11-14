# 5 Results

Signs are oriented so that **positive = better for the first arm** in every
cell. For the language model the endpoint is a loss, so we report the loss
reduction (U - M in nats, etc.). C = confirmatory primary contrast;
S = pre-registered secondary (declared before the run, no family correction);
c = descriptive contrast from a confirmatory run (outside the tested family);
E = exploratory. Intervals are 95% paired t intervals; "k/n" counts seeds in
favor of the first arm.

## 5.1 The method beats matched plasticity everywhere it was tested

M - U was pre-registered 11 times in four settings (4 baselines in MLP-S, 5 domain
pairs in BERT, LM-410M, Qwen-FT) and confirmed 11 times. Effect sizes are
modest. In MLP-S the method adds +0.39 to +1.91 pp of FAA over a baseline that
received the same mean plasticity. In BERT it adds +2.93 to +5.20 pp of task-1
retention, with FAA also in favor in all five pairs (+0.84 to +2.40 pp,
descriptive) and acquisition of task 2 lower by 0.4 to 1.4 pp. In LM-410M it
removes 10.7% of the forgetting of the uniform arm. In Qwen-FT the gain is
+5.67 pp of first-task retention with no visible acquisition cost
(-0.10 pp [-1.99, +1.79] on the last task, descriptive).

The generative LoRA host (3b) adds M - U as a pre-registered secondary: exact
beats the lr control matched to its E by +6.04 pp of AP (10/10). We do not
count it among the 11 primaries.

## 5.2 Table 1: where the gain comes from

| host (endpoint) | plasticity U - V | shape R - U | selection M - R | M - U (shape + selection) |
|---|---|---|---|---|
| MLP-S + DER++ (FAA, pp) | +1.59 [+1.11, +2.06] 19/20 S | +0.47 [+0.15, +0.80] 15/20 S | **+1.14 [+0.87, +1.40] 20/20 C** | **+1.91 [+1.39, +2.43] 19/20 C** (F11); +1.61 S (T3c) |
| MLP-S + replay calibrated | +0.66 [+0.36, +0.97] 14/20 S | +0.09 [-0.26, +0.44] 9/20 S | **+1.19 [+0.71, +1.66] 18/20 C** | **+1.49 [+1.21, +1.78] 20/20 C** (F11); +1.28 S (T3c) |
| MLP-S + replay | +0.02 [-0.41, +0.46] 11/20 S | -0.28 [-0.66, +0.10] 6/20 S | **+1.14 [+0.64, +1.64] 16/20 C** | **+0.62 [+0.25, +0.98] 17/20 C** (F11); +0.86 S (T3c) |
| MLP-S + ER-ACE | -0.56 [-1.07, -0.06] 4/20 S | -0.37 [-0.70, -0.05] 6/20 S | **+0.79 [+0.37, +1.20] 15/20 C** | **+0.39 [+0.15, +0.64] 15/20 C** (F11); +0.41 S (T3c) |
| MLP-P, hard (FAA, pp) | +3.17 [+0.30, +6.04] 8/10 S | +12.34 [+8.78, +15.90] 10/10 S | **+3.22 [+1.95, +4.49] 9/10 C** | +15.56 [+12.11, +19.02] 10/10 S (T3c); +13.47 E (F8) |
| BERT, hard (T1 retention, pp) | +30.44 E | **-5.93**, 0/10 E | +9.83, 10/10 E | +3.90, 10/10 E |
| BERT, soft (T1 retention, pp), 5 pairs | +4.88 to +11.20 S | -0.75 to -0.40 S | **+3.62 to +6.07, 20/20 per pair, C (5/5)** (T3b) | +3.05 to +5.50 S (T3b); **+2.93 to +5.20, 19-20/20 per pair, C (5/5)** (F12) |
| LM-410M, soft (MiniPile loss, nats) | -0.00063 [-0.00102, -0.00024] 1/10 S (T3a) | +0.00427 [+0.00411, +0.00442] 10/10 S (T3a); +0.00436, 6/6 E (F3) | **+0.00337 [+0.00319, +0.00356] 10/10 C** (T3a) | **+0.00764 [+0.00743, +0.00785] 10/10 C** |
| Qwen-FT, hard (T1 retention, pp) | +0.47 [-1.31, +2.25] 5/12 S (F18) | +0.83 [-1.28, +2.95] 6/12 S (F18) | **+4.25 [+2.31, +6.19] 11/12 C** (F18, fixed R); +4.10 C (F15, re-drawn R); +1.50 C, REFUTED (F16); +5.25 C (F17, 20 seeds) | +5.08 [+2.53, +7.63] 10/12 S (F18); **+5.67 [+3.00, +8.33] 9/10 C** (F14) |
| Qwen-LoRA (FAA, pp) | -6.04 c | **+9.92, 10/10 C** (frozen A vs matched lr) | +0.69, 5/5 C, null (exact vs frozen A) | n/a |
| Qwen-LoRA-Gen (AP, pp) | **+2.94 [+1.45, +4.43] 10/10 C** (E of exact); **+2.89 [+1.52, +4.26] 10/10 C** (E of frozen A) | +5.97 [+4.64, +7.30] 10/10 S (random_fixed vs lr matched to exact) | **+0.06 [-0.14, +0.27] 5/10 C, null bounded within 1 pp** (exact vs random_fixed) | +6.04 [+4.72, +7.36] 10/10 S (exact vs its matched lr) |

The MLP-S and MLP-P rows come from T3c (protocol ac20479) and the BERT-soft row
from T3b (protocol 1404837): in both, the four arms V, M, U and R ran in one
process per seed on a new seed band (20 seeds per pair in BERT, 20 and 10 in the
MLPs), so the three terms share seeds and sum to M - V, cell by cell (banking:
+7.25 - 0.52 + 3.87 = +10.60 pp). The M - U column also lists F11 (an earlier
MLP band) and F12 (an earlier BERT-soft band) for reference. The LM-410M row
uses the F13 seed band (100-109) plus the two arms added by T3a (protocol
6552052) on those same seeds; that pairing across runs, rather than a new band,
is the declared deviation, and the M - U cell also lists F3 (6 seeds, E). Eight
rows have all three terms on shared seeds: the four MLP-S rows and MLP-P (T3c),
BERT-soft (T3b), Qwen-FT (F18) and Qwen-LoRA-Gen (3c and 3b). In Qwen-LoRA-Gen the three terms
sum to M - V = +8.97 pp (2.94 + 5.97 + 0.06) and the frozen-A arm, a published
method, sits at +8.69 pp. The BERT-hard row is exploratory and derives U - V
from means. The Qwen-FT row comes from F18 (protocol 3732c52, seeds 700-711): the four
arms ran in one process per seed, and the terms sum to M - V = +5.56 pp
(0.47 + 0.83 + 4.25, 12/12). Earlier bands are listed for reference. Every cell is traced to a file in Appendix A.

Reading across rows gives findings 1 and 3 of the introduction; Section 5.5 gives finding 2.

## 5.3 No term has a fixed sign

**Plasticity.** Reducing plasticity uniformly helps a lot in BERT with a hard
budget (+30.44 pp of retention, E), a little in MLP-P and Qwen-FT, and hurts in
two places: ER-ACE on Split-MNIST, where U is 0.65 pp below the baseline (c), and
Qwen-LoRA, where a learning-rate scale of 0.62246 lowers FAA by 6.04 pp and
raises forgetting by 0.0616 (9/10 seeds, p = 0.0215, c). In the LoRA host a
uniform scale of 0.85 had no detectable effect (p = 0.754) in an earlier run;
the sign depends on the size of the cut as well as on the host (two points only,
not a curve). On the generative stream (3b) a similar cut helps: scales of
0.560 and 0.615 raise AP by +2.94 and +2.89 pp and lower forgetting by 0.035,
10/10 seeds, the primary of that run (p_Holm = 0.002). Same model, same
adapter and nearly the same scale as the classification run, opposite sign.
The stream matters, not only the size of the cut.

The ER-ACE row shows why this matters for headline numbers. SlowHeat + ER-ACE
beats ER-ACE + U by +0.39 pp (C), yet its FAA is 0.26 pp *below* ER-ACE alone
(0.7083 vs 0.7109). The selection gain is real and smaller than the plasticity
loss it rides on. Against the baseline alone, the method looks useless; against
the matched control, it looks like it works. Both are true.

**Shape.** In BERT with a hard budget a random mask of the same count is
5.93 pp worse in retention than spreading the same plasticity uniformly (10/10
seeds, E): freezing 75% of randomly chosen units is worse than shrinking every
step. In LM-410M with a soft mask, the same-shape random arm is better than
uniform (+0.00427 nats, 10/10, S; +0.00436 in the 6-seed exploratory band), and
in Qwen-FT with a hard mask a fixed random arm is not distinguishable from
reduced lr (+0.83 pp [-1.28, +2.95], 6/12, S; the re-drawn arm of F15 gave
+1.97 pp, 5/10, c). In BERT-soft, where the random mask is soft
and of the same shape as the method's own, the term is null or slightly
negative: -0.40 to -0.75 pp of retention in all five pairs (3 to 6 of 20 seeds
in favour, S), so permuting the protection values between units does not help
that host. In
Qwen-LoRA the structural term (freezing A) is the largest gain in the table:
+9.92 pp of FAA and -0.1260 forgetting against a learning-rate control with
identical surface plasticity, 10/10 seeds on both endpoints, p_Holm = 0.0039,
which is the floor for n = 10. The generative stream repeats it: +5.81 pp of
AP over the matched lr for frozen A, and +5.97 pp [+4.64, +7.30] for the
random-row mask with E matched to exact within 0.0006 (10/10, S).

A random mask is therefore not a neutral control. Depending on the host it
inflates (BERT with a hard budget), is neutral or slightly negative (BERT-soft)
or deflates (LM-410M) the apparent value of selection. Reporting
M - R alone, as is common, measures selection plus an unknown shape term
measured against the wrong reference.

## 5.4 Selection is the least stable term

Where we could measure it:

- MLP-S: +0.79 to +1.19 pp of FAA over fixed random units in all four
  baselines (T3c, C, Holm over 5, p_Holm <= 8.7e-4). Here selection is most of
  the gain: shape is near zero or negative (-0.37 to +0.47 pp), and with replay
  the selection term (+1.14) exceeds the total M - B (+0.88). With ER-ACE the
  method still ends 0.15 pp below the baseline alone, as in F11.
- MLP-P, hard: +3.22 pp over fixed random units (9/10, C), but shape carries
  most of the gain (+12.34 pp, 10/10): freezing a random 75% of units already
  beats a uniform scale by far on Permuted-MNIST.
- BERT, hard: +9.83 pp of retention over a random mask, 10/10 (E). This
  replicates the +12.23 pp (C) of Section 5.5 in a new seed band. Against U,
  only +3.90 pp survives, and FAA ties (+0.65 pp, 6/10).
- BERT, soft: +3.62 to +6.07 pp of task-1 retention over a soft random mask of
  the same shape, in the five domain pairs (20/20 seeds in each, C, Holm
  <= 8.8e-6, T3b, protocol 1404837), about 35 to 45% of M - V. This is the
  best measured selection term we have: five pairs, 20 seeds each, all three
  terms on shared seeds. The shape term beside it is small and slightly
  negative: R - U is -0.40 to -0.75 pp of retention (3 to 6/20), -0.08 to
  -0.37 pp of FAA (significant only in auto_and_commute -> travel), and
  -0.10 to +0.40 pp of task-2 acquisition (n.s. in all pairs), all S.
- LM-410M, soft: +0.00337 nats [+0.00319, +0.00356] over the random arm, 10/10
  (C, T3a, protocol 6552052): about 44% of M - U, and the sign survives the
  confirmatory band (the 6-seed exploratory value was +0.00339).
- Qwen-FT, hard: +4.10 pp over a re-drawn random set in seeds 300-309 (C,
  p = 0.026, effect concentrated in three seeds). In seeds 400-409, +1.50 pp
  [-0.07, +3.07] over a fixed random set: refuted under the frozen rule
  (p = 0.060). In the same run fixed and re-drawn random were equivalent
  (+0.30 pp [-1.06, +1.66]), so the weaker F15 control does not explain the
  drop; the selection effect itself shrank (+1.80 pp over re-drawn in the
  F16 band). A second attempt with 20 seeds and a power calculation (F17,
  protocol 9820421, seeds 600-619, same code and rule, F16 kept as refuted)
  confirmed: +5.25 pp [+3.25, +7.25], 19/20, p = 2.7e-5, with FAA +5.03 pp
  and no acquisition cost (+0.02 pp). In a fourth band with all four arms
  (F18, 12 seeds), selection is +4.25 pp [+2.31, +6.19] (11/12, p = 5.4e-4,
  C) and 76% of M - V; shape (+0.83) and plasticity (+0.47) are not
  distinguishable from zero. Across four pre-registered bands the term is
  +4.10, +1.50, +5.25 and +4.25 pp: positive in all four, significant in
  three. The F16 band has the lowest absolute retention (4.8% for the hard
  arm, against 7.9%, 8.5% and 7.3%), consistent with the floor of Section 6.2, which we
  do not use to reinterpret F16.
- Qwen-LoRA: exact - frozen_A = -0.0092 forgetting, 5+/5-, p = 1.000 (C).
  Selection adds nothing to LoRA-FA. The masked arm costs 1.8x the wall time
  (611 s vs 336 s per seed).
- Qwen-LoRA-Gen: exact - random_fixed = +0.06 pp of AP [-0.14, +0.27],
  5/10, p = 0.497 (C, protocol 842f54f, single pre-registered test). The
  interval lies inside +-1 pp, so the null is bounded, not merely
  underpowered. Validity gates passed in all seeds (|E_rf - E_exact| <= 0.0006;
  realised overlap of the random rows with the arm's own selection 0.500, the
  chance level for p = 0.50). The B mask of exact keeps a mean factor of 0.91
  (0.903 to 0.915 across all boundaries and seeds), so the selection here
  chooses where about 9% of B's plasticity is removed; choosing at random does
  as well. Forgetting points the same way (-0.0024 [-0.0051, +0.0004], S).

One plausible reason for the LoRA nulls is geometric: A is shared by all output
rows through the rank-r bottleneck, so protecting rows of B leaks. We have not
tested this.

## 5.5 What in the criterion matters

Under matched capacity in BERT (protocol a3f5117, 10 seeds, Holm over two
contrasts, exact sign test; every protected arm protects 2,364,672 entries),
ranking units by activation magnitude beats a random ranking by +12.23 pp of
task-1 retention (10/10, p_Holm = 0.0039), and the functional score
|z * dL/dz| adds nothing over magnitude (-0.17 pp, 5+/5-, p = 1.000).
Absolute task-1 retention: magnitude 44.23%, functional 44.07%, random 32.00%,
vanilla 8.87%. The tie is not a degenerate ranking: the variance of the
normalized ranking differs by 0.2% between the two criteria, and the top-k
Jaccard overlap between magnitude and random is 0.5748, below the 0.80 threshold that
the protocol declared would make a tie inconclusive (magnitude vs functional:
0.8814). The expensive half of our criterion buys nothing here; the
magnitude arm is essentially the saliency criterion of AWARe
[CITE arXiv 2608.11758], which ranks globally where we rank per layer.

This contrast is M - R in Table 1's sense, measured against random units, so it
inherits the shape caveat of Section 5.3: against a uniform scale the same host
keeps only +3.90 pp (E).

**Replay selection (E).** Choosing which examples a replay memory keeps is
another importance criterion. On Split-CIFAR-100 (20 seeds), storing the
highest-loss examples lowered FAA relative to the reference selector in all four
learners (-2.72 to -4.05 pp, 0/20 in favor each) and storing representative ones
raised it (+0.67 to +1.01 pp). These selector contrasts are exploratory by the
protocol's own declaration. The pre-registered question of that run was
different: whether our mask's effect on DER++ changes sign between the two
selectors. It did not replicate: +0.20 pp with high-loss memory (14/20,
p_Holm = 0.115) and -0.61 pp with representative memory (1/20,
p_Holm = 8.0e-5). Details in Appendix K and Section 7.

## 5.6 Rankings change when plasticity is matched (E)

Five LoRA variants on Qwen-LoRA, 10 seeds:

| arm | E unmatched | rank unmatched (FAA) | rank at E = 0.85 |
|---|---:|---:|---:|
| exact | 0.9234 | 1 (0.6365) | 1 (0.6494) |
| slice | **0.0625** | 2 (0.6203) | 3 (0.5875) |
| vanilla | 1.000 | 3 (0.6016) | 2 (0.6016) |
| rank | 0.6454 | 4 (0.5983) | 5 (0.5808) |
| leak | 0.6586 | 5 (0.5958) | 4 (0.5865) |

`slice` ranks second only because it removed 94% of the plasticity. Matched at
E = 0.85 it falls below vanilla, to 3rd of the five arms (mean FAA over the 10
manifests: exact 0.6494, vanilla 0.6016, slice 0.5875, leak 0.5865, rank
0.5808). The learning-rate control of that run (FAA 0.5684, last) is left out
of the table: its learning rate is 0.85 times the base (8.5e-5 vs 1e-4), but
its manifests record E = 1.000 at every stage because the instrument reads the
mask and this arm has none, so its E was not measured.

## 5.7 Penalty methods: E depends on the optimizer

[Short; may move to the appendix.] For EWC, SI and MAS with published strengths
[CITE Hsu et al. 2018], E measured as an update-norm ratio is above 1 under AdamW
in all 12 seeds on Split-CIFAR-100 (EWC 1.00128, SI 1.01238, MAS 1.01939): the
penalty *amplifies* the step, so a "learning-rate matched" control would need a
learning rate above the baseline. For MAS the update can flip direction (cosine
with the vanilla step down to -0.876). Under plain SGD the three methods give
E < 1 in 12/12 seeds (E = 0.955, 0.976, 0.993 at lr 3e-3), so E > 1 is an
interaction with the adaptive optimizer, not a property of the penalties. With
a matched SGD control on Split-MNIST, MAS at 30x beats the control in forgetting
(-0.0400, 12/12, p = 0.00049), but all three arms end near chance (final
accuracy 0.149 / 0.198 / 0.160 against chance 0.10), so the contrast cannot
separate consolidation from changing less. We report it with that caveat.

| method | E (AdamW) | E (SGD) | U - V (forgetting) | M - U (forgetting) |
|---|---:|---:|---:|---:|
| EWC | 1.00128, 12/12 > 1 | 0.955, 12/12 < 1 | n/a | n/a |
| SI | 1.01238, 12/12 > 1 | 0.976, 12/12 < 1 | n/a | n/a |
| MAS | 1.01939, 12/12 > 1 | 0.993, 12/12 < 1 | -0.0445 S (30x strength) | -0.0400, 12/12, p = 0.00049 C (30x strength) |

Table note: E (AdamW) is measured on Split-CIFAR-100 (MLP) and E (SGD) on
Split-MNIST (MLP, plain SGD, lr 3e-3): different hosts. Published strengths
[CITE Hsu et al. 2018] in both E columns. U - V and M - U are differences in
mean forgetting (negative = less forgetting for the first arm), from the one
matched pass that was run: MAS at 30x the published strength under SGD on
Split-MNIST, with the control's learning rate scaled by 0.8541 (the E of MAS
at that strength). n/a = no plasticity-matched control was run: under AdamW
E > 1, so no reduced-learning-rate control exists, and under SGD a matched
pass was run only for MAS. Sources in Appendix A (penalty rows).
