# UPGD reference check (F19, T1.1)

Read-only check of the official code, 13-14/11/2026, via web_extract (no clone, no install):

- `https://github.com/mohmdelsayed/upgd/tree/main/core/optim` -> `weight_upgd/first_order.py`
  (`https://raw.githubusercontent.com/mohmdelsayed/upgd/main/core/optim/weight_upgd/first_order.py`),
  last commit 998f48b (30/04/2024).
- `README.md` of the same repo, which ships a standalone `UPGD` class.

The method of the paper (utility controls gradient AND noise, global scaling) is
`FirstOrderGlobalUPGD` in `first_order.py`, and the README's `UPGD` class is the same
algorithm.

## The five items

1. **Exact first-order global update line** (`FirstOrderGlobalUPGD.step`):
   ```python
   scaled_utility = torch.sigmoid_((state["avg_utility"] / bias_correction) / global_max_util)
   p.data.mul_(1 - group["lr"] * group["weight_decay"]).add_(
       (p.grad.data + noise) * (1 - scaled_utility), alpha=-group["lr"])
   ```
   with `noise = torch.randn_like(p.grad) * group["sigma"]` and
   `bias_correction = 1 - beta_utility ** step`.
2. **Utility.** `avg_utility <- beta_utility * avg_utility + (1 - beta_utility) * (-grad * w)`
   per element. `global_max_util` is the max of the RAW `avg_utility` over all parameters,
   computed in a first pass. It is NOT bias-corrected; only the numerator is.
3. **Step sign/size.** `first_order.py` (the code behind the paper's experiments) uses
   `alpha=-lr`. The README's standalone class uses `alpha=-2.0*lr`. That is a pure
   reparametrization of lr (lr_README = lr_ours / 2); we follow `first_order.py`
   (`alpha=-lr`). lr is tuned in T1.6 anyway.
4. **Weight decay.** Decoupled, applied multiplicatively to `w` before the update
   (`p.mul_(1 - lr * wd)`), not scaled by the utility factor. Our code places it the same
   way. F19 wires `weight_decay=0.0` (V = plain SGD + noise, as in the plan).
5. **Defaults.** `first_order.py` class signature: `lr=1e-5, weight_decay=0.0,
   beta_utility=0.0, sigma=1.0` (placeholders; experiments set them by grid).
   README `UPGD`: `lr=1e-5, weight_decay=0.001, beta_utility=0.999, sigma=0.001`.
   F19 config defaults: `upgd_beta_utility=0.999`, `upgd_sigma=0.001` (README values),
   `upgd_lr=0.01` (README's 1e-5 is for streaming one-sample updates; lr and sigma are
   set by the T1.6 grid).

## Difference from the plan's T1.3 formula, and what changed

The plan divided the bias-corrected utility by the max of the **bias-corrected** utility.
The official code divides by the max of the **raw** trace. Since every parameter has the
same step count, the official ratio equals the plan's ratio divided by
`bc = 1 - beta^step`: early in training (beta = 0.999, bc ~ 0.1 after 100 steps) the
official sigmoid argument is up to ~1/bc times larger, so the factor is much more
extreme. We follow the official code:

- `upgd.py`: `global_max` is the max over raw `avg_utility`; the numerator stays
  bias-corrected.
- `tests/test_upgd.py`: one test added,
  `test_global_scale_matches_official_first_order_global_upgd`, which recomputes a
  2-step, 2-parameter update by hand from the official formula. The plan's six tests do
  not distinguish the two scalings, so they are kept unchanged (except the dead line in
  `test_noise_is_seeded`, removed). 7 tests at commit 336f9d9; an 8th
  (`test_noise_is_scaled_by_the_factor`) came from the mutation check below.

Other differences, all deliberate:
- noise comes from a seeded `torch.Generator` (official: global RNG `randn_like`), so the
  four arms of one seed draw identical noise streams;
- parameters with `grad is None` are skipped (official would crash);
- if the global max is exactly 0 the scale is 1.0 (official would divide by 0). A
  negative global max is left as in the official code.
- the official code skips parameters whose name contains `gate`; our MLP has none.

## Mutation check (T1.4)

`/tmp/f19_mutate.sh` on Lab: each mutant is a single exact-string replacement in a copy of
`upgd.py` (asserted to occur once), then `pytest tests/test_upgd.py`, then restore.
Run on the 8-test suite (7 committed in 336f9d9 + `test_noise_is_scaled_by_the_factor`,
added because M6 survived the first round):

| mutant | change | result |
|---|---|---|
| M1 | `alpha=-group["lr"]` -> `alpha=group["lr"]` | killed (3 failed) |
| M2 | `factor.flatten()[perm]` -> `factor.flatten()` | killed (1 failed) |
| M3 | `-p.grad * p` -> `p.grad * p` (utility sign) | killed (2 failed) |
| M4 | `seed + 500_000` -> `seed` (perm generator offset) | **survives** (known, expected: no test pins which permutation is drawn) |
| M5 | global max over bias-corrected trace (the plan's original formula) | killed (1 failed) |
| M6 | noise outside the factor (`g*factor + xi`, the "non-protecting" UPGD variant) | first round survived (7 passed); killed after adding `test_noise_is_scaled_by_the_factor` (1 failed) |
