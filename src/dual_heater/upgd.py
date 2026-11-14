"""UPGD (Elsayed and Mahmood, ICLR 2024), first-order, global or local utility scaling.

Reference: github.com/mohmdelsayed/upgd, core/optim/weight_upgd/first_order.py,
classes FirstOrderGlobalUPGD and FirstOrderLocalUPGD (see docs/notes/upgd_reference.md).

Update per element:  w <- (1 - lr*wd) * w - lr * (g + xi) * factor,  xi ~ N(0, sigma^2).
mode="utility":       factor = 1 - sigmoid(arg)                         (UPGD itself, arm M)
mode="vanilla":       factor = 1                                        (arm V)
mode="uniform":       factor = uniform_factor (constant)                (arm U)
mode="random_fixed":  UPGD's factor tensor permuted per parameter
                      by a permutation drawn once per run               (arm R)
scaling="global" (FirstOrderGlobalUPGD, the paper):  arg = (avg_u / bc) / max(avg_u)
scaling="local"  (FirstOrderLocalUPGD):              arg = F.normalize(avg_u / bc, dim=-1)
                 (L2 normalization along the last dim: per row of a weight matrix,
                 over the whole vector for a bias)
u = -g * w, traced with beta_utility. As in the official code, the numerator is
bias-corrected (bc = 1 - beta^step) but the global max is taken over the RAW
(uncorrected) traces of all parameters.
If max(avg_u) == 0 the scale uses 1.0 instead (the official code would divide by 0).

Dispersion logging (F19b, opt-in, log_dispersion=True) never changes the update: it only
reads the applied factors and uses its own generator (seed + 900_000) for the quantile
subsample, so the noise and permutation generators are untouched.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

MODES = ("vanilla", "utility", "uniform", "random_fixed")
SCALINGS = ("global", "local")
HIST_BINS = 20
QUANTILES = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
FRACTION_THRESHOLDS = (("lt_0.1", 0.1, "lt"), ("lt_0.25", 0.25, "lt"),
                       ("lt_0.4", 0.4, "lt"), ("gt_0.6", 0.6, "gt"))
MAX_QUANTILE_SAMPLE = 2_000_000
DISPERSION_SEED_OFFSET = 900_000


def _fraction_counts(flat: torch.Tensor) -> dict[str, int]:
    out = {}
    for key, thr, op in FRACTION_THRESHOLDS:
        out[key] = int((flat < thr).sum()) if op == "lt" else int((flat > thr).sum())
    return out


class UPGD(torch.optim.Optimizer):
    def __init__(self, params, *, lr, sigma, beta_utility, weight_decay=0.0,
                 mode="utility", uniform_factor=None, seed=0, scaling="global",
                 log_dispersion=False, max_quantile_sample=MAX_QUANTILE_SAMPLE):
        if mode not in MODES:
            raise ValueError(f"unknown UPGD mode: {mode}")
        if scaling not in SCALINGS:
            raise ValueError(f"unknown UPGD scaling: {scaling}")
        if mode == "uniform" and (uniform_factor is None or not 0.0 < uniform_factor <= 1.0):
            raise ValueError("mode='uniform' needs 0 < uniform_factor <= 1")
        super().__init__(params, dict(lr=lr, sigma=sigma, beta_utility=beta_utility,
                                      weight_decay=weight_decay))
        self.mode = mode
        self.scaling = scaling
        self.uniform_factor = uniform_factor
        self._noise_gen = torch.Generator().manual_seed(seed)
        self._perm_gen = torch.Generator().manual_seed(seed + 500_000)
        self.factor_sum = 0.0
        self.factor_count = 0
        self.last_factors: list[torch.Tensor] = []
        self.log_dispersion = bool(log_dispersion)
        self.max_quantile_sample = int(max_quantile_sample)
        if self.log_dispersion:
            self._disp_gen = torch.Generator().manual_seed(seed + DISPERSION_SEED_OFFSET)
            self.last_args: list[torch.Tensor] = []
            self.last_global_max: float | None = None
            self._reset_accumulators()

    # ------------------------------------------------------------------ logging
    def _reset_accumulators(self):
        self.hist_counts = torch.zeros(HIST_BINS, dtype=torch.long)
        self.acc_steps = 0
        self.acc_elements = 0
        self.acc_sum = 0.0
        self.acc_sumsq = 0.0
        self.acc_fractions = {key: 0 for key, _, _ in FRACTION_THRESHOLDS}

    def _accumulate(self, factors: list[torch.Tensor]):
        flat = torch.cat([f.detach().flatten() for f in factors]).to("cpu", torch.float64)
        idx = (flat * HIST_BINS).floor().long().clamp_(0, HIST_BINS - 1)
        self.hist_counts += torch.bincount(idx, minlength=HIST_BINS)
        self.acc_steps += 1
        self.acc_elements += flat.numel()
        self.acc_sum += float(flat.sum())
        self.acc_sumsq += float((flat * flat).sum())
        for key, value in _fraction_counts(flat).items():
            self.acc_fractions[key] += value

    def _subsample(self, flat: torch.Tensor) -> torch.Tensor:
        n = flat.numel()
        if n <= self.max_quantile_sample:
            return flat
        idx = torch.randperm(n, generator=self._disp_gen)[: self.max_quantile_sample]
        return flat[idx]

    def _quantiles(self, flat: torch.Tensor) -> tuple[dict[str, float], int]:
        sub = self._subsample(flat)
        q = torch.quantile(sub, torch.tensor(QUANTILES, dtype=sub.dtype))
        return {f"p{round(p * 100)}": float(v) for p, v in zip(QUANTILES, q)}, sub.numel()

    def dispersion_summary(self, reset: bool = True) -> dict:
        """Per-stage dispersion of the applied factors (snapshot of the last step plus
        the accumulation over every step since the last reset), and of the sigmoid argument."""
        if not self.log_dispersion:
            raise RuntimeError("dispersion_summary needs log_dispersion=True")
        if not self.last_factors:
            return {"steps": 0}
        flat = torch.cat([f.flatten() for f in self.last_factors]).to("cpu", torch.float64)
        n = flat.numel()
        quant, sub_n = self._quantiles(flat)
        fracs = {k: v / n for k, v in _fraction_counts(flat).items()}
        snapshot = {
            "numel": n, "mean": float(flat.mean()), "std": float(flat.std(unbiased=False)),
            "min": float(flat.min()), "max": float(flat.max()), "quantiles": quant,
            "quantile_sample_size": sub_n, "fractions": fracs,
        }
        layers, rows_all = [], []
        two_d = [i for i, f in enumerate(self.last_factors) if f.dim() == 2]
        hidden = set(two_d[:-1])  # every weight matrix except the output layer
        for i, f in enumerate(self.last_factors):
            f64 = f.detach().to("cpu", torch.float64)
            entry = {"index": i, "shape": list(f.shape), "mean": float(f64.mean()),
                     "std": float(f64.flatten().std(unbiased=False))}
            if f.dim() == 2:
                rows = f64.mean(dim=1)
                entry["row_mean_std"] = float(rows.std(unbiased=False))
                entry["row_frac_mean_lt_0.25"] = float((rows < 0.25).double().mean())
                entry["hidden"] = i in hidden
                if i in hidden:
                    rows_all.append(rows)
            layers.append(entry)
        rows_cat = torch.cat(rows_all) if rows_all else torch.zeros(0, dtype=torch.float64)
        units = {
            "count": rows_cat.numel(),
            "row_mean_std": float(rows_cat.std(unbiased=False)) if rows_cat.numel() else None,
            "frac_units_mean_lt_0.25": float((rows_cat < 0.25).double().mean()) if rows_cat.numel() else None,
        }
        arg = torch.cat([a.flatten() for a in self.last_args]).to("cpu", torch.float64)
        arg_q, arg_n = self._quantiles(arg)
        arg_summary = {
            "quantiles": arg_q, "quantile_sample_size": arg_n, "max": float(arg.max()),
            "min": float(arg.min()), "mean": float(arg.mean()),
            "frac_abs_gt_0.1": float((arg.abs() > 0.1).double().mean()),
            "frac_gt_1": float((arg > 1.0).double().mean()),
            "count_gt_1": int((arg > 1.0).sum()),
        }
        acc_n = self.acc_elements
        acc_mean = self.acc_sum / acc_n if acc_n else None
        accumulated = {
            "steps": self.acc_steps, "elements": acc_n,
            "hist_bins": HIST_BINS, "hist_counts": [int(c) for c in self.hist_counts],
            "sum": self.acc_sum, "sumsq": self.acc_sumsq,
            "mean": acc_mean,
            "std": (max(self.acc_sumsq / acc_n - acc_mean ** 2, 0.0) ** 0.5) if acc_n else None,
            "fraction_counts": dict(self.acc_fractions),
            "fractions": {k: v / acc_n for k, v in self.acc_fractions.items()} if acc_n else None,
        }
        out = {"scaling": self.scaling, "snapshot": snapshot, "layers": layers,
               "units": units, "sigmoid_arg": arg_summary,
               "max_raw_u": self.last_global_max, "accumulated": accumulated}
        if reset:
            self._reset_accumulators()
        return out

    # --------------------------------------------------------------------- core
    @property
    def factor_mean(self):
        return self.factor_sum / self.factor_count if self.factor_count else None

    def perm_digest(self):
        """Short hash of every random_fixed permutation (None in other modes or before step 1)."""
        perms = [self.state[p]["perm"] for g in self.param_groups for p in g["params"]
                 if "perm" in self.state[p]]
        if not perms:
            return None
        import hashlib
        h = hashlib.sha1()
        for perm in perms:
            h.update(perm.cpu().numpy().tobytes())
        return h.hexdigest()[:16]

    def _sigmoid_arg(self, st, bias_correction, scale):
        corrected = st["avg_utility"] / bias_correction
        if self.scaling == "local":
            return F.normalize(corrected, dim=-1)
        return corrected / scale

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        global_max = None
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["avg_utility"] = torch.zeros_like(p)
                    if self.mode == "random_fixed":
                        st["perm"] = torch.randperm(p.numel(), generator=self._perm_gen)
                st["step"] += 1
                st["avg_utility"].mul_(group["beta_utility"]).add_(
                    -p.grad * p, alpha=1.0 - group["beta_utility"])
                m = st["avg_utility"].max()
                global_max = m if global_max is None else torch.maximum(global_max, m)
        if global_max is None:
            return loss
        scale = global_max if float(global_max) != 0.0 else torch.ones_like(global_max)
        self.last_factors = []
        if self.log_dispersion:
            self.last_args = []
            self.last_global_max = float(global_max)
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                bias_correction = 1.0 - group["beta_utility"] ** st["step"]
                arg = self._sigmoid_arg(st, bias_correction, scale)
                factor = 1.0 - torch.sigmoid(arg)
                if self.mode == "vanilla":
                    factor = torch.ones_like(p)
                elif self.mode == "uniform":
                    factor = torch.full_like(p, self.uniform_factor)
                elif self.mode == "random_fixed":
                    perm = st["perm"].to(p.device)
                    factor = factor.flatten()[perm].view_as(p)
                noise = torch.randn(p.shape, generator=self._noise_gen).to(p.device) * group["sigma"]
                if group["weight_decay"]:
                    p.mul_(1.0 - group["lr"] * group["weight_decay"])
                p.add_((p.grad + noise) * factor, alpha=-group["lr"])
                self.factor_sum += float(factor.sum(dtype=torch.float64))
                self.factor_count += factor.numel()
                self.last_factors.append(factor.detach().clone())
                if self.log_dispersion:
                    self.last_args.append(arg.detach().clone())
        if self.log_dispersion:
            self._accumulate(self.last_factors)
        return loss
