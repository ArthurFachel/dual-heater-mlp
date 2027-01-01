"""UPGD (Elsayed and Mahmood, ICLR 2024), first-order, global utility scaling.

Reference: github.com/mohmdelsayed/upgd, core/optim/weight_upgd/first_order.py,
class FirstOrderGlobalUPGD (see docs/notes/upgd_reference.md).

Update per element:  w <- (1 - lr*wd) * w - lr * (g + xi) * factor,  xi ~ N(0, sigma^2).
mode="utility":       factor = 1 - sigmoid((avg_u / bc) / max(avg_u))   (UPGD itself, arm M)
mode="vanilla":       factor = 1                                        (arm V)
mode="uniform":       factor = uniform_factor (constant)                (arm U)
mode="random_fixed":  UPGD's factor tensor permuted per parameter
                      by a permutation drawn once per run               (arm R)
u = -g * w, traced with beta_utility. As in the official code, the numerator is
bias-corrected (bc = 1 - beta^step) but the global max is taken over the RAW
(uncorrected) traces of all parameters.
If max(avg_u) == 0 the scale uses 1.0 instead (the official code would divide by 0).
"""
from __future__ import annotations

import torch

MODES = ("vanilla", "utility", "uniform", "random_fixed")


class UPGD(torch.optim.Optimizer):
    def __init__(self, params, *, lr, sigma, beta_utility, weight_decay=0.0,
                 mode="utility", uniform_factor=None, seed=0):
        if mode not in MODES:
            raise ValueError(f"unknown UPGD mode: {mode}")
        if mode == "uniform" and (uniform_factor is None or not 0.0 < uniform_factor <= 1.0):
            raise ValueError("mode='uniform' needs 0 < uniform_factor <= 1")
        super().__init__(params, dict(lr=lr, sigma=sigma, beta_utility=beta_utility,
                                      weight_decay=weight_decay))
        self.mode = mode
        self.uniform_factor = uniform_factor
        self._noise_gen = torch.Generator().manual_seed(seed)
        self._perm_gen = torch.Generator().manual_seed(seed + 500_000)
        self.factor_sum = 0.0
        self.factor_count = 0
        self.last_factors: list[torch.Tensor] = []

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
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                bias_correction = 1.0 - group["beta_utility"] ** st["step"]
                factor = 1.0 - torch.sigmoid((st["avg_utility"] / bias_correction) / scale)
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
        return loss
