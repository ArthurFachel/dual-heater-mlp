import pytest
import torch

from dual_heater.upgd import UPGD


def _param(values):
    p = torch.nn.Parameter(torch.tensor(values, dtype=torch.float32))
    return p


def _step(opt, p, grad):
    p.grad = torch.tensor(grad, dtype=torch.float32)
    opt.step()


def test_vanilla_without_noise_is_plain_sgd():
    p = _param([1.0, -2.0, 0.5])
    opt = UPGD([p], lr=0.1, sigma=0.0, beta_utility=0.9, mode="vanilla", seed=0)
    _step(opt, p, [0.5, 0.5, -1.0])
    assert torch.allclose(p.detach(), torch.tensor([0.95, -2.05, 0.6]))
    assert opt.factor_mean == pytest.approx(1.0)


def test_uniform_scales_every_element_by_the_constant():
    p = _param([1.0, -2.0, 0.5])
    opt = UPGD([p], lr=0.1, sigma=0.0, beta_utility=0.9, mode="uniform", uniform_factor=0.6, seed=0)
    _step(opt, p, [0.5, 0.5, -1.0])
    assert torch.allclose(p.detach(), torch.tensor([1.0 - 0.03, -2.0 - 0.03, 0.5 + 0.06]))
    assert opt.factor_mean == pytest.approx(0.6)


def test_utility_protects_the_high_utility_element():
    # utility = -g * w ; element 0: -(-1)*1 = +1 (high), element 1: -(1)*1 = -1 (low)
    p = _param([1.0, 1.0])
    opt = UPGD([p], lr=0.1, sigma=0.0, beta_utility=0.9, mode="utility", seed=0)
    _step(opt, p, [-1.0, 1.0])
    moved = (p.detach() - torch.tensor([1.0, 1.0])).abs()
    assert moved[0] < moved[1]
    assert 0.0 < opt.factor_mean < 1.0


def test_global_scale_matches_official_first_order_global_upgd():
    # Official FirstOrderGlobalUPGD: factor = 1 - sigmoid((avg_u / bc) / max_raw(avg_u)),
    # max over the RAW traces of every parameter (not bias-corrected), w <- w - lr*(g+xi)*factor.
    a, b = _param([1.0, 0.5]), _param([2.0])
    opt = UPGD([a, b], lr=0.1, sigma=0.0, beta_utility=0.9, mode="utility", seed=0)
    for _ in range(2):
        a.grad = torch.tensor([-1.0, -1.0])
        b.grad = torch.tensor([0.25])
        a0, b0 = a.detach().clone(), b.detach().clone()
        opt.step()
    # recompute the second step by hand from the official formula
    ua1 = 0.1 * torch.tensor([1.0, 0.5])
    ub1 = 0.1 * torch.tensor([-0.5])
    ua = 0.9 * ua1 + 0.1 * (-torch.tensor([-1.0, -1.0]) * a0)
    ub = 0.9 * ub1 + 0.1 * (-torch.tensor([0.25]) * b0)
    gmax = torch.maximum(ua.max(), ub.max())
    bc = 1.0 - 0.9 ** 2
    fa = 1.0 - torch.sigmoid((ua / bc) / gmax)
    fb = 1.0 - torch.sigmoid((ub / bc) / gmax)
    assert torch.allclose(opt.last_factors[0], fa, atol=1e-6)
    assert torch.allclose(opt.last_factors[1], fb, atol=1e-6)
    assert torch.allclose(a.detach(), a0 - 0.1 * torch.tensor([-1.0, -1.0]) * fa, atol=1e-6)
    assert torch.allclose(b.detach(), b0 - 0.1 * torch.tensor([0.25]) * fb, atol=1e-6)


def test_random_fixed_keeps_the_factor_multiset_and_a_fixed_permutation():
    torch.manual_seed(0)
    w = torch.randn(64).tolist()
    g = torch.randn(64).tolist()
    p_m, p_r = _param(w), _param(w)
    opt_m = UPGD([p_m], lr=0.1, sigma=0.0, beta_utility=0.9, mode="utility", seed=3)
    opt_r = UPGD([p_r], lr=0.1, sigma=0.0, beta_utility=0.9, mode="random_fixed", seed=3)
    _step(opt_m, p_m, g)
    _step(opt_r, p_r, g)
    f_m = opt_m.last_factors[0].flatten()
    f_r = opt_r.last_factors[0].flatten()
    assert torch.allclose(f_m.sort().values, f_r.sort().values)
    assert not torch.allclose(f_m, f_r)
    perm_1 = opt_r.state[p_r]["perm"].clone()
    _step(opt_r, p_r, g)
    assert torch.equal(perm_1, opt_r.state[p_r]["perm"])


def test_noise_is_seeded():
    a, b = _param([0.0] * 8), _param([0.0] * 8)
    oa = UPGD([a], lr=0.1, sigma=0.01, beta_utility=0.9, mode="vanilla", seed=7)
    ob = UPGD([b], lr=0.1, sigma=0.01, beta_utility=0.9, mode="vanilla", seed=7)
    _step(oa, a, [0.0] * 8)
    _step(ob, b, [0.0] * 8)
    assert torch.equal(a.detach(), b.detach())
    assert a.detach().abs().sum() > 0


def test_noise_is_scaled_by_the_factor():
    # UPGD (utility controls gradient): the perturbation is inside the factor, (g + xi) * factor.
    a, b = _param([0.0] * 8), _param([0.0] * 8)
    oa = UPGD([a], lr=0.1, sigma=0.01, beta_utility=0.9, mode="vanilla", seed=7)
    ob = UPGD([b], lr=0.1, sigma=0.01, beta_utility=0.9, mode="uniform", uniform_factor=0.5, seed=7)
    _step(oa, a, [0.0] * 8)
    _step(ob, b, [0.0] * 8)
    assert torch.allclose(b.detach(), 0.5 * a.detach())


def test_rejects_bad_configuration():
    p = _param([1.0])
    with pytest.raises(ValueError):
        UPGD([p], lr=0.1, sigma=0.0, beta_utility=0.9, mode="bogus")
    with pytest.raises(ValueError):
        UPGD([p], lr=0.1, sigma=0.0, beta_utility=0.9, mode="uniform", uniform_factor=None)
    with pytest.raises(ValueError):
        UPGD([p], lr=0.1, sigma=0.0, beta_utility=0.9, mode="uniform", uniform_factor=1.5)
