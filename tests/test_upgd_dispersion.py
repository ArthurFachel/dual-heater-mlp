"""F19b: opt-in dispersion logging for UPGD, the official local scaling, and the no-replay arms.

The logging must be invisible to training: same parameters bit for bit after N steps,
same noise stream, and its quantile subsample draws from its own generator.
"""
import pytest
import torch
from torch import nn

from dual_heater.upgd import HIST_BINS, UPGD


def _mlp(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(12, 8), nn.ReLU(), nn.Linear(8, 6), nn.ReLU(), nn.Linear(6, 3))


def _train(model, opt, steps, seed=1):
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        x = torch.randn(16, 12, generator=g)
        y = torch.randint(0, 3, (16,), generator=g)
        opt.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(x), y).backward()
        opt.step()


def _numel(model):
    return sum(p.numel() for p in model.parameters())


@pytest.mark.parametrize("mode", ["utility", "random_fixed", "uniform", "vanilla"])
@pytest.mark.parametrize("scaling", ["global", "local"])
def test_logging_does_not_change_the_trajectory(mode, scaling):
    kw = dict(lr=0.05, sigma=0.01, beta_utility=0.9, weight_decay=1e-3, mode=mode,
              uniform_factor=0.5 if mode == "uniform" else None, seed=11, scaling=scaling)
    a, b = _mlp(), _mlp()
    oa = UPGD(a.parameters(), log_dispersion=False, **kw)
    ob = UPGD(b.parameters(), log_dispersion=True, max_quantile_sample=50, **kw)
    for stage in range(3):
        _train(a, oa, 7, seed=stage)
        _train(b, ob, 7, seed=stage)
        ob.dispersion_summary()  # stage end: subsample + reset must not leak into training
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)
    assert torch.equal(oa._noise_gen.get_state(), ob._noise_gen.get_state())
    assert torch.equal(oa._perm_gen.get_state(), ob._perm_gen.get_state())
    assert oa.factor_sum == ob.factor_sum


def test_histogram_counts_sum_to_steps_times_numel():
    model = _mlp()
    opt = UPGD(model.parameters(), lr=0.05, sigma=0.01, beta_utility=0.9, seed=3,
               log_dispersion=True)
    _train(model, opt, 9)
    d = opt.dispersion_summary()
    acc = d["accumulated"]
    assert acc["steps"] == 9
    assert len(acc["hist_counts"]) == HIST_BINS
    assert sum(acc["hist_counts"]) == 9 * _numel(model) == acc["elements"]
    _train(model, opt, 4)  # the accumulator resets at every summary (one per stage)
    assert sum(opt.dispersion_summary()["accumulated"]["hist_counts"]) == 4 * _numel(model)


def test_histogram_and_accumulated_moments_match_the_applied_factors():
    model = _mlp()
    opt = UPGD(model.parameters(), lr=0.05, sigma=0.0, beta_utility=0.9, seed=3,
               log_dispersion=True)
    seen = []
    g = torch.Generator().manual_seed(5)
    for _ in range(5):
        x, y = torch.randn(16, 12, generator=g), torch.randint(0, 3, (16,), generator=g)
        opt.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
        seen.append(torch.cat([f.flatten() for f in opt.last_factors]).double())
    allf = torch.cat(seen)
    d = opt.dispersion_summary()
    acc = d["accumulated"]
    expected = torch.bincount((allf * HIST_BINS).floor().long().clamp(0, HIST_BINS - 1),
                              minlength=HIST_BINS)
    assert acc["hist_counts"] == expected.tolist()
    assert acc["mean"] == pytest.approx(float(allf.mean()), abs=1e-12)
    assert acc["std"] == pytest.approx(float(allf.std(unbiased=False)), abs=1e-9)
    assert acc["fraction_counts"]["lt_0.25"] == int((allf < 0.25).sum())
    assert acc["fraction_counts"]["gt_0.6"] == int((allf > 0.6).sum())
    snap = d["snapshot"]
    last = seen[-1]
    assert snap["numel"] == last.numel()
    assert snap["mean"] == pytest.approx(float(last.mean()), abs=1e-12)
    assert snap["min"] == float(last.min()) and snap["max"] == float(last.max())
    assert snap["quantiles"]["p50"] == pytest.approx(float(torch.quantile(last, 0.5)), abs=1e-12)
    assert snap["quantile_sample_size"] == last.numel()


def test_quantiles_use_a_capped_seeded_subsample():
    def run():
        model = _mlp()
        opt = UPGD(model.parameters(), lr=0.05, sigma=0.0, beta_utility=0.9, seed=3,
                   log_dispersion=True, max_quantile_sample=40)
        _train(model, opt, 3)
        return opt.dispersion_summary()
    d1, d2 = run(), run()
    assert d1["snapshot"]["quantile_sample_size"] == 40
    assert d1["sigmoid_arg"]["quantile_sample_size"] == 40
    assert d1["snapshot"]["quantiles"] == d2["snapshot"]["quantiles"]


def test_sigmoid_argument_and_max_raw_u_are_the_official_quantities():
    model = _mlp()
    opt = UPGD(model.parameters(), lr=0.05, sigma=0.0, beta_utility=0.9, seed=3,
               log_dispersion=True)
    _train(model, opt, 4)
    raw = torch.cat([opt.state[p]["avg_utility"].flatten() for p in model.parameters()])
    d = opt.dispersion_summary()
    assert d["max_raw_u"] == pytest.approx(float(raw.max()), rel=1e-6)
    bc = 1.0 - 0.9 ** 4
    arg = (raw / bc) / raw.max()
    assert d["sigmoid_arg"]["max"] == pytest.approx(float(arg.max()), rel=1e-5)
    assert d["sigmoid_arg"]["max"] == pytest.approx(1.0 / bc, rel=1e-5)
    f = 1.0 - torch.sigmoid(arg)
    assert d["snapshot"]["min"] == pytest.approx(float(f.min()), abs=1e-6)


def test_per_layer_and_per_unit_summaries():
    model = _mlp()
    opt = UPGD(model.parameters(), lr=0.05, sigma=0.0, beta_utility=0.9, seed=3,
               log_dispersion=True)
    _train(model, opt, 3)
    d = opt.dispersion_summary()
    assert [l["shape"] for l in d["layers"]] == [list(p.shape) for p in model.parameters()]
    hidden = [l for l in d["layers"] if l.get("hidden")]
    assert [l["shape"] for l in hidden] == [[8, 12], [6, 8]]  # output layer excluded
    assert d["units"]["count"] == 8 + 6
    rows = torch.cat([opt.last_factors[0].double().mean(1), opt.last_factors[2].double().mean(1)])
    assert d["units"]["row_mean_std"] == pytest.approx(float(rows.std(unbiased=False)), abs=1e-12)
    w0 = opt.last_factors[0].double()
    assert d["layers"][0]["mean"] == pytest.approx(float(w0.mean()), abs=1e-12)


def test_summary_requires_logging():
    model = _mlp()
    opt = UPGD(model.parameters(), lr=0.05, sigma=0.0, beta_utility=0.9, seed=3)
    _train(model, opt, 1)
    with pytest.raises(RuntimeError):
        opt.dispersion_summary()


def test_local_scale_matches_official_first_order_local_upgd():
    # Official FirstOrderLocalUPGD: factor = 1 - sigmoid(F.normalize(avg_u / bc, dim=-1)),
    # L2 norm along the last dim (rows of a matrix; the whole vector for a bias). No max.
    w = torch.nn.Parameter(torch.tensor([[1.0, 0.5], [-2.0, 1.0]]))
    b = torch.nn.Parameter(torch.tensor([2.0, -1.0]))
    gw, gb = torch.tensor([[-1.0, -1.0], [0.5, 0.25]]), torch.tensor([0.25, 0.5])
    opt = UPGD([w, b], lr=0.1, sigma=0.0, beta_utility=0.9, mode="utility", seed=0,
               scaling="local")
    hist_w, hist_b = [], []
    for _ in range(2):
        hist_w.append(w.detach().clone())
        hist_b.append(b.detach().clone())
        w.grad, b.grad = gw.clone(), gb.clone()
        opt.step()
    uw = 0.9 * (0.1 * (-gw * hist_w[0])) + 0.1 * (-gw * hist_w[1])
    ub = 0.9 * (0.1 * (-gb * hist_b[0])) + 0.1 * (-gb * hist_b[1])
    bc = 1.0 - 0.9 ** 2
    cw, cb = uw / bc, ub / bc
    fw = 1.0 - torch.sigmoid(cw / cw.norm(dim=1, keepdim=True))
    fb = 1.0 - torch.sigmoid(cb / cb.norm())
    assert torch.allclose(opt.last_factors[0], fw, atol=1e-6)
    assert torch.allclose(opt.last_factors[1], fb, atol=1e-6)
    assert torch.allclose(w.detach(), hist_w[1] - 0.1 * gw * fw, atol=1e-6)
    assert torch.allclose(b.detach(), hist_b[1] - 0.1 * gb * fb, atol=1e-6)


def test_local_and_global_differ_and_bad_scaling_is_rejected():
    a, b = _mlp(), _mlp()
    oa = UPGD(a.parameters(), lr=0.05, sigma=0.0, beta_utility=0.9, seed=1, scaling="global")
    ob = UPGD(b.parameters(), lr=0.05, sigma=0.0, beta_utility=0.9, seed=1, scaling="local")
    _train(a, oa, 3)
    _train(b, ob, 3)
    assert not torch.equal(oa.last_factors[0], ob.last_factors[0])
    with pytest.raises(ValueError):
        UPGD(_mlp().parameters(), lr=0.1, sigma=0.0, beta_utility=0.9, scaling="bogus")


def test_vanilla_trajectory_does_not_depend_on_beta_or_scaling():
    # Justifies sharing one V run across beta_utility and scaling in the F19b screen.
    ref = None
    for beta in (0.0, 0.9, 0.9999):
        for scaling in ("global", "local"):
            m = _mlp()
            o = UPGD(m.parameters(), lr=0.05, sigma=0.01, beta_utility=beta, weight_decay=1e-3,
                     mode="vanilla", seed=4, scaling=scaling)
            _train(m, o, 6)
            params = [p.detach().clone() for p in m.parameters()]
            if ref is None:
                ref = params
            assert all(torch.equal(x, y) for x, y in zip(ref, params))


def test_weight_decay_is_decoupled_and_outside_the_factor():
    p = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    opt = UPGD([p], lr=0.1, sigma=0.0, beta_utility=0.9, weight_decay=0.5, mode="uniform",
               uniform_factor=0.5, seed=0)
    p.grad = torch.tensor([1.0, 1.0])
    opt.step()
    expected = torch.tensor([1.0, -2.0]) * (1 - 0.1 * 0.5) - 0.1 * 0.5 * torch.tensor([1.0, 1.0])
    assert torch.allclose(p.detach(), expected)
