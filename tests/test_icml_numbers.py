"""Registry test: every family parses, and one headline value per family matches
Appendix A (article/icml/manuscript/A_registry.md)."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("icml_numbers", ROOT / "scripts" / "icml_numbers.py")
n = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(n)


@pytest.fixture(scope="module")
def reg():
    data, missing = n.extract()
    assert not missing, missing
    return data


def _check(d, key, value, lo=None, hi=None, k=None, cnt=None):
    e = d[key]
    assert e["value"] == pytest.approx(value, abs=1e-12), key
    if lo is not None:
        assert (e["lo"], e["hi"]) == pytest.approx((lo, hi), abs=1e-12), key
    if k is not None:
        assert (e["k"], e["n"]) == (k, cnt), key


def test_schema(reg):
    for key, e in reg.items():
        assert set(e) == {"value", "lo", "hi", "k", "n", "p", "p_holm", "tag", "source"}, key
        assert e["tag"] in {"C", "S", "c", "E"}, key
        assert isinstance(e["value"], float), key
        assert Path(e["source"]).is_absolute(), key


def test_f18(reg):
    _check(reg, "f18.MR.ret", 4.25, 2.31, 6.19, 11, 12)
    assert reg["f18.MR.ret"]["tag"] == "C"
    _check(reg, "f18.UV.ret", 0.47, -1.31, 2.25, 5, 12)
    _check(reg, "f18.RU.ret", 0.83, -1.28, 2.95, 6, 12)
    _check(reg, "f18.MU.ret", 5.08, 2.53, 7.63, 10, 12)
    _check(reg, "f18.MV.ret", 5.56, 3.12, 7.99, 12, 12)


def test_t3a(reg):
    _check(reg, "t3a.MR", -0.00337, -0.00356, -0.00319, 10, 10)
    _check(reg, "t3a.RU", -0.00427, -0.00442, -0.00411, 10, 10)
    _check(reg, "t3a.UV", 0.00063, 0.00024, 0.00102, 1, 10)


def test_t3b(reg):
    _check(reg, "t3b.MR.0", 3.87, 3.00, 4.73, 20, 20)
    _check(reg, "t3b.MR.4", 6.07, 5.06, 7.07, 20, 20)


def test_f11(reg):
    _check(reg, "f11.MU.replay", 0.62, 0.25, 0.98, 17, 20)
    _check(reg, "f11.MU.derpp", 1.91, 1.39, 2.43, 19, 20)
    _check(reg, "f11.MU.replay_calibrated", 1.49, 1.21, 1.78, 20, 20)
    _check(reg, "f11.MU.er_ace", 0.39, 0.15, 0.64, 15, 20)
    assert max(reg[f"f11.MU.{b}"]["p_holm"] for b in ("replay", "derpp", "replay_calibrated", "er_ace")) <= 4.3e-3
    _check(reg, "f11.faa.B.replay", 0.7586)
    _check(reg, "f11.faa.UN.er_ace", 0.7044)


def test_t3c(reg):
    _check(reg, "t3c.MR.replay", 1.14, 0.64, 1.64, 16, 20)
    _check(reg, "t3c.MR.derpp", 1.14, 0.87, 1.40, 20, 20)
    _check(reg, "t3c.MR.mlpp", 3.22, 1.95, 4.49, 9, 10)
    _check(reg, "t3c.UB.er_ace", -0.56, -1.07, -0.06, 4, 20)
    _check(reg, "t3c.RU.mlpp", 12.34, 8.78, 15.90, 10, 10)
    _check(reg, "t3c.MU.replay_calibrated", 1.28)
    _check(reg, "t3c.MB.mlpp", 18.73)
    _check(reg, "t3c.overlap.mlpp", 0.709)


def test_f19(reg):
    _check(reg, "f19.MR", -0.24, -0.37, -0.11, 2, 20)
    assert reg["f19.MR"]["tag"] == "C"
    _check(reg, "f19.UV", -1.52)
    _check(reg, "f19.RU", -0.03)
    _check(reg, "f19.MU", -0.27)
    _check(reg, "f19.MV", -1.80)


def test_f7_f8(reg):
    _check(reg, "f7.derpp.UB", 1.40, 0.95, 1.86, 19, 20)
    _check(reg, "f7.cal.UB", 0.84, 0.49, 1.19, 18, 20)
    _check(reg, "f8.HU", 13.47, 11.57, 15.36, 10, 10)
    _check(reg, "f8.UV", 3.02, 1.41, 4.63, 9, 10)
    assert reg["f8.HU"]["tag"] == "E"


def test_f12(reg):
    _check(reg, "f12.MU.0", 4.07, 2.98, 5.15, 19, 20)
    _check(reg, "f12.MU.4", 5.20, 4.05, 6.35, 20, 20)
    assert [reg[f"f12.UV.{i}"]["value"] for i in range(5)] == [7.47, 6.97, 5.48, 5.52, 12.10]
    faa = [reg[f"f12.faa.MU.{i}"]["value"] for i in range(5)]
    assert (min(faa), max(faa)) == (0.84, 2.40)
    assert max(reg[f"f12.MU.{i}"]["p_holm"] for i in range(5)) == pytest.approx(1.01e-6)


def test_bert_hard(reg):
    assert [reg[f"bh.ret.{a}"]["value"] for a in "VRUM"] == [0.0983, 0.3433, 0.4027, 0.4417]
    _check(reg, "bh.MR.ret", 9.83, k=10, cnt=10)
    _check(reg, "bh.UR.ret", 5.93, k=10, cnt=10)
    _check(reg, "bh.MU.ret", 3.90, k=10, cnt=10)
    _check(reg, "bh.MU.faa", 0.65, k=6, cnt=10)
    assert reg["bh.MU.ret"]["tag"] == "E"


def test_ra_rb(reg):
    _check(reg, "ra.MR", 12.23, k=10, cnt=10)
    assert reg["ra.MR"]["p_holm"] == pytest.approx(0.00391)
    _check(reg, "rb.FM", -0.17, k=5, cnt=10)
    assert [reg[f"ra.abs.{a}.ret"]["value"] for a in ("mag", "func", "random", "vanilla")] == [44.23, 44.07, 32.00, 8.87]
    assert reg["ra.var.func"]["value"] == pytest.approx(2.9124e-3)


def test_f13(reg):
    _check(reg, "f13.MU", -0.00764, -0.00785, -0.00743, 10, 10)
    assert reg["f13.MU"]["p"] == pytest.approx(3.54e-14)
    _check(reg, "f13.uniform_forgetting", 0.07111)
    _check(reg, "f13.rel_D", -10.7)


def test_f3(reg):
    _check(reg, "f3.MR", -0.00339, k=6, cnt=6)
    _check(reg, "f3.RU", -0.00436, k=6, cnt=6)
    assert reg["f3.RU"]["lo"] is None and reg["f3.RU"]["tag"] == "E"
