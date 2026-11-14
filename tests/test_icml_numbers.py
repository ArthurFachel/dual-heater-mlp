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
