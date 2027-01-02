"""Registry test: every family parses, and one headline value per family matches
Appendix A (article/icml/manuscript/A_registry.md)."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RAW_RESULTS = Path("/mnt/B-SSD/fachel")
if not RAW_RESULTS.is_dir():
    pytest.skip(f"raw experiment results not available at {RAW_RESULTS}", allow_module_level=True)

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


def test_f14(reg):
    _check(reg, "f14.MU.ret", 5.67, 3.00, 8.33, 9, 10)
    assert reg["f14.MU.ret"]["p"] == pytest.approx(9.65e-4)
    _check(reg, "f14.UV.ret", 1.60, 0.29, 2.91, 8, 10)
    _check(reg, "f14.MV.ret", 7.27)
    _check(reg, "f14.MU.acq", -0.10, -1.99, 1.79)
    _check(reg, "f14.mean.M.ret", 0.0900)


def test_f15(reg):
    _check(reg, "f15.MRp.ret", 4.10, 0.61, 7.59, 9, 10)
    assert reg["f15.MRp.ret"]["p"] == pytest.approx(0.0262)
    _check(reg, "f15.RpU.ret", 1.97, 0.23, 3.71, 5, 10)
    _check(reg, "f15.MU.ret", 6.07)
    _check(reg, "f15.mean.M.ret", 0.0793)


def test_f16(reg):
    _check(reg, "f16.MR.ret", 1.50, -0.07, 3.07, 8, 10)
    assert reg["f16.MR.ret"]["p"] == pytest.approx(0.0596)
    _check(reg, "f16.RRp.ret", 0.30, -1.06, 1.66)
    _check(reg, "f16.MRp.ret", 1.80, 0.38, 3.22, 9, 10)
    _check(reg, "f16.mean.M.ret", 0.0480)


def test_f17(reg):
    _check(reg, "f17.MR.ret", 5.25, 3.25, 7.25, 19, 20)
    assert reg["f17.MR.ret"]["p"] == pytest.approx(2.74e-5)
    _check(reg, "f17.MR.faa", 5.03, 3.29, 6.76, 18, 20)
    _check(reg, "f17.MR.acq", 0.02, -1.29, 1.32)
    _check(reg, "f17.RRp.ret", -1.00, -2.32, 0.32, 4, 20)
    _check(reg, "f17.MRp.ret", 4.25, 2.29, 6.21, 16, 20)
    assert [reg[f"f17.mean.{a}.ret"]["value"] for a in ("M", "R", "Rp")] == [0.0850, 0.0325, 0.0425]


def test_pm(reg):
    _check(reg, "pm.FL.fgt", -0.1260, k=10, cnt=10)
    assert reg["pm.FL.fgt"]["p_holm"] == pytest.approx(0.00391)
    _check(reg, "pm.FL.faa", 0.0992, k=0, cnt=10)
    _check(reg, "pm.LV.fgt", 0.0616, k=9, cnt=10)
    assert reg["pm.LV.fgt"]["p"] == pytest.approx(0.0215)
    _check(reg, "pm.FV.fgt", -0.0644)
    assert reg["pm.FV.fgt"]["p"] == pytest.approx(0.109)
    _check(reg, "pm.abs.L.faa", 0.5275)
    _check(reg, "pm.abs.V.faa", 0.5879)


def test_rc(reg):
    _check(reg, "rc.FV.fgt", -0.1118, k=1, cnt=10)
    assert reg["rc.FV.fgt"]["p_holm"] == pytest.approx(0.043)
    _check(reg, "rc.EF.fgt", -0.0092, k=5, cnt=10)
    _check(reg, "rc.EF.faa", 0.0069, k=5, cnt=10)
    _check(reg, "rc.EL.fgt", -0.0921, k=9, cnt=10)
    assert reg["rc.EL.fgt"]["p"] == pytest.approx(0.02148)
    assert (reg["rc.time.exact"]["value"], reg["rc.time.frozen"]["value"]) == (611.0, 336.0)


def test_3b(reg):
    _check(reg, "3b.UV.exact", 0.0294, 0.0145, 0.0443, 10, 10)
    _check(reg, "3b.UV.frozen", 0.0289, 0.0152, 0.0426, 10, 10)
    assert reg["3b.UV.exact"]["p_holm"] == pytest.approx(2.02e-3)
    assert (reg["3b.frac.exact"]["value"], reg["3b.frac.frozen"]["value"]) == (0.673, 0.668)
    _check(reg, "3b.S1.exact", 0.0604, 0.0472, 0.0736, 10, 10)
    _check(reg, "3b.S1.frozen", 0.0581, 0.0466, 0.0696, 10, 10)
    _check(reg, "3b.S2.lrcE_V", -0.0353)
    _check(reg, "3b.S2.lrcF_V", -0.0350)
    _check(reg, "3b.S3.ap", 0.0028, -0.0026, 0.0082, 5, 10)
    _check(reg, "3b.S3.fgt", -0.0044, -0.0095, 0.0007)
    means = [reg[f"3b.mean.{a}.ap"]["value"] for a in ("vanilla", "exact", "frozen", "lrc_exact", "lrc_lorafa")]
    assert means == [0.3723, 0.4620, 0.4592, 0.4017, 0.4012]


def test_3c(reg):
    _check(reg, "3c.MR", 0.0006, -0.0014, 0.0027, 5, 10)
    assert reg["3c.MR"]["p"] == pytest.approx(0.497)
    _check(reg, "3c.S1", 0.0597, 0.0464, 0.0730, 10, 10)
    _check(reg, "3c.S2", 0.0021)
    _check(reg, "3c.S4.fgt.MR", -0.0024, -0.0051, 0.0004)
    _check(reg, "3c.overlap", 0.500)
    _check(reg, "3c.mean.random_fixed.ap", 0.4614)


def test_t7_families(reg):
    """Families added for the .tex number checker (T7): sources cited in Appendix A."""
    _check(reg, "l3.control_contrast_pct", 14.6)
    _check(reg, "rd.derpp.loss", -0.0405, k=0, cnt=20)
    _check(reg, "rd.replay.loss", -0.0272, k=0, cnt=20)
    _check(reg, "rd.mreplay.representative", 0.0097, 0.0074, 0.0121, 19, 20)
    _check(reg, "rd.derpp.representative", 0.0101, 0.0077, 0.0124, 20, 20)
    assert reg["rd.mreplay.loss"]["p"] == pytest.approx(1.9e-6)
    _check(reg, "rdp.MD.loss", 0.00204)
    _check(reg, "rdp.MD.representative", -0.006075)
    _check(reg, "rd50.MD.loss", 0.0035, k=44, cnt=50)
    _check(reg, "rd50.MD.representative", -0.0050, k=7, cnt=50)
    _check(reg, "p1.freeze1.faa", -1.31, -2.71, 0.08, 3, 10)
    _check(reg, "p1.freeze3.faa", -1.30, -2.24, -0.35, 1, 10)
    _check(reg, "p1.warmup.faa", -2.90, -5.14, -0.67, 2, 10)
    _check(reg, "p1.did.faa", -1.23, -4.70, 2.25, 4, 10)
    _check(reg, "p1.ref.faa", 4.83, 2.03, 7.63, 10, 10)
    _check(reg, "p1.ref.ret", 6.40, 4.05, 8.75, 9, 10)
    _check(reg, "hs.c100.faa", -1.41, k=0, cnt=10)
    assert reg["hs.c100.faa"]["p"] == pytest.approx(0.00195)
    _check(reg, "hs.c100.faa.hard", 0.0373)
    _check(reg, "hs.c100.faa.soft", 0.0514)
    _check(reg, "hs.c100.fgt", -11.68, k=0, cnt=10)
    _check(reg, "rank.slice.E_unmatched", 0.0625)
    _check(reg, "churn.kept.b1", 0.8450178179824562)
    _check(reg, "churn.kept.b5", 0.9505893640350878)
    _check(reg, "churn.vs_first.final", 0.6574492872807017)
    _check(reg, "c120.MU.ret", 6.30, 3.42, 9.18, 10, 10)
    _check(reg, "pm.prior.E085", 0.850)
    assert reg["pm.prior.E085"]["p"] == pytest.approx(0.754)


def test_heat_merge(reg):
    _check(reg, "hm.uniform.fgt", -0.0241, -0.0380, -0.0102, 12, 15)
    _check(reg, "hm.random.fgt", -0.0387, -0.0519, -0.0254, 15, 15)
    _check(reg, "hm.exact.fgt", -0.0074, -0.0275, 0.0128, 8, 15)
    _check(reg, "hma1.lorafa.faa", 0.0627, 0.0406, 0.0848, 14, 15)


def test_pen2(reg):
    _check(reg, "pen2.ML.fgt", -0.0400, k=12, cnt=12)
    assert reg["pen2.ML.fgt"]["p"] == pytest.approx(0.00049)
    assert [reg[f"pen2.acc.{a}"]["value"] for a in ("V", "M", "L")] == [0.1487, 0.1976, 0.1601]


def test_sw1(reg):
    """SW1 budget x beta sweep (MLP-S and MLP-P, exploratory): every cell is registered, tag E."""
    keys = sorted(k for k in reg if k.startswith("sw1."))
    assert len(keys) == 308, len(keys)
    for k in keys:
        assert reg[k]["tag"] == "E", k
        assert isinstance(reg[k]["value"], float), k
    # the five contrasts of the anchor cell (budget 0.25, strength 30) per Split-MNIST baseline
    _check(reg, "sw1.replay.b30.p0.25.UB", 0.25, -0.18, 0.67, 7, 10)
    _check(reg, "sw1.replay.b30.p0.25.RU", 0.31, -0.31, 0.93, 6, 10)
    _check(reg, "sw1.replay.b30.p0.25.MR", 1.09, 0.11, 2.06, 8, 10)
    _check(reg, "sw1.replay.b30.p0.25.MU", 1.40, 0.39, 2.40, 10, 10)
    _check(reg, "sw1.replay.b30.p0.25.MB", 1.64, 0.59, 2.70, 9, 10)
    _check(reg, "sw1.derpp.b30.p0.25.MU", 2.45, 1.59, 3.31, 10, 10)
    _check(reg, "sw1.replay_calibrated.b30.p0.25.MB", 2.29, 1.42, 3.16, 10, 10)
    _check(reg, "sw1.er_ace.b30.p0.75.MR", 1.05, 0.39, 1.71, 8, 10)
    _check(reg, "sw1.mlpp.b-.p0.25.MB", 16.83, 13.86, 19.80, 10, 10)
    # selection share and realised plasticity where the source has them
    _check(reg, "sw1.replay.b30.p0.25.share", 0.66)
    _check(reg, "sw1.replay.b30.p0.25.EM", 0.375)
    _check(reg, "sw1.mlpp.b-.p0.1.ER", 0.079)
    # a share the source reports as "n/a" (|M - B| <= 0.5 pp) is not a key
    assert "sw1.replay.b3.p0.1.share" not in reg and "sw1.er_ace.b30.p0.1.share" not in reg


# ---------------------------------------------------------------- table builder
_bspec = importlib.util.spec_from_file_location("build_icml_tables", ROOT / "scripts" / "build_icml_tables.py")
b = importlib.util.module_from_spec(_bspec)
_bspec.loader.exec_module(b)


@pytest.fixture(scope="module")
def rows(reg):
    return {row[0]: row for row in b.table1_rows(b.Reg(reg))}


def test_table1_shape(rows):
    assert len(rows) == 11
    assert all(len(r) == 5 for r in rows.values())


def test_table1_conversions(rows):
    lm = rows["LM-410M, soft (MiniPile loss, nats)"]
    assert lm[1] == "-0.00063 [-0.00102, -0.00024]"  # nats negated, lo/hi swapped
    assert lm[3] == "**+0.00337 [+0.00319, +0.00356]**"
    bh = rows["BERT, hard (T1 retention, pp), exploratory"]
    assert bh[1] == "+30.44"  # derived from means
    assert bh[2] == "-5.93"
    assert rows["Qwen-LoRA (FAA, pp)"][1] == "-6.04"
    assert rows["Qwen-LoRA (FAA, pp)"][2] == "**+9.92**"
    assert rows["Qwen-FT, hard (T1 retention, pp)"][3] == "**+4.25 [+2.31, +6.19]**"
    assert rows["Qwen-LoRA-Gen (AP, pp)"][3] == "**+0.06 [-0.14, +0.27]**"
    # the paper carries no run labels, seed counts or status tags in Table 1
    for cells in rows.values():
        for c in cells[1:]:
            assert "(" not in c and "/" not in c and " C" not in c, c


def test_to_tex():
    assert b.to_tex("**+1.14 [-0.87, +1.40] 19-20/20 C** (random_fixed)") == \
        r"\textbf{\boldmath $+1.14$ [$-0.87$, $+1.40$] 19--20/20 C} (random\_fixed)"


def test_table1_file_up_to_date():
    import os
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        assert b.main(["--check"]) == 0
    finally:
        os.chdir(cwd)
