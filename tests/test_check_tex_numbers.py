"""Tests for scripts/check_tex_numbers.py.

Part 1 (synthetic): a tiny fake .tex tree and a fake registry exercise every
conversion the checker accepts (identity, rounding, negation for nats, x100
for fraction families, abs for unsigned numbers, p-values, CI brackets, k/n
counts) and the allowlist.

Part 2 (real files): every `# derived:` line of article/icml/numbers_allowlist.txt
is recomputed from numbers.json and must reproduce the printed number at its
printed precision; every `# setting:` line must name an existing file that
contains the number.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_tex_numbers", ROOT / "scripts" / "check_tex_numbers.py")
c = importlib.util.module_from_spec(_spec)
sys.modules["check_tex_numbers"] = c  # dataclasses need the module registered
_spec.loader.exec_module(c)


def _e(value, lo=None, hi=None, k=None, n=None, p=None, p_holm=None, tag="C"):
    return {"value": value, "lo": lo, "hi": hi, "k": k, "n": n, "p": p, "p_holm": p_holm,
            "tag": tag, "source": "/x"}


FAKE_REG = {
    "f18.MR.ret": _e(4.25, 2.31, 6.19, 11, 12, p=0.000412),       # pp, identity
    "t3a.MR": _e(-0.00337, -0.00356, -0.00319, 10, 10, p=1.49e-11),  # nats, negated for display
    "3b.UV.exact": _e(0.0294, 0.0221, 0.0367, 10, 10, p=0.001, p_holm=0.00195),  # AP fraction
    "ra.MR": _e(12.23, k=10, n=10, p=0.00195),
    "pm.FL.faa": _e(0.0992, k=0, n=10, p=0.00195, p_holm=0.0039),
}


def _run(tmp_path, tex, allow=""):
    root = tmp_path / "latex"
    (root / "sections").mkdir(parents=True, exist_ok=True)
    (root / "sections" / "x.tex").write_text(tex, encoding="utf-8")
    al = tmp_path / "allow.txt"
    al.write_text(allow, encoding="utf-8")
    return c.check(root, FAKE_REG, c.load_allowlist(al))


def _misses(res):
    return [m.token for m in res.misses]


def test_known_number_passes(tmp_path):
    res = _run(tmp_path, "selection is +4.25 pp [+2.31, +6.19], 11/12 seeds, p = 0.0004.\n")
    assert _misses(res) == []
    assert res.checked == 5  # 4.25, two CI ends, p, 11/12


def test_unknown_number_fails_with_location(tmp_path):
    res = _run(tmp_path, "line one\nthe gain is +4.31 pp.\n")
    assert _misses(res) == ["+4.31"]
    m = res.misses[0]
    assert m.path.name == "x.tex" and m.line == 2


def test_miss_makes_the_process_exit_non_zero(tmp_path, monkeypatch):
    # main() must be a real gate: a residual miss exits non-zero, a clean tree exits 0.
    root = tmp_path / "latex"
    (root / "sections").mkdir(parents=True, exist_ok=True)
    tex = root / "sections" / "x.tex"
    reg = tmp_path / "numbers.json"
    reg.write_text(json.dumps(FAKE_REG), encoding="utf-8")
    allow = tmp_path / "allow.txt"
    allow.write_text("", encoding="utf-8")
    monkeypatch.setattr(c, "TEX_ROOT", root)
    monkeypatch.setattr(c, "NUMBERS", reg)
    monkeypatch.setattr(c, "ALLOWLIST", allow)
    tex.write_text("the gain is +4.31 pp.\n", encoding="utf-8")
    assert c.main([]) == 1
    tex.write_text("selection is +4.25 pp.\n", encoding="utf-8")
    assert c.main([]) == 0


def test_rounding_to_printed_precision(tmp_path):
    assert _misses(_run(tmp_path, "+12.2 pp and +12 pp\n")) == []


def test_sign_flip_fails(tmp_path):
    # a signed pp number must keep its source sign (pp families are not negated)
    assert _misses(_run(tmp_path, "-4.25 pp\n")) == ["-4.25"]


def test_unsigned_uses_abs(tmp_path):
    assert _misses(_run(tmp_path, "the loss drops by 0.00337 nats\n")) == []


def test_negated_nats_pass(tmp_path):
    res = _run(tmp_path, "+0.00337 nats [+0.00319, +0.00356]\n")
    assert _misses(res) == []


def test_x100_fraction_family_passes(tmp_path):
    assert _misses(_run(tmp_path, "AP +2.94 pp [+2.21, +3.67]; FAA +9.92 pp\n")) == []


def test_x100_not_applied_outside_fraction_families(tmp_path):
    # 0.1223 x 100 would be 12.23 but ra.* is already in pp, so 1223 is never accepted
    assert _misses(_run(tmp_path, "+1223.00 pp\n")) == ["+1223.00"]


def test_p_values_and_holm(tmp_path):
    tex = "p = 0.002, $p_{\\mathrm{Holm}}$ = 0.0039 and p=0.00195\n"
    assert _misses(_run(tmp_path, tex)) == []
    assert _misses(_run(tmp_path, "p = 0.31\n")) == ["0.31"]


def test_counts(tmp_path):
    assert _misses(_run(tmp_path, "10/10 seeds, 0/10 and 1/12; 5+/5- \n")) == ["5+/5-"]
    # 1/12 passes as the complement of 11/12; 5+/5- (n = 10, k = 5) is in no entry


def test_ranges_check_every_endpoint(tmp_path):
    assert _misses(_run(tmp_path, "+2.31 to +6.19 pp\n")) == []
    assert _misses(_run(tmp_path, "+2.30 to +6.19 pp\n")) == ["+2.30"]


def test_scientific_p_values(tmp_path):
    # p = 0.000412 printed as 4.1e-4 and as a bound; 4.0e-4 is off by more than half a unit
    assert _misses(_run(tmp_path, "p = 4.1e-4; $p_{\\mathrm{Holm}}$ $\\le$ 3.9e-3\n")) == []
    assert _misses(_run(tmp_path, "p = 4.0e-4\n")) == ["4.0e-4"]


def test_p_without_equals_sign(tmp_path):
    # source-style "p 5.42e-4", "sign p 0.0010", "Holm 0.0039", "Holm $\\le$ 3.9e-3"
    assert _misses(_run(tmp_path, "p 4.1e-4, Holm 0.0039, Holm $\\le$ 3.9e-3, Holm over 5\n")) == []
    assert _misses(_run(tmp_path, "sign p 0.31\n")) == ["0.31"]


def test_hyphen_ranges_are_ranges_not_negatives(tmp_path):
    # "2-6\\%" is 2 to 6 percent, not -6; seeds 700-711 next to a pp number are not chained in
    assert _misses(_run(tmp_path, "2-6\\% of units\n")) == []
    assert _misses(_run(tmp_path, "seeds 700-711, +4.25 pp\n")) == []
    assert _misses(_run(tmp_path, "0--10/10 seeds\n")) == []


def test_non_counts_are_skipped(tmp_path):
    tex = ("4,214,016/6,769,920 remain; scale 2039808/3317760; minimum p is 2/2\\^{}10; "
           "[RESOLVED 14/11 from logs]; read 11/11\n")
    res = _run(tmp_path, tex)
    assert _misses(res) == []


def test_unit_must_fit_the_family(tmp_path):
    # a nat number must come from an LM (nat) family and a pp/% number must not
    assert _misses(_run(tmp_path, "+4.25 nats\n")) == ["+4.25"]
    assert _misses(_run(tmp_path, "0.00337 pp\n")) == ["0.00337"]


def test_comments_are_ignored(tmp_path):
    assert _misses(_run(tmp_path, "% +99.99 pp in a comment\nok 50\\% escaped +4.25 pp\n")) == ["50"]


def test_allowlisted_passes(tmp_path):
    allow = "+10.60  # derived: v('f18.MR.ret') + 6.35\n50  # setting: config.yaml\n"
    res = _run(tmp_path, "sum +10.60 pp, budget 50\\%\n", allow)
    assert _misses(res) == []
    assert res.allowlisted == 2


def test_allowlist_parse_and_eval():
    entries = c.parse_allowlist("+10.60  # derived: v('f18.MR.ret') + 6.35\n# a comment\n4/5  # derived: '4/5'\n")
    assert [e.token for e in entries] == ["+10.60", "4/5"]
    assert c.derived_ok(entries[0], FAKE_REG)
    bad = c.parse_allowlist("+10.70  # derived: v('f18.MR.ret') + 6.35\n")[0]
    assert not c.derived_ok(bad, FAKE_REG)


# ---------------------------------------------------------------- real allowlist
REAL_ALLOW = ROOT / "article" / "icml" / "numbers_allowlist.txt"
REAL_REG = ROOT / "article" / "icml" / "numbers.json"


def _real_entries():
    if not REAL_ALLOW.exists():
        return []
    return c.parse_allowlist(REAL_ALLOW.read_text(encoding="utf-8"))


@pytest.mark.parametrize("entry", [e for e in _real_entries() if e.kind == "derived"], ids=lambda e: e.token)
def test_real_derived_arithmetic(entry):
    reg = json.loads(REAL_REG.read_text(encoding="utf-8"))
    assert c.derived_ok(entry, reg), f"{entry.token} != {entry.formula} = {c.eval_formula(entry.formula, reg)!r}"


@pytest.mark.parametrize("entry", [e for e in _real_entries() if e.kind == "setting"], ids=lambda e: e.token)
def test_real_settings_exist_in_source(entry):
    if entry.formula.startswith("/mnt/") and not Path("/mnt/B-SSD/fachel").is_dir():
        pytest.skip("source lives on the lab machine")
    assert c.setting_ok(entry, ROOT), f"{entry.token}: not found in {entry.formula}"


def test_every_allowlist_line_is_justified():
    for ln in REAL_ALLOW.read_text(encoding="utf-8").splitlines() if REAL_ALLOW.exists() else []:
        s = ln.strip()
        assert not s or s.startswith("#") or ("# derived:" in s or "# setting:" in s), ln
