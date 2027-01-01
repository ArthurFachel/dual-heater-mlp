#!/usr/bin/env python3
"""Single source for every number in the ICML paper.

Each FAMILY is (analysis file on the Lab, [(key, regex, tag), ...]). Every regex
uses named groups taken from the helpers below; missing groups are stored as
None (some source formats carry no CI, no sign count or no p-value), never
invented.

Entry schema in article/icml/numbers.json:
  {key: {"value": float, "lo": float|None, "hi": float|None, "k": int|None,
         "n": int|None, "p": float|None, "p_holm": float|None,
         "tag": "C|S|c|E", "source": absolute path}}

Conventions
- Values are stored exactly as printed in the source: same unit (pp, nat, AP
  fraction, forgetting fraction), same sign, same direction of the contrast.
  Conversions for display (LM nats -> "positive = better", AP -> pp) live in
  scripts/build_icml_tables.py, not here.
- k is the first count of the source's sign fraction ("a favor 17/20",
  "lower in first arm 10/10", "10-/0+", "5+/5"); n is the number of seeds.
  For "a/b" with signs (e.g. "10-/0+", "5+/5") n = a + b.
- Tags: C = pre-registered primary, S = pre-registered secondary,
  c = descriptive/secondary of a confirmatory run (not in the family),
  E = exploratory.
- Brazilian-Portuguese sources use decimal commas and U+2212 minus; the
  parser accepts both.

Usage: python scripts/icml_numbers.py [--check]   (run from the repo root)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

L = "/mnt/B-SSD/fachel"
OUT = Path("article/icml/numbers.json")

NUM = r"[+\-\u2212]?\d+(?:[.,]\d+)?(?:e[+\-]?\d+)?"


def g(name: str) -> str:
    return rf"(?P<{name}>{NUM})"


V, LO, HI, P, PH = g("value"), g("lo"), g("hi"), g("p"), g("p_holm")
K = r"(?P<k>\d+)"
NN = r"(?P<n>\d+)"
KN = K + "/" + NN  # "17/20"
KSPLIT = r"(?P<k>\d+)[+\-\u2212]?/(?P<k2>\d+)[+\-\u2212]?"  # "10-/0+", "5+/5"
CI = r"\[" + LO + r"[;,] " + HI + r"\]"
CI95 = r"IC95 " + CI
SKIP = r"(?:[^\n]*\n)*?"  # lazily skip whole lines (to anchor inside a section)

FAMILIES: dict[str, tuple[str, list[tuple[str, str, str]]]] = {}


def fam(name: str, path: str, entries: list[tuple[str, str, str]]) -> None:
    FAMILIES[name] = (path, entries)


# ---------------------------------------------------------------- F18 (Qwen-FT, 4 arms)
_F18_ARMS = {"M": "hard_b0.75", "R": "hard_random_fixed_b0.75", "U": "reduced_lr", "V": "vanilla"}
_F18_CONTRASTS = {"UV": ("U", "V"), "RU": ("R", "U"), "MR": ("M", "R"), "MU": ("M", "U"), "MV": ("M", "V")}
_F18_ENDPOINTS = {"ret": "retention_first_task", "faa": "final_average_accuracy", "acq": "acquisition_last_task"}


def _f18_like(prefix: str) -> list[tuple[str, str, str]]:
    out = [(f"{prefix}.MR.ret", r"M - R: " + V + r" pp " + CI95 + r" p " + P + r" a favor " + KN + r" p sinal", "C")]
    for ep, sec in _F18_ENDPOINTS.items():
        for c, (a, b) in _F18_CONTRASTS.items():
            if ep == "ret" and c == "MR":
                continue
            line = re.escape(f"{_F18_ARMS[a]} - {_F18_ARMS[b]}: ")
            out.append((f"{prefix}.{c}.{ep}",
                         r"\n  " + sec + r"\n" + SKIP + r"\s+" + line + V + r" pp " + CI + " " + KN + r" p " + P, "S"))
    for arm, label in (("M", "M hard_b0.75"), ("R", "R hard_random_fixed_b0.75"),
                       ("U", "U reduced_lr (mean factor)"), ("V", "V vanilla")):
        for ep, word in (("ret", "ret"), ("faa", "FAA"), ("acq", "aq")):
            pat = re.escape(label) + r" \(n " + NN + r"\): [^\n]*?\b" + word + " " + V
            out.append((f"{prefix}.mean.{arm}.{ep}", pat, "c"))
    return out


fam("F18", f"{L}/dh-qwen-decomp/results/f18_qwen_decomp_4arms/analysis_preregistered.txt", _f18_like("f18"))

# ------------------------------------------- POOL (pooled selection replications, Qwen-FT)
_POOL = f"{L}/dh-paper/article/icml/pooled_selection.txt"
_pool: list[tuple[str, str, str]] = [
    ("pool.fixed", r"POOL fixed n_seeds " + NN + r" mean_pp " + V + r" lo_pp " + LO + r" hi_pp " + HI, "c"),
    ("pool.fixed.rand", r"POOL fixed .*?random_pp " + V + r" random_lo_pp " + LO + r" random_hi_pp " + HI, "c"),
    ("pool.het", r"POOL fixed .*?q " + V + r" df " + K + r" p " + P, "c"),
    ("pool.i2", r"POOL fixed .*?i2 " + V, "c"),
    ("pool.all", r"POOL all n_seeds " + NN + r" mean_pp " + V + r" lo_pp " + LO + r" hi_pp " + HI, "c"),
]
for _s in ("first", "second", "third", "fourth"):
    _pool.append((f"pool.study.{_s}.retm", r"STUDY " + _s + r" .*?ret_m_pct " + V, "c"))
    _pool.append((f"pool.study.{_s}.retr", r"STUDY " + _s + r" .*?ret_r_pct " + V, "c"))
fam("POOL", _POOL, _pool)

# ------------------------------------------- CRIT (criterion ablation, paired intervals)
_CRIT = f"{L}/dh-paper/docs/results/criterion_ablation_intervals.txt"
fam("NORM", f"{L}/dh-paper/article/icml/masked_update_norms.txt", [
    (f"norm.{_a}.esup", rf"NORM arm {_a} n " + NN + r" esup " + V, "E") for _a in ("M", "U", "R")
] + [
    (f"norm.{_a}.ratio", rf"NORM arm {_a} .*?esup \S+ ratio " + V, "E") for _a in ("M", "U", "R")
] + [
    (f"norm.{_a}.cos", rf"NORM arm {_a} .*?ratio \S+ cos " + V, "E") for _a in ("M", "U", "R")
] + [
    (f"norm.{_a}.corr", rf"NORM arm {_a} .*?cos \S+ corr " + V, "E") for _a in ("M", "U", "R")
] + [
    ("norm.paired.esup", r"NORM paired n " + NN + r" esup_diff " + V, "E"),
    ("norm.paired.esup.sd", r"NORM paired .*?esup_sd " + V, "E"),
    ("norm.paired.ratio", r"NORM paired .*?ratio_diff " + V, "E"),
    ("norm.paired.ratio.sd", r"NORM paired .*?ratio_sd " + V, "E"),
])

fam("CRIT", _CRIT, [
    ("crit.MR", r"CRIT mag_minus_random n " + NN + r" mean_pp " + V + r" lo_pp " + LO + r" hi_pp " + HI, "C"),
    ("crit.FM", r"CRIT func_minus_mag n " + NN + r" mean_pp " + V + r" lo_pp " + LO + r" hi_pp " + HI, "C"),
])

# ---------------------------------------------------------------- T3a (LM-410M, F13 band)
_T3A = f"{L}/ncp/runs/t3a_confirm_random_vanilla/analysis_preregistered.txt"
_LM_TAIL = r" nat " + CI95 + r" sd \S+ p " + P + r" lower in first arm " + KN
fam("T3a", _T3A, [
    ("t3a.MR", r"\n  M - R: " + V + _LM_TAIL, "C"),
    ("t3a.RU", r"shape R - U \(MiniPile\): " + V + _LM_TAIL, "S"),
    ("t3a.UV", r"plasticity U - V \(MiniPile\): " + V + _LM_TAIL, "S"),
    ("t3a.MU", r"M - U \(MiniPile, F13 primary, reproduced\): " + V + _LM_TAIL, "S"),
    ("t3a.MV", r"M - V \(MiniPile\): " + V + _LM_TAIL, "S"),
    ("t3a.fw.MR", r"M - R \(FineWeb\): " + V + _LM_TAIL, "S"),
    ("t3a.fw.RU", r"R - U \(FineWeb\): " + V + _LM_TAIL, "S"),
    ("t3a.fw.UV", r"U - V \(FineWeb\): " + V + _LM_TAIL, "S"),
    ("t3a.fw.MV", r"M - V \(FineWeb\): " + V + _LM_TAIL, "S"),
    ("t3a.vanilla_forgetting", r"vanilla forgetting \(MiniPile final - step 0\): " + V + " nat", "c"),
])

# ---------------------------------------------------------------- T3b (BERT soft 30, 5 pairs)
PAIRS = ["banking -> credit_cards", "auto_and_commute -> travel", "kitchen_and_dining -> home",
         "small_talk -> meta", "utility -> work"]
_T3B_CONTRASTS = {"RU": "shape R - U", "UV": "plasticity U - V", "MU": "M - U (F12 replica)", "MV": "M - V"}
_T3B_ENDPOINTS = {"ret": "task1_retention", "faa": "final_average_accuracy", "acq": "task2_acquisition"}
_t3b: list[tuple[str, str, str]] = []
for _i, _pair in enumerate(PAIRS):
    _t3b.append((f"t3b.MR.{_i}", re.escape(_pair) + r"\s+n " + NN + r"\s+" + V + r" pp " + CI95 + r" p " + P
                 + r" Holm " + PH + r" in favour " + K + r"/\d+", "C"))
    _block = re.escape(_pair) + r" \(n \d+\)\n" + SKIP
    for _ep, _sec in _T3B_ENDPOINTS.items():
        for _c, _lab in _T3B_CONTRASTS.items():
            _t3b.append((f"t3b.{_c}.{_ep}.{_i}",
                         _block + r"\s+" + _sec + r"\s+\|[^\n]*?" + re.escape(_lab) + ": " + V + r" pp " + CI
                         + r" p " + P + " " + KN, "S"))
    for _arm, _word in (("M", "magnitude"), ("U", "uniform"), ("R", "random"), ("V", "vanilla")):
        _t3b.append((f"t3b.mean_ret.{_arm}.{_i}", _block + r"\s+mean ret T1:[^\n]*?\b" + _word + " " + V, "c"))
fam("T3b", f"{L}/dh-conc2x2/results/t3b_bert_random_soft/analysis_preregistered.txt", _t3b)


# ---------------------------------------------------------------- F11 (MLP-S, M - U, 4 baselines)
_MLP_BASES = ["replay", "derpp", "replay_calibrated", "er_ace"]
_f11: list[tuple[str, str, str]] = []
for _b in _MLP_BASES:
    _f11.append((f"f11.MU.{_b}", r"\n" + _b + r"\s+SH-uniforme " + V + r" pp " + CI95 + r" p " + P + r" Holm " + PH
                 + r" a favor " + KN, "C"))
    for _metric, _word in (("faa", "FAA"), ("fgt", "esquec.")):
        for _arm in ("B", "SH", "UN"):
            _f11.append((f"f11.{_metric}.{_arm}.{_b}",
                         r"\n" + _b + r"\s+[^\n]*?" + re.escape(_word) + r"[^\n]*?\b" + _arm + " " + V, "c"))
fam("F11", f"{L}/dh-uniform-ctrl/results/confirm_uniform_control/analysis_preregistered.txt", _f11)

# ---------------------------------------------------------------- T3c (MLP-S x4 + MLP-P, M - R(fixed))
_T3C_HOSTS = {"replay": "MLP-S replay", "derpp": "MLP-S derpp", "replay_calibrated": "MLP-S replay_calibrated",
              "er_ace": "MLP-S er_ace", "mlpp": "MLP-P hard"}
_T3C_CONTRASTS = {"RU": "shape R - U", "UB": "plasticity U - B", "MU": "M - U (replication)", "MB": "M - B",
                  "fgt.MR": "forgetting M - R"}
_t3c: list[tuple[str, str, str]] = []
for _h, _lab in _T3C_HOSTS.items():
    _t3c.append((f"t3c.MR.{_h}", r"\n  " + re.escape(_lab) + r"\s+" + V + r" pp " + CI95 + r" p " + P + r" Holm " + PH
                 + " " + KN + r" sign p", "C"))
    for _c, _cl in _T3C_CONTRASTS.items():
        _t3c.append((f"t3c.{_c}.{_h}", r"\n  " + re.escape(_lab) + r"\s+" + re.escape(_cl) + ": " + V + r" pp " + CI
                     + " " + KN + r" p " + P, "S"))
    _t3c.append((f"t3c.overlap.{_h}", r"\n  " + re.escape(_lab) + r"\s+mean overlap of R with own selection: " + V, "c"))
fam("T3c", f"{L}/dh-uniform-ctrl/results/t3c_random_fixed_mlp/analysis_preregistered.txt", _t3c)

# ---------------------------------------------------------------- F19 (UPGD on MLP-S, 4 arms)
_f19 = [("f19.MR", r"UPGD M - R: " + V + r" pp " + CI95 + r" p " + P + " " + KN + r" sign p", "C")]
for _c, _lab in (("UV", "plasticity U - V"), ("RU", "shape R - U"), ("MU", "M - U"), ("MV", "M - V"),
                 ("fgt.MR", "forgetting M - R")):
    _f19.append((f"f19.{_c}", r"\n  " + re.escape(_lab) + ": " + V + r" pp " + CI + " " + KN + r" p " + P, "S"))
for _arm, _name in (("V", "replay_upgd_vanilla"), ("M", "replay_upgd"), ("U", "replay_upgd_uniform"),
                    ("R", "replay_upgd_random_fixed")):
    _f19.append((f"f19.mean_faa.{_arm}", r"means FAA:[^\n]*? " + _name + " " + V, "c"))
_f19 += [("f19.mean_E.M", r"mean E_M " + V, "c"), ("f19.mean_E.R", r"mean E_R " + V, "c")]
fam("F19", f"{L}/dh-uniform-ctrl/results/f19_upgd_decomp/analysis_preregistered.txt", _f19)

# ---------------------------------------------------------------- F7 / F8 (exploratory, MLP-S and MLP-P)
_F78_TAIL = r" pp, " + CI95 + r", sd \S+, a favor " + KN
_f78: list[tuple[str, str, str]] = []
for _b, _hdr in (("derpp", "## B = derpp"), ("cal", "## B = replay_calibrated")):
    for _c, _lab in (("MU", "SlowHeat+B - B+uniforme (PRIMARIO)"), ("MB", "SlowHeat+B - B"), ("UB", "B+uniforme - B")):
        _f78.append((f"f7.{_b}.{_c}", re.escape(_hdr) + r"\n" + SKIP + r"  " + re.escape(_lab) + ": " + V + _F78_TAIL, "E"))
for _c, _lab in (("HU", "hard - uniforme (PRIMARIO)"), ("UV", "uniforme - vanilla"),
                 ("HV", "hard - vanilla (original: +16,99)")):
    _f78.append((f"f8.{_c}", r"F8 Permuted-MNIST" + SKIP + r"  " + re.escape(_lab) + ": " + V + _F78_TAIL, "E"))
fam("F7F8", f"{L}/dual-heat-direcoes/followups/F7_F8_uniform_baselines_permuted.txt", _f78)


# ---------------------------------------------------------------- F12 (BERT soft 30, M - U, 5 pairs)
_f12: list[tuple[str, str, str]] = []
for _i, _pair in enumerate(PAIRS):
    _p = re.escape(_pair)
    _f12.append((f"f12.MU.{_i}", _p + r"\s+n " + NN + r"\s+" + V + r" pp " + CI95 + r" p " + P + r" Holm " + PH
                 + r" a favor " + K + r"/\d+", "C"))
    _l1 = _p + r"\s+ret T1 "
    _l2 = _l1 + r"[^\n]*\n\s+FAA "
    for _arm in ("VA", "SH", "UN"):
        _f12.append((f"f12.ret.{_arm}.{_i}", _l1 + r"[^\n]*?\b" + _arm + " " + V, "c"))
        _f12.append((f"f12.faa.{_arm}.{_i}", _l2 + r"[^\n]*?\b" + _arm + " " + V, "c"))
    _f12.append((f"f12.faa.MU.{_i}", _l1 + r"[^\n]*?\| fina SH-UN " + V + " " + CI + " " + KN, "c"))
    _f12.append((f"f12.acq.MU.{_i}", _l1 + r"[^\n]*?\| task SH-UN " + V + " " + CI + " " + KN, "c"))
    _f12.append((f"f12.MV.{_i}", _l2 + r"[^\n]*?SH-VA ret " + V + " pp", "c"))
    _f12.append((f"f12.UV.{_i}", _l2 + r"[^\n]*?UN-VA ret " + V + " pp", "c"))
fam("F12", f"{L}/dh-conc2x2/results/confirm_bert_soft30/analysis_preregistered.txt", _f12)

# ---------------------------------------------------------------- BERT hard decomposition (exploratory)
_CELL = r"\s*\**"
_bh: list[tuple[str, str, str]] = []
for _arm, _lab in (("V", "vanilla"), ("R", "máscara aleatória"), ("U", "lr uniforme"), ("M", "SlowHeat `\\|z\\|`")):
    for _col, _ep in enumerate(("acq1", "ret", "acq2", "faa")):
        _bh.append((f"bh.{_ep}.{_arm}", r"\| " + re.escape(_lab) + r" \|" + r"[^|\n]*\|" * _col + _CELL + V + r"\**\s*\|", "E"))
for _c, _lab in (("MR", "SlowHeat \u2212 aleatório"), ("UR", "lr uniforme \u2212 aleatório"), ("MU", "SlowHeat \u2212 lr uniforme")):
    for _col, _ep in enumerate(("ret", "faa", "acq2")):
        _bh.append((f"bh.{_c}.{_ep}", r"\| \**" + re.escape(_lab) + r"\** \|" + r"[^|\n]*\|" * _col + _CELL + V
                    + r" pp, " + KSPLIT + r"(?:, p=" + P + r")?\**\s*\|", "E"))
fam("BH", f"{L}/dh-conc2x2/docs/results/uniform_lr_control_exploratory.md", _bh)

# ---------------------------------------------------------------- R-A / R-B (criterion ablation, BERT hard)
_RA_ROW = r" \| \**" + V + r" pp\** \| [^|]* \| \**" + KSPLIT + r"\** \| " + P + r" \| \**" + PH
_ra = [("ra.MR", r"\| `magnitude \u2212 aleatório`" + _RA_ROW, "C"),
       ("rb.FM", r"\| `funcional \u2212 magnitude`" + _RA_ROW, "C")]
for _arm, _lab in (("mag", "`slowheat_magnitude_hard`"), ("func", "`slowheat_hard` (funcional)"),
                   ("random", "`slowheat_random_hard`"), ("vanilla", "`vanilla`")):
    _ra.append((f"ra.abs.{_arm}.ret", r"\| " + re.escape(_lab) + r" \| \**" + V + r"%", "c"))
    _ra.append((f"ra.abs.{_arm}.faa", r"\| " + re.escape(_lab) + r" \| \**" + NUM + r"%\** \| \**" + V + r"%", "c"))
    if _arm != "vanilla":
        _ra.append((f"ra.var.{_arm}", r"\| " + re.escape(_lab) + r" \| " + V + r" \|\n", "c"))
fam("RA", f"{L}/dh-paper/docs/results/criterion_ablation_results.md", _ra)

# ---------------------------------------------------------------- F13 (LM-410M FFN soft 30, M - U)
fam("F13", f"{L}/ncp/runs/f13_confirm_ffn_soft30/analysis_preregistered.txt", [
    ("f13.MU", r"Primário MiniPile SH - uniforme: " + V + r" nat " + CI95 + r" sd \S+ p " + P + r" a favor " + KN, "C"),
    ("f13.fw.MU", r"Secundário FineWeb SH - uniforme: " + V + r" nat " + CI95 + r" a favor " + KN, "S"),
    ("f13.uniform_forgetting", r"Esquecimento do uniforme \(MiniPile final - step 0\): " + V + " nat", "c"),
    ("f13.rel_D", r"D relativo " + V + "%", "c"),
])

# ---------------------------------------------------------------- F2 / F3 (LM-410M short protocol, exploratory)
_f3: list[tuple[str, str, str]] = []
for _key, _hdr in (("f2.MU", "## F2 forca 3: slowheat - uniform"), ("f3.MR", "## F3 forca 30: slowheat - random"),
                   ("f3.RU", "## F3 forca 30: random - uniform")):
    for _corpus, _sfx in (("MiniPile", ""), ("FineWeb", ".fw")):
        _name = _key.replace(".", _sfx + ".", 1) if _sfx else _key
        _f3.append((_name, re.escape(_hdr) + r"\n" + SKIP + _corpus + r": n=" + NN + r" media " + V
                    + r" sd \S+ min \S+ max \S+ a favor " + K + r"/\d+", "E"))
fam("F2F3", f"{L}/dual-heat-direcoes/followups/F2_F3_ncp_ffn.txt", _f3)


# ---------------------------------------------------------------- F14 - F17 (Qwen-FT hard, earlier bands)
# arm codes: M hard_b0.75, U reduced_lr, V vanilla, R hard_random_fixed_b0.75 (fixed), Rp hard_permuted_b0.75 (re-drawn)
_QARMS = {"M": "hard_b0.75", "U": "reduced_lr", "V": "vanilla", "R": "hard_random_fixed_b0.75",
          "Rp": "hard_permuted_b0.75"}
_QEP = {"ret": "retention_first_task", "faa": "final_average_accuracy", "acq": "acquisition_last_task"}


def _qwen_family(prefix, primary, secondaries, means, mean_words=("ret", "FAA", "aq")):
    a, b = primary
    out = [(f"{prefix}.{a}{b}.ret", r"Primário retenção t0 " + re.escape(f"{_QARMS[a]} - {_QARMS[b]}") + ": " + V
            + r" pp " + CI95 + r" p " + P + r" a favor " + KN + r" p sinal", "C")]
    for a, b, ep in secondaries:
        out.append((f"{prefix}.{a}{b}.{ep}", r"\n  " + re.escape(f"{_QARMS[a]} - {_QARMS[b]} {_QEP[ep]}") + ": " + V
                    + r" pp " + CI + " " + KN + r" p " + P, "c"))  # A_registry labels these "c"
    for arm in means:
        for word, ep in zip(mean_words, ("ret", "faa", "acq")):
            out.append((f"{prefix}.mean.{arm}.{ep}", r"média " + re.escape(_QARMS[arm]) + r"(?: \(n " + NN + r"\))?:"
                        + r"[^\n]*?\b" + word + " " + V, "c"))
    return out


fam("F14", f"{L}/dh-qwen-f14/results/f14_confirm_qwen_hard/analysis_preregistered.txt", _qwen_family(
    "f14", ("M", "U"), [("M", "U", "faa"), ("M", "U", "acq"), ("M", "V", "ret"), ("U", "V", "ret")],
    ("M", "U", "V"), mean_words=("ret", "FAA")))
fam("F15", f"{L}/dh-qwen-f14/results/f15_confirm_qwen_hard_permuted/analysis_preregistered.txt", _qwen_family(
    "f15", ("M", "Rp"), [("M", "Rp", "faa"), ("M", "Rp", "acq"), ("M", "U", "ret"), ("Rp", "U", "ret"),
                         ("M", "U", "faa")], ("M", "Rp", "U")))
for _f, _dir in (("F16", f"{L}/dh-qwen-f14/results/f16_confirm_qwen_hard_random_fixed"),
                 ("F17", f"{L}/dh-f17/results/f17_confirm_qwen_hard_random_fixed")):
    fam(_f, f"{_dir}/analysis_preregistered.txt", _qwen_family(
        _f.lower(), ("M", "R"), [("M", "R", "faa"), ("M", "R", "acq"), ("R", "Rp", "ret"), ("M", "Rp", "ret")],
        ("M", "R", "Rp")))


# ---------------------------------------------------------------- markdown helpers (Portuguese result docs)
MINUS = "\u2212"
_MDNUM = r"\s*\**" + NUM + r"\**\s*"


def md_row(label: str, ncols: int, col: int) -> str:
    """Regex for '| label | n1 | n2 | ... |' with all ncols numeric; captures column col as value."""
    cells = [(r"\s*\**" + V + r"\**\s*") if i == col else _MDNUM for i in range(ncols)]
    return r"\n\| " + re.escape(label) + r" \|" + r"\|".join(cells) + r"\|"


_SIGNTAB = r" \| \**" + V + r"\** \| [^|]* \| \**" + KSPLIT + r"\** \| " + P + r" \| \**" + PH + r"\**"

# ---------------------------------------------------------------- PM (Qwen-LoRA plasticity matched)
_pm = [("pm.FL.fgt", r"\| `frozen_a_control " + MINUS + r" lr_control` \(forgetting\)" + _SIGNTAB, "C"),
       ("pm.FL.faa", r"\| `frozen_a_control " + MINUS + r" lr_control` \(FAA\)" + _SIGNTAB, "C"),
       ("pm.FV.fgt", r"\| `frozen_a_control " + MINUS + r" vanilla` \| \**" + V + r"\** \| \**" + KSPLIT
        + r"\** \| \**" + P, "c"),
       ("pm.LV.fgt", r"\| `lr_control " + MINUS + r" vanilla` \| \**" + V + r"\** \| \**" + KSPLIT
        + r"\** \| \**" + P, "c"),
       ("pm.lr_scale", r"6\.769\.920 = " + V, "c"),
       ("pm.prior.E085", r"com `E = " + V + r"` e deu\s+nulo \(p = " + P + r"\)", "c")]
for _arm, _lab in (("V", "`vanilla`"), ("L", "`lr_control`"), ("F", "`frozen_a_control`")):
    for _col, _ep in enumerate(("fgt", "faa", "acq", "ret")):
        _pm.append((f"pm.abs.{_arm}.{_ep}", md_row(_lab, 4, _col), "c"))
fam("PM", f"{L}/dh-qwen-f14/docs/results/plasticity_matched_results.md", _pm)

# ---------------------------------------------------------------- RC (exact decomposition: frozen A vs SlowHeat on B)
fam("RC", f"{L}/dh-qwen-f14/docs/results/exact_decomposition_results.md", [
    ("rc.FV.fgt", r"\| `frozen_a_control " + MINUS + r" vanilla`" + _SIGNTAB, "C"),
    ("rc.EF.fgt", r"\| `exact " + MINUS + r" frozen_a_control`" + _SIGNTAB, "C"),
    ("rc.FV.faa", r"FAA \(secundário, exploratório\): `frozen_a_control " + MINUS + r" vanilla` " + V + r" \("
     + KSPLIT + r",\s+p = " + P, "c"),
    ("rc.EF.faa", r"`exact " + MINUS + r" frozen_a_control` " + V + r" \(" + KSPLIT + r", p = " + P, "c"),
    ("rc.EL.fgt", r"`exact " + MINUS + r" lr_control` \(forgetting " + V + ", " + KSPLIT + r",\s+p = " + P, "C"),
    ("rc.time.exact", r"`exact` roda a ~" + V + " s", "c"),
    ("rc.time.frozen", r"`exact` roda a ~\d+ s contra ~" + V + " s", "c"),
])

# ---------------------------------------------------------------- 3b (Qwen-LoRA-Gen, plasticity U - V)
_GEN = r"\s+" + V + r" \(sd \S+\) " + CI95 + " " + KN + r" [<>]0\s+p " + P
_3b = [("3b.UV.exact", r"PRIMARIO:" + SKIP + r"  exact" + _GEN + r"\s+Holm " + PH, "C"),
       ("3b.UV.frozen", r"PRIMARIO:" + SKIP + r"  frozen_a_control" + _GEN + r"\s+Holm " + PH, "C"),
       ("3b.frac.exact", r"PRIMARIO:" + SKIP + r"  exact\s[^\n]*\n[^\n]*fracao D_matched/D_unmatched " + V, "c"),
       ("3b.frac.frozen", r"PRIMARIO:" + SKIP + r"  frozen_a_control\s[^\n]*\n[^\n]*fracao D_matched/D_unmatched "
        + V, "c"),
       ("3b.S1.exact", r"\nS1:" + SKIP + r"  exact" + _GEN, "S"),
       ("3b.S1.frozen", r"\nS1:" + SKIP + r"  frozen_a_control" + _GEN, "S"),
       ("3b.S3.ap", r"\nS3:" + SKIP + r"  AP\s+" + V + " " + CI95 + " " + KN + r" >0\s+p " + P, "S"),
       ("3b.S3.fgt", r"\nS3:" + SKIP + r"  FGT\s+" + V + " " + CI95 + " " + KN + r" >0\s+p " + P, "S")]
for _k, _lab in (("lrcE_V", "lrc_exact - vanilla"), ("E_lrc", "exact - lrc"), ("E_V", "exact - vanilla"),
                 ("lrcF_V", "lrc_frozen_a_control - vanilla"), ("F_lrc", "frozen_a_control - lrc"),
                 ("F_V", "frozen_a_control - vanilla")):
    _3b.append((f"3b.S2.{_k}", r"\n  " + re.escape(_lab) + r"\s+" + V + " " + CI95 + " " + KN + r" <0\s+p " + P, "S"))
for _k, _arm in (("vanilla", "vanilla"), ("exact", "exact"), ("frozen", "frozen_a_control"),
                 ("lrc_exact", "lrc_exact"), ("lrc_lorafa", "lrc_lorafa")):
    _3b.append((f"3b.mean.{_k}.ap", r"MEDIAS POR BRACO" + SKIP + r"  " + _arm + r"\s+AP " + V, "c"))
    _3b.append((f"3b.mean.{_k}.fgt", r"MEDIAS POR BRACO" + SKIP + r"  " + _arm + r"\s+AP \S+\s+Fgt " + V, "c"))
fam("3b", f"{L}/dh-qwen-f14/results/3b_confirm/analysis_preregistered.txt", _3b)

# ---------------------------------------------------------------- 3c (Qwen-LoRA-Gen, selection M - R(fixed))
_3c = [("3c.MR", r"PRIMARIO:[^\n]*\n  " + V + r" \(sd \S+\) " + CI95 + " " + KN + r" >0\s+p " + P, "C")]
for _k, _lab in (("S1", "S1 forma: random_fixed - lrc_exact"), ("S2", "S2 random_fixed - frozen_a (E nao pareado)"),
                 ("S3", "S3 exact - frozen_a (repete o S3 do 3b)"),
                 ("S4.fgt.MR", "S4 Fgt exact - random_fixed (neg favorece exact)"),
                 ("S4.fgt.R_lrc", "S4 Fgt random_fixed - lrc_exact"), ("S4.fgt.R_F", "S4 Fgt random_fixed - frozen_a")):
    _3c.append((f"3c.{_k}", r"\n  " + re.escape(_lab) + r"\s+(?:AP|Fgt)\s+" + V + r" \(sd \S+\) " + CI95 + " " + KN
                + r" >0\s+p " + P, "S"))
_3c.append(("3c.overlap", r"S5 sobreposicao media [^\n]*: " + V, "S"))
for _arm in ("vanilla", "lrc_exact", "lrc_lorafa", "frozen_a", "random_fixed", "exact"):
    _3c.append((f"3c.mean.{_arm}.ap", r"MEDIAS \(AP / Fgt" + SKIP + r"  " + _arm + r"\s+AP " + V, "c"))
    _3c.append((f"3c.mean.{_arm}.fgt", r"MEDIAS \(AP / Fgt" + SKIP + r"  " + _arm + r"\s+AP \S+\s+Fgt " + V, "c"))
fam("3c", f"{L}/dh-qwen-f14/results/3c_random_fixed/analysis_preregistered.txt", _3c)

# ---------------------------------------------------------------- PEN2 (penalty pass 2, MAS vs lr control, SGD MLP)
_pen2 = [("pen2.ML.fgt", r"`mas " + MINUS + r" lr_control` \*\*não\*\*[^\n]*?\| " + V + r", \**" + KSPLIT
          + r"\**, `p = " + P, "C"),
         ("pen2.LV.fgt", r"`lr_control " + MINUS + r" vanilla` reduz esquecimento[^\n]*?\| " + V + r", `p = " + P, "S")]
for _arm, _lab in (("V", "`vanilla`"), ("M", "`mas`"), ("L", "`lr_control`")):
    _pen2.append((f"pen2.fgt.{_arm}", md_row(_lab, 4, 0), "c"))
    _pen2.append((f"pen2.acc.{_arm}", md_row(_lab, 4, 2), "c"))
fam("PEN2", f"{L}/dh-qwen-f14/docs/results/penalty_pass2_results.md", _pen2)

# ---------------------------------------------------------------- L3 (lambda sweep: MAS at 30x, update-norm contrast)
fam("L3", f"{L}/dh-paper/docs/results/lambda_sweep_results.md", [
    ("l3.control_contrast_pct", r"\| contraste do controle \| [^|\n]* \| \*\*" + V + r"%\*\* \|", "c"),
])

# ---------------------------------------------------------------- RD (replay selector vs reference, Split-CIFAR-100; FAA fractions)
_rd: list[tuple[str, str, str]] = []
for _lk, _lab in (("derpp", "derpp"), ("replay", "replay"), ("mderpp", "slowheat+derpp"), ("mreplay", "slowheat+replay")):
    for _sel in ("loss", "representative"):
        _rd.append((f"rd.{_lk}.{_sel}", r"\n\| " + re.escape(_lab) + r" \| `" + _sel + r"` \| \**" + V
                    + r"\** \| (?:" + CI + r"|\u2014) \| " + KSPLIT + r" \| " + P + r" \|", "E"))
fam("RD", f"{L}/dh-paper/docs/results/replay_selector_results.md", _rd)

# R-D pre-registered primary (masked_derpp - derpp FAA per selector): mean from the sweep report; the sign
# counts and the exact sign / Holm p-values are not persisted there (see numbers_allowlist.txt)
fam("RDP", f"{L}/dual-heater-mlp/results/replay_selector_confirmation/sweep_report.json", [
    (f"rdp.MD.{_sel}", r'"slowheat_vs_derpp": \{' + SKIP + r'\s+"' + _sel + r'": \{' + SKIP
     + r'\s+"final_average_accuracy": \{' + SKIP + r'\s+"mean": ' + V, "C") for _sel in ("loss", "representative")])

# R-D 50-seed re-analysis (masked_derpp - derpp FAA, Split-CIFAR-100)
fam("RD50", f"{L}/dh-paper/docs/results/replay_selection_50seed_analysis.md", [
    (f"rd50.MD.{_sel}", r"\n\| `" + _sel + r"` \| \**" + V + r"\** \| " + KSPLIT + r" \| " + P + r" \|", "E")
    for _sel in ("first", "loss", "representative")])

# ---------------------------------------------------------------- P1 (mask-timing pilot, Qwen-FT hard, exploratory)
_P1_TAIL = r"\s+" + V + r" pp \[\s*" + LO + r";\s+" + HI + r"\] a favor " + KN + r" p " + P
_p1: list[tuple[str, str, str]] = []
for _k, _lab, _ep in (("freeze1.faa", "hard_freeze1_b0.75 - hard", "FAA"),
                      ("freeze1.ret", "hard_freeze1_b0.75 - hard", "retenção T1 (secundário)"),
                      ("freeze3.faa", "hard_freeze3_b0.75 - hard", "FAA"),
                      ("freeze3.ret", "hard_freeze3_b0.75 - hard", "retenção T1 (secundário)"),
                      ("warmup.faa", "hard_warmup20_b0.75 - hard", "FAA"),
                      ("warmup.acq", "hard_warmup20_b0.75 - hard", "aquisição (guarda)"),
                      ("warmup_ctrl.faa", "reduced_lr_warmup20 - reduced_lr", "FAA"),
                      ("did.faa", "DiD FAA (warmup ajuda mais a máscara que o controle)", ""),
                      ("ref.faa", "hard - reduced_lr", "FAA"),
                      ("ref.ret", "hard - reduced_lr", "retenção T1")):
    _p1.append((f"p1.{_k}", r"\n  " + re.escape(_lab) + (r"\s+" + re.escape(_ep) if _ep else "") + _P1_TAIL, "E"))
fam("P1", f"{L}/dh-paper/docs/results/pilot_mask_timing_results.md", _p1)

# ---------------------------------------------------------------- COMP (compendium: hard vs soft CIFAR-100 MLP; LoRA rank E)
_HS_FAA = r"\n\| \*\*split_cifar100_mlp\*\* \| Hard vs Soft \| "
_HS_FGT = r"\n\| split_cifar100_mlp \| Hard vs Soft \| "
_HS_TAIL = r" pp\** \| " + KSPLIT + r" \| \**" + P + r"\**\s*\|"
fam("COMP", f"{L}/dh-paper/docs/results/compendium_accuracy_forgetting.md", [
    ("hs.c100.faa", _HS_FAA + NUM + r" \| " + NUM + r" \| \**" + V + _HS_TAIL, "E"),
    ("hs.c100.faa.hard", _HS_FAA + V + r" \| " + NUM + r" \|", "E"),
    ("hs.c100.faa.soft", _HS_FAA + NUM + r" \| " + V + r" \|", "E"),
    ("hs.c100.fgt", _HS_FGT + NUM + r" \| " + NUM + r" \| \**" + V + _HS_TAIL, "E"),
    ("rank.slice.E_unmatched", r"`slice`\s*\n>\s*sem pareamento aparece em 2º lugar com `E = " + V + "`", "E"),
])

# ---------------------------------------------------------------- CHURN (hard-set churn in Qwen, seed 900, exploratory)
fam("CHURN", f"{L}/dh-qwen-f14/results/explore_hard_churn/seed900_churn.json", [
    *[(f"churn.kept.b{_b}", r'"boundary": ' + str(_b) + "," + SKIP + r'\s+"consecutive_kept_mean": ' + V, "E")
      for _b in range(1, 9)],
    ("churn.vs_first.final", r'(?s).*"vs_first_kept_mean": ' + V, "E"),
])

# ---------------------------------------------------------------- C120 (post hoc trigger of F14, Qwen-FT hard)
fam("C120", f"{L}/dh-paper/docs/results/confirmatory_qwen_hard_results.md", [
    ("c120.MU.ret", r"deu hard_b0\.75 - reduced_lr = " + V + r" pp\nde retenção \[" + LO + "; " + HI + r"\], " + KN, "E"),
])


# ---------------------------------------------------------------- exploratory trail (Appendix F) and robustness (Appendix G)
# Every entry here is tag E: these runs were not pre-registered as a family and no
# body claim rests on them. Sources are the exploratory analysis files and the
# declared run-queue/follow-up documents (Appendix F/G cite them in the .tex).
_ET = f"{L}/dual-heat-direcoes"

# F1 (LM-410M FFN, soft 30, 610 steps, 3 seeds): the long-protocol gain.
fam("F1", f"{_ET}/2x2/ncp_ffn_soft_long.txt", [
    ("f1.mp.mean", r"MiniPile: média " + V + r", sd \S+, (?P<k>3)/(?P<n>3) a favor", "E"),
])

# 2x2 LM-410M FFN: hard mask (6 seeds) and soft 30 (short protocol, 6 seeds).
fam("X2X2", f"{_ET}/2x2/ncp_ffn_hard_6seeds.txt", [
    ("x2x2.hard.mp", r"MP \[[^\]]*\] mean " + V + r" sd", "E"),
])
fam("X2X2S30", f"{_ET}/2x2/ncp_ffn_random_s30.txt", [
    ("x2x2s30.mp", r"da linha 32 \(" + V + r"\)", "E"),
])

# F5 (BERT CLINC150, 4 new domain pairs, 10 seeds each).
_F5_PAIRS = ["auto_and_commute -> travel", "kitchen_and_dining -> home", "small_talk -> meta", "utility -> work"]
_f5: list[tuple[str, str, str]] = []
for _p in _F5_PAIRS:
    _b = re.escape(_p) + SKIP
    _f5.append((f"f5.ret.{_p}", _b + r"  SH - uniforme task1_retention\s+" + V + r" pp \[" + LO + r"; " + HI
                + r"\]  a favor " + KN + r"  p sinal " + P, "E"))
    _f5.append((f"f5.faa.{_p}", _b + r"  SH - uniforme final_average_accuracy\s+" + V + r" pp \[" + LO + r"; " + HI
                + r"\]  a favor " + KN + r"  p sinal " + P, "E"))
fam("F5", f"{_ET}/followups/F5_bert_domain_pairs.txt", _f5)

# F6 (LM-410M FFN, random arm, soft 3, 6 seeds).
fam("F6", f"{_ET}/2x2/ncp_ffn_random_b3.txt", [
    ("f6.MR", r"SlowHeat - aleatório, MiniPile: média " + V + r", sd \S+, (?P<k>\d+)/(?P<n>\d+) a favor", "E"),
    ("f6.RU", r"Aleatório - uniforme, MiniPile: média " + V + r", sd \S+, (?P<k>\d+)/(?P<n>\d+)", "E"),
])

# F9 (LM-410M FFN, budget 0.25, soft 3, 6 seeds): mixed by the declared rule.
fam("F9", f"{_ET}/followups/F9_ncp_ffn_p025_b3.txt", [
    ("f9.MU", r"slowheat - uniform: n=(?P<n>\d+)\s+MiniPile media " + V + r" sd \S+ \[[^\]]*\] a favor (?P<k>\d+)/\d+", "E"),
    ("f9.MR", r"slowheat - random: n=(?P<n>\d+)\s+MiniPile media " + V + r" sd \S+ \[[^\]]*\] a favor 6/6 <=-0.0005 (?P<k>\d+)", "E"),
    ("f9.RU", r"random - uniform: n=(?P<n>\d+)\s+MiniPile media " + V + r" sd \S+ \[[^\]]*\] a favor (?P<k>\d+)/\d+", "E"),
])

# F10 (Split-MNIST ER-ACE, paired uniform control, 20 seeds).
fam("F10", f"{_ET}/followups/F10_er_ace_uniform.txt", [
    ("f10.MU", r"SlowHeat\+ER-ACE - ER-ACE\+uniforme \(PRIMARIO\): " + V + r" pp, IC95 \[" + LO + r"; " + HI
     + r"\], sd \S+, a favor " + KN + r", p sinal " + P, "E"),
])

# F8 original Permuted-MNIST hard-vs-vanilla gap (quoted in the F8 note as "+16,99").
fam("F8ORIG", f"{_ET}/followups/F7_F8_uniform_baselines_permuted.txt", [
    ("f8.original", r"hard - vanilla \(original: " + V + r"\):", "E"),
])

# Q1 per-arm sd with 3 seeds (why the old run could not see an effect of F6's size).
fam("Q1", f"{L}/ncp/results/q1_summary.md", [
    ("q1.sd.a2", r"v3 a2 slowheat ffn \| \d+ \| \S+ \| \S+ \+-\s*" + V, "E"),
    ("q1.sd.a3", r"v3 a3 random ffn \| \d+ \| \S+ \| \S+ \+-\s*" + V, "E"),
])

# G (BERT exploratory curves): M - U by mask strength/order, the frontier gaps, and
# the hard-curve arm means the "+7.00 pp" order-2 term is derived from.
_GA_CI = r"\[" + LO + r"," + HI + r"\]"
_ga: list[tuple[str, str, str]] = []
for _tag, _mag, _uni in (("soft3", "slowheat_magnitude_soft_b3", "slowheat_uniform_soft_b3"),
                         ("soft30", "slowheat_magnitude_soft_b30", "slowheat_uniform_soft_b30"),
                         ("hard", "slowheat_magnitude_hard", "slowheat_uniform_hard")):
    _hdr = _mag + " - " + _uni + " (pareado por seed; media pp [IC95], seeds a favor, p sinal)"
    for _bud in ("0.1", "0.25", "0.5", "0.75"):
        _ga.append((f"ga.{_tag}.ret.b{_bud}",
                    re.escape(_hdr) + SKIP + r"  b=" + re.escape(_bud) + r": task " + V + r" " + _GA_CI, "E"))
        _ga.append((f"ga.{_tag}.faa.b{_bud}",
                    re.escape(_hdr) + SKIP + r"  b=" + re.escape(_bud) + r": [^\n]*\| fina " + V + r" " + _GA_CI, "E"))
    for _bud in ("0.25", "0.5", "0.75"):
        _ga.append((f"ga.{_tag}.gap.b{_bud}",
                    r"fronteira " + re.escape(_mag) + r" vs curva de " + re.escape(_uni) + r"[^\n]*\n" + SKIP
                    + r"  b=" + re.escape(_bud) + r": [^\n]*gap=" + V + r" pp", "E"))
for _arm, _lab in (("M", "slowheat_magnitude_hard"), ("R", "slowheat_random_hard")):
    _ga.append((f"ga.hard.b0.1.{_arm}.ret", r"\n  0\.1  " + re.escape(_lab) + r"\s+" + V + r"\s+\S+\s+\S+\s+n=", "E"))
fam("GA", f"{_ET}/2x2/analyze_2x2_out.txt", _ga)


# ---------------------------------------------------------------- SW1 (MLP-S / MLP-P budget x beta sweep, exploratory)
# The budget x beta sweep of the four-arm MLP decomposition: four Split-MNIST baselines
# (MLP-S) over budget p in {0.1, 0.25, 0.5, 0.75} x soft-mask strength beta in {3, 30},
# and the Permuted-MNIST hard host (MLP-P, no beta) over the same budgets; ten new seeds
# per cell. Every entry is tag E. Source: the generated analysis.txt of the sweep, where
# the paired FAA differences and their intervals are recomputed from the result files.
_SW1 = f"{L}/dh-sweep-mlp/results/sw1_budget_sweep/analysis.txt"
_SW1_HOST = {"MLP-S replay": "replay", "MLP-S derpp": "derpp", "MLP-S replay_calibrated": "replay_calibrated",
             "MLP-S er_ace": "er_ace", "MLP-P hard": "mlpp"}
_SW1_LABEL = {v: k for k, v in _SW1_HOST.items()}
_SW1_TERMS = (("U-B", "UB"), ("R-U", "RU"), ("M-R", "MR"), ("M-U", "MU"), ("M-B", "MB"))


def _sw1_entries() -> list[tuple[str, str, str]]:
    """(key, regex, tag) for every cell of the SW1 sweep, read from its generated analysis.txt.

    A cell is the pair of header lines that carry one (host, beta, budget); the five contrast
    lines, the selection share (only when the source reports a number, not "n/a") and the
    realised plasticity E of M, U and R follow it. The regex re-reads each field so extract()
    reports a missing key if the source ever changes.
    """
    cells: dict[tuple[str, str, str], list[str]] = {}
    host = key = None
    for line in Path(_SW1).read_text(encoding="utf-8").splitlines():
        if line.startswith("== "):
            host = _SW1_HOST.get(line[3:].strip())
            continue
        if host is None:
            continue
        m = re.match(r"\s+beta\s+(\S+) p (\S+)\s+n=", line)
        if m:
            key = (host, m.group(1), m.group(2))
            cells[key] = []
        elif key is not None:
            cells[key].append(line)
    out: list[tuple[str, str, str]] = []
    for (h, b, p), lines in cells.items():
        head = (re.escape("== " + _SW1_LABEL[h]) + "\n" + SKIP
                + re.escape(f"  beta {b:>2} p {p}") + r"\s+n=\d+ FAA[^\n]*\n" + SKIP)
        for tl, tk in _SW1_TERMS:
            out.append((f"sw1.{h}.b{b}.p{p}.{tk}",
                        head + r"      " + re.escape(tl) + r"\s+" + V + r" \[" + LO + r";" + HI + r"\] " + K + "/" + NN,
                        "E"))
        if not any(re.search(r"share\s+n/a", ln) for ln in lines):
            out.append((f"sw1.{h}.b{b}.p{p}.share", head + r"      share " + V + r"\s+E M/U/R", "E"))
        for i, nm in enumerate(("EM", "EU", "ER")):
            out.append((f"sw1.{h}.b{b}.p{p}.{nm}",
                        head + r"      share [^\n]*E M/U/R " + r"/".join([V if j == i else NUM for j in range(3)]),
                        "E"))
    return out


fam("SW1", _SW1, _sw1_entries())


# ------------------------------------------- HM (importance factor at LoRA consolidation)
def _hm_contrast(label: str) -> str:
    return (re.escape(label) + r": (?:media )?" + V + r" (?:IC95 t )?" + CI + r" a favor " + KN
            + r" p " + P + r"(?: p_Holm " + PH + r")?")


fam("HM", f"{L}/dh-paper/results/heat_merge/analysis_preregistered.txt", [
    ("hm.uniform.fgt", _hm_contrast("P1 merge_heat - merge_uniform [average_forgetting]"), "C"),
    ("hm.random.fgt", _hm_contrast("P2 merge_heat - merge_random [average_forgetting]"), "C"),
    ("hm.exact.faa", _hm_contrast("P3 merge_heat - exact [final_average_accuracy]"), "C"),
    ("hm.exact.fgt", _hm_contrast("merge_heat - exact [average_forgetting]"), "c"),
])
fam("HMA1", f"{L}/dh-paper/results/heat_merge_a1/analysis_preregistered.txt", [
    ("hma1.lorafa.faa", _hm_contrast("Q1 merge_heat - frozen_a_control [final_average_accuracy]"), "C"),
    ("hma1.lorafa.fgt", _hm_contrast("Q2 merge_heat - frozen_a_control [average_forgetting]"), "C"),
    ("hma1.magnitude.fgt", _hm_contrast("Q3 merge_heat - merge_magnitude [average_forgetting]"), "C"),
])


# ---------------------------------------------------------------- extraction
def _num(s: str | None) -> float | None:
    if s is None:
        return None
    return float(s.replace("\u2212", "-").replace(",", "."))


def _entry(m: re.Match, tag: str, path: str) -> dict:
    gd = m.groupdict()
    k = int(gd["k"]) if gd.get("k") is not None else None
    n = int(gd["n"]) if gd.get("n") is not None else None
    if gd.get("k2") is not None:
        n = k + int(gd["k2"])
    return {"value": _num(gd["value"]), "lo": _num(gd.get("lo")), "hi": _num(gd.get("hi")),
            "k": k, "n": n, "p": _num(gd.get("p")), "p_holm": _num(gd.get("p_holm")),
            "tag": tag, "source": path}


def extract(only=None):
    out, missing = {}, []
    for name, (path, pats) in FAMILIES.items():
        if only and name not in only:
            continue
        try:
            text = Path(path).read_text(encoding="utf-8")
        except OSError as exc:
            missing.append(f"{name}: cannot read {path} ({exc})")
            continue
        for key, pat, tag in pats:
            if key in out:
                raise KeyError(f"duplicate key {key}")
            m = re.search(pat, text)
            if not m:
                missing.append(f"{name}:{key}")
                continue
            out[key] = _entry(m, tag, path)
    return out, missing


def render(data: dict) -> str:
    return json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: list[str]) -> int:
    data, missing = extract()
    if missing:
        print("MISSING: " + ", ".join(missing), file=sys.stderr)
        return 2
    text = render(data)
    if "--check" in argv:
        same = OUT.exists() and OUT.read_text(encoding="utf-8") == text
        print(f"numbers.json: {len(data)} entries, {'up to date' if same else 'DIFFERS'}")
        return 0 if same else 1
    OUT.write_text(text, encoding="utf-8")
    print(f"numbers.json: {len(data)} entries, {len(FAMILIES)} families")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
