#!/usr/bin/env python3
"""Build the ICML tables from article/icml/numbers.json (written by scripts/icml_numbers.py).

Table 1 ("where the gain comes from", Section 5.2): one row per host, columns
plasticity U - V | shape R - U | selection M - R | M - U, with a C/S/c/E tag per
cell, reproducing Table 1 of article/icml/manuscript/05_results.md.

Every number comes from the registry. Cells marked "derived" in the row spec are
arithmetic on registry entries (A_registry.md calls these "derived"); nothing is
hard-coded.

Display conventions (the registry keeps the source's units and signs):
- LM rows: the registry stores loss differences in nats (negative = first arm
  better). The table shows "positive = better": value negated, lo/hi negated and
  swapped; k ("lower in first arm") already counts seeds where the first arm is
  better, so it is unchanged.
- AP / FAA fractions (3b, 3c, PM, RC) are multiplied by 100 to give pp.

Output: article/icml/latex/tables/table1.tex (booktabs + array packages).
Usage (repo root):
  python scripts/build_icml_tables.py            write the table(s)
  python scripts/build_icml_tables.py --check    exit 1 if a regenerated table differs from disk
  python scripts/build_icml_tables.py --compare-md   diff Table 1 against 05_results.md (report only)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

NUMBERS = Path("article/icml/numbers.json")
TABLE1 = Path("article/icml/latex/tables/table1.tex")
RESULTS_MD = Path("article/icml/manuscript/05_results.md")
ALPHA = 0.05

HEADER = ["host (endpoint)", "plasticity U - V", "shape R - U", "selection M - R", "M - U (shape + selection)"]


# ---------------------------------------------------------------- number access and formatting
class Reg:
    def __init__(self, data: dict):
        self.d = data

    def get(self, key: str, scale: float = 1.0, neg: bool = False) -> dict:
        e = dict(self.d[key])
        s = -scale if neg else scale
        for f in ("value", "lo", "hi"):
            if e[f] is not None:
                e[f] = e[f] * s
        if neg and e["lo"] is not None:
            e["lo"], e["hi"] = e["hi"], e["lo"]
        return e


def f(x: float, d: int = 2) -> str:
    out = f"{x:+.{d}f}"
    return "+" + out[1:] if out.startswith("-") and float(out) == 0 else out


def full(e: dict, d: int = 2) -> str:
    """'+1.59 [+1.11, +2.06] 19/20'"""
    return f"{f(e['value'], d)} [{f(e['lo'], d)}, {f(e['hi'], d)}] {e['k']}/{e['n']}"


def bold(s: str) -> str:
    return f"**{s}**"


def note(s: str, n: str | None) -> str:
    return f"{s} ({n})" if n else s


def refuted(e: dict) -> bool:
    return e["p"] is not None and e["p"] >= ALPHA


# ---------------------------------------------------------------- Table 1 cells (markdown-like intermediate)
def mlp_s_row(r: Reg, host: str, label: str) -> list[str]:
    uv, ru, mr = r.get(f"t3c.UB.{host}"), r.get(f"t3c.RU.{host}"), r.get(f"t3c.MR.{host}")
    mu11, mu3c = r.get(f"f11.MU.{host}"), r.get(f"t3c.MU.{host}")
    return [label, f"{full(uv)} S", f"{full(ru)} S", bold(f"{full(mr)} C"),
            note(bold(f"{full(mu11)} C"), "F11") + "; " + note(f"{f(mu3c['value'])} S", "T3c")]


def mlp_p_row(r: Reg) -> list[str]:
    uv, ru, mr, mu = (r.get(f"t3c.{c}.mlpp") for c in ("UB", "RU", "MR", "MU"))
    f8 = r.get("f8.HU")
    return ["MLP-P, hard (FAA, pp)", f"{full(uv)} S", f"{full(ru)} S", bold(f"{full(mr)} C"),
            note(f"{full(mu)} S", "T3c") + "; " + note(f"{f(f8['value'])} E", "F8")]


def bert_hard_row(r: Reg) -> list[str]:
    # derived: U - V = mean ret(U) - mean ret(V), in pp (A_registry "BERT U - V (derived)")
    uv = (r.get("bh.ret.U")["value"] - r.get("bh.ret.V")["value"]) * 100
    # derived: R - U = -(U - R); seeds favouring R = n - (seeds favouring U)
    ur = r.get("bh.UR.ret")
    mr, mu = r.get("bh.MR.ret"), r.get("bh.MU.ret")
    return ["BERT, hard (T1 retention, pp)", f"{f(uv)} E",
            f"{bold(f(-ur['value']))}, {ur['n'] - ur['k']}/{ur['n']} E",
            f"{f(mr['value'])}, {mr['k']}/{mr['n']} E", f"{f(mu['value'])}, {mu['k']}/{mu['n']} E"]


def _range(r: Reg, pat: str) -> tuple[str, str, list[dict]]:
    es = [r.get(pat.format(i)) for i in range(5)]
    vs = [e["value"] for e in es]
    return f(min(vs)), f(max(vs)), es


def _krange(es: list[dict]) -> str:
    ks = sorted({e["k"] for e in es})
    n = es[0]["n"]
    return f"{ks[0]}/{n}" if len(ks) == 1 else f"{ks[0]}-{ks[-1]}/{n}"


def _confirmed(es: list[dict]) -> str:
    # derived: number of pairs with p_Holm < alpha
    return f"{sum(e['p_holm'] < ALPHA for e in es)}/{len(es)}"


def bert_soft_row(r: Reg) -> list[str]:
    uv_lo, uv_hi, _ = _range(r, "t3b.UV.ret.{}")
    ru_lo, ru_hi, _ = _range(r, "t3b.RU.ret.{}")
    mr_lo, mr_hi, mr = _range(r, "t3b.MR.{}")
    mu_lo, mu_hi, _ = _range(r, "t3b.MU.ret.{}")
    f12_lo, f12_hi, f12 = _range(r, "f12.MU.{}")
    return ["BERT, soft (T1 retention, pp), 5 pairs",
            f"{uv_lo} to {uv_hi} S", f"{ru_lo} to {ru_hi} S",
            note(bold(f"{mr_lo} to {mr_hi}, {_krange(mr)} per pair, C ({_confirmed(mr)})"), "T3b"),
            note(f"{mu_lo} to {mu_hi} S", "T3b") + "; "
            + note(bold(f"{f12_lo} to {f12_hi}, {_krange(f12)} per pair, C ({_confirmed(f12)})"), "F12")]


def lm_row(r: Reg) -> list[str]:
    uv, ru, mr = r.get("t3a.UV", neg=True), r.get("t3a.RU", neg=True), r.get("t3a.MR", neg=True)
    f3 = r.get("f3.RU", neg=True)
    mu = r.get("f13.MU", neg=True)
    return ["LM-410M, soft (MiniPile loss, nats)",
            note(f"{full(uv, 5)} S", "T3a"),
            note(f"{full(ru, 5)} S", "T3a") + "; " + note(f"{f(f3['value'], 5)}, {f3['k']}/{f3['n']} E", "F3"),
            note(bold(f"{full(mr, 5)} C"), "T3a"),
            bold(f"{full(mu, 5)} C")]


def qwen_ft_row(r: Reg) -> list[str]:
    uv, ru, mr, mu = (r.get(f"f18.{c}.ret") for c in ("UV", "RU", "MR", "MU"))
    f15, f16, f17, f14 = r.get("f15.MRp.ret"), r.get("f16.MR.ret"), r.get("f17.MR.ret"), r.get("f14.MU.ret")

    def short_c(e, lab):
        return note(f"{f(e['value'])} C" + (", REFUTED" if refuted(e) else ""), lab)

    return ["Qwen-FT, hard (T1 retention, pp)", note(f"{full(uv)} S", "F18"), note(f"{full(ru)} S", "F18"),
            "; ".join([note(bold(f"{full(mr)} C"), "F18, fixed R"), short_c(f15, "F15, re-drawn R"),
                       short_c(f16, "F16"), short_c(f17, f"F17, {f17['n']} seeds")]),
            note(f"{full(mu)} S", "F18") + "; " + note(bold(f"{full(f14)} C"), "F14")]


def qwen_lora_row(r: Reg) -> list[str]:
    # derived: U - V FAA = FAA(lr_control) - FAA(vanilla) from PM absolutes, in pp
    uv = (r.get("pm.abs.L.faa")["value"] - r.get("pm.abs.V.faa")["value"]) * 100
    fl = r.get("pm.FL.faa", scale=100)
    fl_favour = fl["n"] - fl["k"]  # derived: source prints "0-/10+" (first count = seeds against frozen A)
    ef = r.get("rc.EF.faa", scale=100)
    return ["Qwen-LoRA (FAA, pp)", f"{f(uv)} c",
            note(bold(f"{f(fl['value'])}, {fl_favour}/{fl['n']} C"), "frozen A vs matched lr"),
            note(f"{f(ef['value'])}, {ef['k']}/{ef['n'] - ef['k']} C" + (", null" if refuted(ef) else ""),
                 "exact vs frozen A"),
            "n/a"]


def qwen_gen_row(r: Reg) -> list[str]:
    ap = 100.0  # AP fraction -> pp
    uve, uvf = r.get("3b.UV.exact", scale=ap), r.get("3b.UV.frozen", scale=ap)
    ru, mr, mu = r.get("3c.S1", scale=ap), r.get("3c.MR", scale=ap), r.get("3b.S1.exact", scale=ap)
    null = ""
    if refuted(mr):
        bound = max(abs(mr["lo"]), abs(mr["hi"]))
        null = ", null bounded within 1 pp" if bound < 1.0 else ", null"
    return ["Qwen-LoRA-Gen (AP, pp)",
            note(bold(f"{full(uve)} C"), "E of exact") + "; " + note(bold(f"{full(uvf)} C"), "E of frozen A"),
            note(f"{full(ru)} S", "random_fixed vs lr matched to exact"),
            note(bold(f"{full(mr)} C{null}"), "exact vs random_fixed"),
            note(f"{full(mu)} S", "exact vs its matched lr")]


def table1_rows(r: Reg) -> list[list[str]]:
    return [mlp_s_row(r, "derpp", "MLP-S + DER++ (FAA, pp)"),
            mlp_s_row(r, "replay_calibrated", "MLP-S + replay calibrated"),
            mlp_s_row(r, "replay", "MLP-S + replay"),
            mlp_s_row(r, "er_ace", "MLP-S + ER-ACE"),
            mlp_p_row(r), bert_hard_row(r), bert_soft_row(r), lm_row(r), qwen_ft_row(r), qwen_lora_row(r),
            qwen_gen_row(r)]


# ---------------------------------------------------------------- LaTeX rendering
_NUM_RE = re.compile(r"[+-]\d+\.\d+")


def to_tex(cell: str) -> str:
    s = cell.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    s = re.sub(r"(?<=\d)-(?=\d)", "--", s)  # 19-20/20 -> 19--20/20
    s = _NUM_RE.sub(lambda m: f"${m.group(0)}$", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\\boldmath \1}", s)
    return s


def render_table1(rows: list[list[str]]) -> str:
    out = [
        "% Table 1 (Section 5.2). GENERATED by scripts/build_icml_tables.py from article/icml/numbers.json.",
        "% Do not edit by hand: change the source analysis file, rerun scripts/icml_numbers.py, then this builder.",
        "% Tags: C confirmatory primary, S pre-registered secondary, c secondary/derived, E exploratory.",
        "% Derived cells (arithmetic on registry entries): BERT hard U - V and R - U; BERT soft ranges and",
        "% confirmed-pair counts; Qwen-LoRA U - V and the 10/10 count of the shape cell. LM row: nats negated",
        "% (positive = better); 3b/3c/PM/RC fractions x100 (pp).",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.5cm}*{4}{>{\raggedright\arraybackslash}p{3.4cm}}@{}}",
        r"\toprule",
        " & ".join(to_tex(h) for h in HEADER) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        out.append(" & ".join(to_tex(c) for c in row) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(out)


# ---------------------------------------------------------------- manuscript comparison
def md_table1(path: Path = RESULTS_MD) -> list[list[str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("| host (endpoint)"))
    rows = []
    for ln in lines[start + 2:]:
        if not ln.startswith("|"):
            break
        rows.append([c.strip() for c in ln.strip().strip("|").split(" | ")])
    return rows


def compare_md(rows: list[list[str]]) -> list[str]:
    diffs = []
    md = md_table1()
    if len(md) != len(rows):
        diffs.append(f"row count: manuscript {len(md)}, generated {len(rows)}")
    for i, (a, b) in enumerate(zip(md, rows)):
        for j, (ca, cb) in enumerate(zip(a, b)):
            if ca != cb:
                diffs.append(f"row {i + 1} ({b[0]}), col {j}:\n  manuscript: {ca}\n  generated:  {cb}")
    return diffs


# ---------------------------------------------------------------- main
def build() -> dict[Path, str]:
    reg = Reg(json.loads(NUMBERS.read_text(encoding="utf-8")))
    return {TABLE1: render_table1(table1_rows(reg))}


def main(argv: list[str]) -> int:
    outputs = build()
    if "--compare-md" in argv:
        reg = Reg(json.loads(NUMBERS.read_text(encoding="utf-8")))
        diffs = compare_md(table1_rows(reg))
        print("\n".join(diffs) if diffs else "Table 1 matches 05_results.md cell by cell")
        return 1 if diffs else 0
    if "--check" in argv:
        bad = [str(p) for p, text in outputs.items() if not p.exists() or p.read_text(encoding="utf-8") != text]
        print("tables differ from generated: " + ", ".join(bad) if bad else "tables up to date")
        return 1 if bad else 0
    for p, text in outputs.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
