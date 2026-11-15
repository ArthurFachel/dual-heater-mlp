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

HEADER = ["host (endpoint)", "n", "plasticity U - V", "shape R - U", "selection M - R", "M - U (shape + selection)"]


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
# One value per cell, from the run in which the row's terms share seeds. Bold = the pre-registered
# primary comparison of that run. No run labels, seed counts or status tags in the cells: those live
# in the internal registry, not in the paper.
def ci(e: dict, d: int = 2) -> str:
    """'+1.59 [+1.11, +2.06]'"""
    return f"{f(e['value'], d)} [{f(e['lo'], d)}, {f(e['hi'], d)}]"


def mlp_s_row(r: Reg, host: str, label: str) -> list[str]:
    uv, ru, mr, mu = (r.get(f"t3c.{c}.{host}") for c in ("UB", "RU", "MR", "MU"))
    return [label, ci(uv), ci(ru), bold(ci(mr)), ci(mu)]


def mlp_p_row(r: Reg) -> list[str]:
    uv, ru, mr, mu = (r.get(f"t3c.{c}.mlpp") for c in ("UB", "RU", "MR", "MU"))
    return ["MLP-P, hard (FAA, pp)", ci(uv), ci(ru), bold(ci(mr)), ci(mu)]


def bert_hard_row(r: Reg) -> list[str]:
    # derived: U - V = mean ret(U) - mean ret(V), in pp; R - U = -(U - R)
    uv = (r.get("bh.ret.U")["value"] - r.get("bh.ret.V")["value"]) * 100
    ur = r.get("bh.UR.ret")
    mr, mu = r.get("bh.MR.ret"), r.get("bh.MU.ret")
    return ["BERT, hard (T1 retention, pp), exploratory", f(uv), f(-ur["value"]), f(mr["value"]), f(mu["value"])]


def _range(r: Reg, pat: str) -> tuple[str, str, list[dict]]:
    es = [r.get(pat.format(i)) for i in range(5)]
    vs = [e["value"] for e in es]
    return f(min(vs)), f(max(vs)), es


def bert_soft_row(r: Reg) -> list[str]:
    uv_lo, uv_hi, _ = _range(r, "t3b.UV.ret.{}")
    ru_lo, ru_hi, _ = _range(r, "t3b.RU.ret.{}")
    mr_lo, mr_hi, _ = _range(r, "t3b.MR.{}")
    mu_lo, mu_hi, _ = _range(r, "t3b.MU.ret.{}")
    return ["BERT, soft (T1 retention, pp), range over 5 domain pairs",
            f"{uv_lo} to {uv_hi}", f"{ru_lo} to {ru_hi}", bold(f"{mr_lo} to {mr_hi}"), f"{mu_lo} to {mu_hi}"]


def lm_row(r: Reg) -> list[str]:
    uv, ru, mr = r.get("t3a.UV", neg=True), r.get("t3a.RU", neg=True), r.get("t3a.MR", neg=True)
    mu = r.get("f13.MU", neg=True)
    return ["LM-410M, soft (MiniPile loss, nats)", ci(uv, 5), ci(ru, 5), bold(ci(mr, 5)), bold(ci(mu, 5))]


def qwen_ft_row(r: Reg) -> list[str]:
    uv, ru, mr, mu = (r.get(f"f18.{c}.ret") for c in ("UV", "RU", "MR", "MU"))
    return ["Qwen-FFN, hard (T1 retention, pp)", ci(uv), ci(ru), bold(ci(mr)), ci(mu)]


def qwen_lora_row(r: Reg) -> list[str]:
    # derived: U - V FAA = FAA(lr control) - FAA(vanilla), in pp
    uv = (r.get("pm.abs.L.faa")["value"] - r.get("pm.abs.V.faa")["value"]) * 100
    fl = r.get("pm.FL.faa", scale=100)
    ef = r.get("rc.EF.faa", scale=100)
    return ["Qwen-LoRA (FAA, pp)", f(uv), bold(f(fl["value"])), bold(f(ef["value"])), "--"]


def qwen_gen_row(r: Reg) -> list[str]:
    ap = 100.0  # AP fraction -> pp
    uve = r.get("3b.UV.exact", scale=ap)
    ru, mr, mu = r.get("3c.S1", scale=ap), r.get("3c.MR", scale=ap), r.get("3b.S1.exact", scale=ap)
    return ["Qwen-LoRA-Gen (AP, pp)", bold(ci(uve)), ci(ru), bold(ci(mr)), ci(mu)]


_PRIMARY_N_KEY = ["t3c.MR.derpp", "t3c.MR.replay_calibrated", "t3c.MR.replay", "t3c.MR.er_ace",
                   "t3c.MR.mlpp", "bh.MR.ret", "t3b.MR.0", "t3a.MR", "f18.MR.ret", "pm.FL.faa", "3c.MR"]


def table1_rows(r: Reg) -> list[list[str]]:
    rows = [mlp_s_row(r, "derpp", "MLP-S + DER++ (FAA, pp)"),
            mlp_s_row(r, "replay_calibrated", "MLP-S + calibrated replay"),
            mlp_s_row(r, "replay", "MLP-S + replay"),
            mlp_s_row(r, "er_ace", "MLP-S + ER-ACE"),
            mlp_p_row(r), bert_hard_row(r), bert_soft_row(r), lm_row(r), qwen_ft_row(r), qwen_lora_row(r),
            qwen_gen_row(r)]
    # the n of the row's primary contrast (the run whose seeds the three terms share)
    return [[row[0], str(r.get(key)["n"])] + row[1:] for row, key in zip(rows, _PRIMARY_N_KEY)]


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
        "% Bold = pre-registered primary comparison of the run the row comes from.",
        "% Derived cells (arithmetic on registry entries): BERT hard U - V and R - U; BERT soft ranges;",
        "% Qwen-LoRA U - V. LM row: nats negated",
        "% (positive = better); 3b/3c/PM/RC fractions x100 (pp).",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{3.4cm}>{\centering\arraybackslash}p{0.7cm}*{4}{>{\raggedright\arraybackslash}p{2.7cm}}@{}}",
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
