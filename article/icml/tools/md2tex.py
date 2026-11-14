#!/usr/bin/env python3
"""Hand-rolled markdown -> LaTeX port for the ICML draft (no pandoc).

Usage: python3 md2tex.py <manuscript_dir> <latex_dir>
Writes sections/*.tex and appendix/{A_registry,B_protocols}.tex.
Markup only: prose is not rewritten, except the anonymization substitutions
listed in ANON (double-blind review).
"""
import re
import sys
from pathlib import Path

PH = []  # placeholders


def ph(s):
    PH.append(s)
    return f"\x00{len(PH) - 1}\x00"


def restore(s):
    while "\x00" in s:
        s = re.sub(r"\x00(\d+)\x00", lambda m: PH[int(m.group(1))], s)
    return s


# ---------------------------------------------------------------- anonymization
ANON = [
    ("the Lab (/mnt/B-SSD/fachel/...) unless they start with ~/ (laptop)",
     "the experiment repositories unless they start with notes/ (research notes)"),
    ("~/Desktop/dual-heat-direcoes/", "notes/"),
    ("dual-heater-mlp", "mlp-repo"),
    ("Fachel's decision", "the authors' decision"),
    (" by Venus", ""),
]


def anonymize(t):
    for a, b in ANON:
        t = t.replace(a, b)
    t = re.sub(r"\bSH\b", "M", t)
    t = t.replace("SlowHeat", "\x01METHOD\x01")
    t = re.sub(r"slowheat", "masked", t, flags=re.I)
    return t


# ---------------------------------------------------------------- citations
CITE_RULES = [
    ("Biderman", "biderman2024lora"), ("2308.03303", "zhang2023lorafa"),
    ("LoRA-FA", "zhang2023lorafa"), ("ConceptLM", "conceptlm"), ("SAPT", "sapt"),
    ("2608.11758", "aware"), ("Hsu", "hsu2018reevaluating"),
    ("Xu and Zhang", "xu2024random"), ("Mirzadeh", "mirzadeh2020regimes"),
    ("Dohare", "dohare2024loss"), ("Elsayed", "elsayed2024upgd"),
    ("2610.12744", "gradattr_random_b"), ("2503.02659", "lora_null"),
    ("pre-registration workshop", "prereg_workshop"),
]


def cite_sub(text):
    def rep(m):
        body = m.group(1).strip()
        if body:
            for k, key in CITE_RULES:
                if k in body:
                    return ph(r"\citep{" + key + "}")
            raise SystemExit("unmapped CITE: " + body)
        before = text[max(0, m.start() - 60):m.start()]
        if "Piggyback" in before:
            return ph(r"\citep{packnet,hat,piggyback}")
        if "InfLoRA" in before:
            return ph(r"\citep{olora,inflora}")
        raise SystemExit("unmapped bare CITE near: " + before)
    return re.sub(r"\[CITE([^\]]*)\]", rep, text)


# ---------------------------------------------------------------- inline math
MATH = [
    ("abs(z * dL/dz) - abs(z)", r"$|z\,\partial L/\partial z| - |z|$"),
    ("|z_i * dL/dz_i|", r"$|z_i\,\partial L/\partial z_i|$"),
    ("|z * dL/dz|", r"$|z\,\partial L/\partial z|$"),
    ("|E_rf - E_exact|", r"$|E_{\mathrm{rf}} - E_{\mathrm{exact}}|$"),
    ("|E_M - E_cal|", r"$|E_M - E_{\mathrm{cal}}|$"),
    ("m_t / sqrt(v_t)", r"$m_t/\sqrt{v_t}$"),
    ("m_i in [0, 1]", r"$m_i \in [0,1]$"),
    ("h in [0, 1]", r"$h \in [0,1]$"),
    ("W_l[i, j]", r"$W_l[i,j]$"),
    ("(E* = 0.75)", r"($E^* = 0.75$)"),
    ("|z|", r"$|z|$"),
]
MATH_RE = [
    (r"\bu_norm\b", r"$u_{\mathrm{norm}}$"), (r"\bE_sup\b", r"$E_{\mathrm{sup}}$"),
    (r"\bE_bind\b", r"$E_{\mathrm{bind}}$"), (r"\bp_Holm\b", r"$p_{\mathrm{Holm}}$"),
    (r"\bE_cal\b", r"$E_{\mathrm{cal}}$"), (r"\bz_i\b", r"$z_i$"), (r"\bm_i\b", r"$m_i$"),
    (r"\bc\^2\b", r"$c^2$"),
]


def tt(s):
    s = s.replace("\\", r"\textbackslash{}")
    for a, b in (("{", r"\{"), ("}", r"\}"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"),
                 ("$", r"\$"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        s = s.replace(a, b)
    s = s.replace("_", r"\_\allowbreak{}").replace("/", r"/\allowbreak{}")
    return r"\texttt{" + s + "}"


ID_RE = re.compile(r"(?<![\w\\$])([A-Za-z0-9.\-/{},]*[A-Za-z0-9.}]_[A-Za-z0-9_.\-/{},]*[A-Za-z0-9}])")


def inline(s):
    s = s.replace("\x01METHOD\x01", ph(r"\method{}"))
    s = re.sub(r"`([^`]+)`", lambda m: ph(tt(m.group(1))), s)
    s = cite_sub(s)
    # TODO / editorial notes -> visible red \todo{}
    s = re.sub(r'(?<!")\[TODO:?\s*((?:[^\[\]]|\x00\d+\x00)*)\]',
               lambda m: ph(r"\todo{" + inline(m.group(1)) + "}"), s)
    s = re.sub(r"\[((?:Short; may move|Body budget|Per-setting criterion)[^\]]*)\]",
               lambda m: ph(r"\todo{" + inline(m.group(1)) + "}"), s)
    for a, b in MATH:
        s = s.replace(a, ph(b))
    for a, b in MATH_RE:
        s = re.sub(a, lambda m, b=b: ph(b), s)
    s = ID_RE.sub(lambda m: ph(tt(m.group(1))), s)
    # escapes
    s = s.replace("\\", r"\textbackslash{}")
    for a, b in (("{", r"\{"), ("}", r"\}"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"),
                 ("$", r"\$"), ("_", r"\_"), ("^", r"\^{}")):
        s = s.replace(a, b)
    s = s.replace("<=", ph(r"$\le$")).replace(">=", ph(r"$\ge$"))
    s = s.replace("->", ph(r"$\to$")).replace("+-", ph(r"$\pm$"))
    s = s.replace("~", ph(r"$\sim$")).replace("·", ph(r"$\cdot$"))
    s = s.replace("<", ph(r"$<$")).replace(">", ph(r"$>$"))
    s = re.sub(r'"([^"]*)"', r"``\1''", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)([^*]+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", s)
    s = re.sub(r"\bSections? (\d+(?:\.\d+)?)", r"Section~\\ref{sec:\1}", s)
    s = re.sub(r"\bTable 1\b(?!:)", r"Table~\\ref{tab:1}", s)
    s = re.sub(r"\bAppendix ([AB])\b", r"Appendix~\\ref{app:\1}", s)
    return s


# ---------------------------------------------------------------- equations
EQ = {
    "M - V = (U - V)  +  (R - U)  +  (M - R)":
        r"""\begin{equation*}
M - V = \underbrace{(U - V)}_{\text{plasticity}} + \underbrace{(R - U)}_{\text{shape}} + \underbrace{(M - R)}_{\text{selection}}
\end{equation*}""",
    "M - V  =  (U - V)  +  (R - U)  +  (M - R)":
        r"""\begin{equation}
M - V = \underbrace{(U - V)}_{\text{plasticity}} + \underbrace{(R - U)}_{\text{shape}} + \underbrace{(M - R)}_{\text{selection}}
\label{eq:decomp}
\end{equation}""",
    "magnitude:   u_i = sum_samples |z_i|":
        r"""\begin{align*}
\text{magnitude:}\quad & u_i = \textstyle\sum_{\text{samples}} |z_i| \\
\text{functional:}\quad & u_i = \textstyle\sum_{\text{samples}} |z_i\,\partial L/\partial z_i| \\
& u_{\mathrm{norm},i} = u_i / (\operatorname{mean}_j u_j + \epsilon)
\end{align*}""",
    "protected_count <= floor((1 - p) * unit_count)":
        r"""\begin{equation*}
\mathrm{protected\_count} \le \lfloor (1 - p) \cdot \mathrm{unit\_count} \rfloor
\end{equation*}""",
    "hard:  m_i = 0 for protected units, 1 otherwise":
        r"""\begin{align*}
\text{hard:}\quad & m_i = 0 \text{ for protected units, } 1 \text{ otherwise} \\
\text{soft:}\quad & m_i = 1 / (1 + \beta h_i)
\end{align*}""",
    "M_l[i, j] = min(m_l[i], m_{l-1}[j]),":
        r"""\begin{equation*}
M_l[i, j] = \min(m_l[i], m_{l-1}[j]),
\end{equation*}""",
    "theta_new = theta_old + M * (theta_native - theta_old)":
        r"""\begin{equation*}
\theta_{\mathrm{new}} = \theta_{\mathrm{old}} + M \odot (\theta_{\mathrm{native}} - \theta_{\mathrm{old}})
\end{equation*}""",
    "E_sup = (1 / |S|) * sum_{theta in S} M_theta":
        r"""\begin{equation*}
E_{\mathrm{sup}} = \frac{1}{|S|} \sum_{\theta \in S} M_\theta
\end{equation*}""",
    "E = || Delta_method || / || Delta_vanilla ||,":
        r"""\begin{equation*}
E = \lVert \Delta_{\mathrm{method}} \rVert / \lVert \Delta_{\mathrm{vanilla}} \rVert,
\end{equation*}""",
}

# ---------------------------------------------------------------- tables
TABLE_SPEC = {}  # (file, index) -> dict(kind, caption, label)


def md_rows(lines):
    rows = []
    for ln in lines:
        if re.match(r"^\|\s*:?-{3,}", ln):
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        rows.append(cells)
    return rows


def table_tex(lines, spec):
    rows = md_rows(lines)
    head, body = rows[0], rows[1:]
    n = len(head)
    kind = spec.get("kind", "wide")
    cap = spec.get("caption")
    lab = spec.get("label")
    capline = ""
    if cap:
        capline = r"\caption{" + cap + "}" + (r"\label{" + lab + "}" if lab else "") + "\n"
    if kind == "input":
        return ("\\begin{table*}[t]\n" + capline + "\\centering\\footnotesize\n"
                "\\resizebox{\\textwidth}{!}{\\input{" + spec["file"] + "}}\n\\end{table*}\n")
    fmt = lambda r: " & ".join(inline(c) for c in r) + r" \\"
    if kind == "narrow":
        colspec = "l" + "r" * (n - 1)
        return ("\\begin{table}[t]\n" + capline + "\\centering\\small\n\\resizebox{\\columnwidth}{!}{\\begin{tabular}{" + colspec + "}\n\\toprule\n"
                + fmt(head) + "\n\\midrule\n" + "\n".join(fmt(r) for r in body)
                + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    if kind == "long":
        widths = spec["widths"]
        colspec = "".join(r">{\raggedright\arraybackslash}p{" + f"{w}" + r"\linewidth}" for w in widths)
        return ("{\\scriptsize\\setlength{\\tabcolsep}{3pt}\n\\begin{longtable}{" + colspec + "}\n\\toprule\n"
                + fmt(head) + "\n\\midrule\n\\endhead\n" + "\n".join(fmt(r) for r in body)
                + "\n\\bottomrule\n\\end{longtable}}\n")
    # wide: table* + tabularx
    xs = spec.get("cols") or ("X" * n)
    colspec = "".join(r">{\raggedright\arraybackslash}X" if c == "X" else c for c in xs)
    size = spec.get("size", "footnotesize")
    return ("\\begin{table*}[t]\n" + capline + "\\centering\\" + size + "\n\\begin{tabularx}{\\textwidth}{" + colspec + "}\n\\toprule\n"
            + fmt(head) + "\n\\midrule\n" + "\n".join(fmt(r) for r in body)
            + "\n\\bottomrule\n\\end{tabularx}\n\\end{table*}\n")


# ---------------------------------------------------------------- lists
LIST_RE = re.compile(r"^(\s*)([-*]|\d+\.)\s+(.*)$")


def list_tex(lines):
    items = []  # (indent, ordered, text)
    for ln in lines:
        m = LIST_RE.match(ln)
        if m:
            items.append([len(m.group(1)), m.group(2)[0].isdigit(), m.group(3)])
        else:
            items[-1][2] += " " + ln.strip()

    def build(i, ind):
        ordered = items[i][1]
        env = "enumerate" if ordered else "itemize"
        out = ["\\begin{" + env + "}"]
        while i < len(items) and items[i][0] >= ind:
            if items[i][0] > ind:
                sub, i = build(i, items[i][0])
                out.append(sub)
                continue
            out.append("\\item " + inline(items[i][2]))
            i += 1
        out.append("\\end{" + env + "}")
        return "\n".join(out), i

    tex, _ = build(0, items[0][0])
    return tex + "\n"


# ---------------------------------------------------------------- headers
def header_tex(level, text, appendix):
    m = re.match(r"^(?:Appendix ([A-Z]):\s*|([A-Z]\.\d+|\d+(?:\.\d+)?)\s+)?(.*)$", text)
    app, num, title = m.group(1), m.group(2), m.group(3)
    title_t = inline(title)
    if app:
        title_t = title_t[0].upper() + title_t[1:]
        return f"\\section{{{title_t}}}\\label{{app:{app}}}\n"
    cmd = "section" if level == 1 else "subsection" if level == 2 else "subsubsection"
    lab = ""
    if num:
        lab = f"\\label{{{'app' if appendix else 'sec'}:{num}}}"
    return f"\\{cmd}{{{title_t}}}{lab}\n"


# ---------------------------------------------------------------- driver
def is_table_start(lines, i):
    return (lines[i].startswith("|") and i + 1 < len(lines)
            and re.match(r"^\|\s*:?-{3,}", lines[i + 1]) is not None)


def convert(md, fname, appendix=False, specials=None):
    specials = specials or {}
    md = anonymize(md)
    lines = md.split("\n")
    out, i, tcount = [], 0, 0
    pending_table = None
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            i += 1
            continue
        if ln.startswith("#"):
            lvl = len(ln) - len(ln.lstrip("#"))
            out.append(header_tex(lvl, ln.lstrip("#").strip(), appendix))
            i += 1
            continue
        if is_table_start(lines, i):
            blk = []
            while i < len(lines) and lines[i].startswith("|"):
                blk.append(lines[i]); i += 1
            spec = dict(TABLE_SPEC.get((fname, tcount), {}))
            tcount += 1
            if spec.get("caption_from_next"):
                pending_table = (blk, spec, len(out))
                out.append(None)
            else:
                out.append(table_tex(blk, spec))
            continue
        if ln.startswith("    ") and not LIST_RE.match(ln):
            blk = []
            while i < len(lines) and lines[i].startswith("    "):
                blk.append(lines[i]); i += 1
            key = blk[0].strip()
            if key not in EQ:
                raise SystemExit(f"{fname}: unmapped display block: {key}")
            out.append(EQ[key] + "\n")
            continue
        if LIST_RE.match(ln):
            blk = []
            while i < len(lines) and lines[i].strip():
                blk.append(lines[i]); i += 1
            # a list may continue after a blank line if the next line is a list item / indented
            while (i + 1 < len(lines) and not lines[i].strip()
                   and (LIST_RE.match(lines[i + 1]) or lines[i + 1].startswith("  "))):
                i += 1
                while i < len(lines) and lines[i].strip():
                    blk.append(lines[i]); i += 1
            out.append(list_tex(blk))
            continue
        blk = []
        while (i < len(lines) and lines[i].strip() and not lines[i].startswith("#")
               and not is_table_start(lines, i) and not LIST_RE.match(lines[i])):
            blk.append(lines[i].strip()); i += 1
        para = " ".join(blk)
        if para.startswith("Table note:") and pending_table:
            tb, spec, pos = pending_table
            spec["caption"] = inline(para[len("Table note:"):].strip())
            out[pos] = table_tex(tb, spec)
            pending_table = None
            continue
        hit = False
        for key, repl in specials.items():
            if para.startswith(key):
                out.append(repl + "\n"); hit = True
                break
        if not hit:
            out.append(inline(para) + "\n")
    return restore("\n".join(o for o in out if o is not None))


def main(src, dst):
    src, dst = Path(src), Path(dst)
    (dst / "sections").mkdir(parents=True, exist_ok=True)
    (dst / "appendix").mkdir(parents=True, exist_ok=True)
    TABLE_SPEC.update({
        ("04_setup", 0): dict(caption="Settings.", label="tab:settings", cols="lXXXXX", size="scriptsize"),
        ("04_setup", 1): dict(caption="Families of pre-registered runs.", label="tab:families", cols="llXXX", size="scriptsize"),
        ("05_results", 0): dict(kind="input", file="tables/table1",
                                caption=r"Where the gain comes from: the three terms of Eq.~\eqref{eq:decomp} and M - U per host. Signs, tags (C, S, c, E) and intervals as defined at the start of Section~\ref{sec:5}.",
                                label="tab:1"),
        ("05_results", 1): dict(kind="narrow", caption="Five LoRA variants on Qwen-LoRA, 10 seeds (E): plasticity unmatched and matched at E = 0.85.", label="tab:rank"),
        ("05_results", 2): dict(caption_from_next=True, label="tab:penalty", cols="lXXXX"),
        ("06_case_study", 0): dict(kind="narrow", caption="Re-run matched on the full surface (protocol d9b57fc, 10 seeds).", label="tab:rerun"),
        ("07_negative_related_limits", 0): dict(caption="Negative results.", label="tab:negative", cols="XlXX"),
        ("A_registry", 0): dict(kind="long", widths=(0.17, 0.39, 0.39)),
        ("A_registry", 1): dict(kind="long", widths=(0.17, 0.39, 0.39)),
        ("A_registry", 2): dict(kind="long", widths=(0.17, 0.39, 0.39)),
    })
    fig1 = r"""\begin{figure}[t]
\centering
\IfFileExists{figures/fig1.pdf}{\includegraphics[width=\columnwidth]{figures/fig1.pdf}}{\fbox{Figure 1 pending}}
\caption{Gain over the unconstrained learner split into plasticity, shape and selection per setting, only rows whose three terms come from the same seeds; hatched = not confirmatory (C). Data in Table~\ref{tab:1}.}
\label{fig:1}
\end{figure}"""
    a = (src / "01_abstract_intro.md").read_text()
    abstract, intro = a.split("# 1 Introduction")
    abstract = re.sub(r"\[NOTE for the LaTeX version:.*?\]\s*", "", abstract, flags=re.S)
    abstract = abstract.replace("# Abstract", "").strip()
    (dst / "sections/00_abstract.tex").write_text(
        "\\begin{abstract}\n" + restore(inline(" ".join(anonymize(abstract).split()))) + "\n\\end{abstract}\n")
    (dst / "sections/01_intro.tex").write_text(convert("# 1 Introduction" + intro, "01_intro",
                                                       specials={"[TODO: Figure 1.": fig1}))
    for name, out in (("02_method", "02_method"), ("03_controls_decomposition", "03_controls"),
                      ("04_setup", "04_setup"), ("05_results", "05_results"),
                      ("06_case_study", "06_case_study"),
                      ("07_negative_related_limits", "07_negative_related_limits")):
        (dst / f"sections/{out}.tex").write_text(convert((src / f"{name}.md").read_text(), name))
    res = (dst / "sections/05_results.tex").read_text()
    m = re.search(r"\\begin\{table\*\}\[t\]\n\\caption\{Where the gain.*?\\end\{table\*\}\n", res, flags=re.S)
    (dst / "sections/05_results.tex").write_text(res.replace(m.group(0), ""))
    intro = (dst / "sections/01_intro.tex").read_text()
    (dst / "sections/01_intro.tex").write_text(intro.replace("\\label{fig:1}\n\\end{figure}\n",
        "\\label{fig:1}\n\\end{figure}\n\n% Table 1 floats from here so that it is numbered first.\n" + m.group(0), 1))
    for name in ("A_registry", "B_protocols"):
        (dst / f"appendix/{name}.tex").write_text(convert((src / f"{name}.md").read_text(), name, appendix=True))
    print("ok")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
