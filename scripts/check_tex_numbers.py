#!/usr/bin/env python3
"""Fail if a number with a unit or a statistical role in the ICML .tex is not
derivable from article/icml/numbers.json or justified in the allowlist.

What is checked (after dropping LaTeX comments and normalising $, \\,, ~, \\%,
U+2212 and $p_{\\mathrm{Holm}}$):
  - numbers followed by a unit: pp, nat/nats, % (a nat number must come from
    an LM family; a pp or % number must not); ranges and lists that end in
    a unit ("+0.39 to +1.91 pp", "+2.94 and +2.89 pp") check every endpoint;
  - p-values: "p = x", "p < x", "p_Holm = x", "p x", "Holm x";
  - CI brackets "[a, b]" with at least one decimal number;
  - seed counts "k/n", "a-b/n" and signed splits "a+/b-".

A number passes if, at its printed precision, it equals a registry field
under one of the display conversions used by scripts/build_icml_tables.py:
  value / lo / hi : identity; negation for nat families (LM losses are shown
                    as "positive = better"); x100 for fraction families
                    (AP, FAA, retention, forgetting stored as fractions);
                    unsigned printed numbers are compared in absolute value,
                    signed ones must keep the converted sign;
  p               : p or p_holm of any entry;
  k/n             : (k, n) or (n - k, n) of any entry ("a+/b-" is k = a,
                    n = a + b; either order).
Otherwise it must appear in article/icml/numbers_allowlist.txt as
    <number as printed>  # derived: <python expression over the registry>
    <number as printed>  # setting: <file that contains the value>
The derived formulas are recomputed by tests/test_check_tex_numbers.py.
In a formula, v(key, field="value") reads the registry, R is the registry dict,
keys(glob) lists matching keys; comb, range, sum, min, max, all are available.
Allowlist tokens are global (a token passes wherever it is printed).

Known weakness: rounding to the printed precision means short tokens (integers,
one decimal) can match an unrelated registry value by coincidence.

Usage (repo root): python scripts/check_tex_numbers.py [-v]
Prints one "file:line: number (role) [nearest ...]" per miss, a count line, and
"numbers OK" when nothing is missing. Exit 1 on misses.
"""
from __future__ import annotations

import fnmatch
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

TEX_ROOT = Path("article/icml/latex")
NUMBERS = Path("article/icml/numbers.json")
ALLOWLIST = Path("article/icml/numbers_allowlist.txt")

# keys whose value/lo/hi are LM losses in nats (display negates them)
NAT_KEYS = re.compile(r"^(t3a|f13|f2|f3|f1|f6|f9|x2x2s30|x2x2|q1)\.")
# keys whose value/lo/hi are fractions (display multiplies by 100)
FRACTION_KEYS = re.compile(
    r"^(?:3b\.|3c\.|hm\.|hma1\.|pen2\.|pm\.(?!lr_scale)|rc\.(?!time)"
    r"|bh\.(?:acq1|ret|acq2|faa)\.|f11\.(?:faa|fgt)\.|f12\.(?:ret|faa)\.(?:VA|SH|UN)\."
    r"|f1[4-8]\.mean\.|t3b\.mean_ret\.|f19\.mean_|t3c\.overlap\."
    r"|rd\.|rdp\.|rd50\.|hs\.c100\.faa\.(?:hard|soft)$|rank\.|churn\.)")

NUM = r"[+\-]?\d+(?:\.\d+)?(?:e[+\-]?\d+)?"
_N = r"(?<![\w.])" + "(" + NUM + ")"  # a number not glued to a word, digit or dot
UNIT_RE = re.compile(_N + r"\s*(pp\b|nats?\b|%)")
CHAIN_RE = re.compile(_N + r"\s*(?:to|and|or|,|vs\.?|\u2013)\s*$")
# "p = x", "p < x", "p_Holm \\le x", and source-style "p x" / "Holm x" (relation optional)
P_RE = re.compile(r"(?:\bp(?:_Holm)?|\bHolm)\s*(?:=|<|>|\\leq?|\\geq?|≤)?\s*" + "(" + NUM + r")(?![\w/])")
CI_RE = re.compile(r"\[\s*(" + NUM + r")\s*,\s*(" + NUM + r")\s*\]")
SPLIT_RE = re.compile(r"(?<![\w./,])(\d+)([+\-])/(\d+)([+\-])(?![\w/])")
# k/n, k1-k2/n (en-dash range); not glued to thousands separators, paths or "2/2^10"
COUNT_RE = re.compile(r"(?<![\w./+\-,\u2013])(\d+)(?:\u2013(\d+))?/(\d+)(?![\w/.,\\]|[+\-]/)")
MAX_SEEDS = 1000  # larger "a/b" are ratios of parameter counts, not seed counts
DATE_BEFORE = re.compile(r"(?:RESOLVED|read)\s+$")  # "[RESOLVED 14/11 ...]", "(read 11/11)" are dd/mm dates


@dataclass
class Hit:
    path: Path
    line: int
    token: str
    role: str
    hint: str = ""


@dataclass
class Result:
    checked: int = 0
    registry: int = 0
    allowlisted: int = 0
    misses: list[Hit] = field(default_factory=list)


@dataclass
class AllowEntry:
    token: str
    kind: str  # "derived" | "setting"
    formula: str


# ---------------------------------------------------------------- allowlist
_ALLOW_RE = re.compile(r"^\s*(\S+)\s+#\s*(derived|setting):\s*(.+?)\s*$")


def parse_allowlist(text: str) -> list[AllowEntry]:
    out = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        m = _ALLOW_RE.match(ln)
        if not m:
            raise ValueError(f"allowlist line without '# derived:' or '# setting:': {ln!r}")
        out.append(AllowEntry(m.group(1), m.group(2), m.group(3)))
    return out


def load_allowlist(path: Path) -> dict[str, AllowEntry]:
    if not path.exists():
        return {}
    return {e.token: e for e in parse_allowlist(path.read_text(encoding="utf-8"))}


def eval_formula(formula: str, reg: dict):
    def v(key: str, fld: str = "value"):
        return reg[key][fld]

    def keys(pattern: str) -> list[str]:
        return sorted(k for k in reg if fnmatch.fnmatchcase(k, pattern))

    ns = {"v": v, "R": reg, "keys": keys, "abs": abs, "min": min, "max": max, "sum": sum, "len": len,
          "round": round, "sorted": sorted, "range": range, "all": all, "comb": math.comb, "__builtins__": {}}
    # eval is deliberate: formulas come from the versioned allowlist in this repo (trusted), builtins removed
    # eval is deliberate: formulas come from the versioned allowlist in this repo (trusted); builtins removed
    return eval(formula, ns)  # noqa: S307


def _decimals(tok: str) -> int:
    return len(tok.split(".")[1]) if "." in tok else 0


def number_matches(tok: str, x: float) -> bool:
    """tok as printed (optional sign, optional exponent) equals x at the printed precision."""
    signed = tok[0] in "+-"
    val = float(tok)
    mant, _, exp = tok.partition("e")
    tol = 0.5 * 10 ** (-_decimals(mant) + (int(exp) if exp else 0)) * (1 + 1e-9) + 1e-12
    if not signed:
        return abs(abs(x) - abs(val)) <= tol
    if abs(x - val) <= tol:
        # "+0.00" style: a value that rounds to zero may carry either sign
        return True
    return False


def derived_ok(entry: AllowEntry, reg: dict) -> bool:
    got = eval_formula(entry.formula, reg)
    if isinstance(got, str):
        return got == entry.token
    return number_matches(entry.token, float(got))


def setting_ok(entry: AllowEntry, repo_root: Path) -> bool:
    p = Path(entry.formula.split()[0])
    if not p.is_absolute():
        p = repo_root / p
    if not p.exists():
        return False
    bare = entry.token.lstrip("+")
    text = p.read_text(encoding="utf-8", errors="replace")
    return re.search(r"(?<![\d.])" + re.escape(bare) + r"(?![\d])", text) is not None


# ---------------------------------------------------------------- candidates
@dataclass
class Pools:
    values: list[tuple[float, str]]  # every value/lo/hi under its display conversions
    nats: list[tuple[float, str]]  # the subset from nat families
    pvals: list[tuple[float, str]]
    counts: dict[tuple[int, int], str]


def build_pools(reg: dict) -> Pools:
    values, pvals, counts = [], [], {}
    for key, e in reg.items():
        for f in ("value", "lo", "hi"):
            x = e.get(f)
            if x is None:
                continue
            values.append((x, f"{key}.{f}" if f != "value" else key))
            if NAT_KEYS.match(key):
                values.append((-x, f"-{key}" + (f".{f}" if f != "value" else "")))
            if FRACTION_KEYS.match(key):
                values.append((x * 100, f"100*{key}" + (f".{f}" if f != "value" else "")))
        for f in ("p", "p_holm"):
            if e.get(f) is not None:
                pvals.append((e[f], f"{key}.{f}"))
        if e.get("k") is not None and e.get("n") is not None:
            counts.setdefault((e["k"], e["n"]), key)
            counts.setdefault((e["n"] - e["k"], e["n"]), f"{key} (n-k)")
    nats = [(x, k) for x, k in values if NAT_KEYS.match(k.lstrip("-"))]
    return Pools(values, nats, pvals, counts)


def _nearest(tok: str, pool: list[tuple[float, str]]) -> str:
    try:
        val = float(tok)
    except ValueError:
        return ""
    best = sorted(pool, key=lambda t: abs(abs(t[0]) - abs(val)))[:2]
    return "nearest " + ", ".join(f"{k}={x:.6g}" for x, k in best)


# ---------------------------------------------------------------- tex scanning
_COMMENT = re.compile(r"(?<!\\)%.*$")


def normalise(line: str) -> str:
    s = _COMMENT.sub("", line)
    s = re.sub(r"\$?p_\{?\\mathrm\{Holm\}\}?\$?", "p_Holm", s)
    s = re.sub(r"\$?p_\{?\\text\{Holm\}\}?\$?", "p_Holm", s)
    s = s.replace("\\%", "%").replace("\u2212", "-").replace("$", "")
    s = re.sub(r"\\[,;:! ]|~", " ", s)
    s = re.sub(r"\\textbf\{\\boldmath\s*", "", s)
    s = re.sub(r"(?<=\d)--?(?=\d)", "\u2013", s)  # 19--20/20, 5-15%: ranges, not negative numbers
    return s


def scan_line(s: str) -> list[tuple[str, str, tuple[int, int]]]:
    """(token, role, span) for every checked number in a normalised line."""
    out: list[tuple[str, str, tuple[int, int]]] = []
    taken: list[tuple[int, int]] = []

    def add(tok, role, span):
        if any(a <= span[0] < b for a, b in taken):
            return
        taken.append(span)
        out.append((tok, role, span))

    for m in CI_RE.finditer(s):
        if "." in m.group(1) or "." in m.group(2):
            add(m.group(1), "ci", m.span(1))
            add(m.group(2), "ci", m.span(2))
    for m in P_RE.finditer(s):
        add(m.group(1), "p", m.span(1))
    for m in UNIT_RE.finditer(s):
        role = "nat" if m.group(2).startswith("nat") else "unit"
        add(m.group(1), role, m.span(1))
        end, dotted = m.start(1), "." in m.group(1)
        while True:
            c = CHAIN_RE.search(s[:end])
            # chain only numbers written like the unit number ("+0.39 to +1.91 pp", "35 to 45%"),
            # so "seeds 400-409, +1.50 pp" does not pull 409 in
            if not c or ("." in c.group(1)) != dotted:
                break
            add(c.group(1), role, c.span(1))
            end = c.start(1)
    for m in SPLIT_RE.finditer(s):
        add(m.group(0), "split", m.span())
    for m in COUNT_RE.finditer(s):
        if int(m.group(3)) > MAX_SEEDS or DATE_BEFORE.search(s[:m.start()]):
            continue
        add(m.group(0), "count", m.span())
    return sorted(out, key=lambda t: t[2])


def token_ok(tok: str, role: str, pools: Pools) -> bool:
    if role == "p":
        return any(number_matches(tok, x) for x, _ in pools.pvals)
    if role == "split":
        a, sa, b, sb = SPLIT_RE.fullmatch(tok).groups()
        n = int(a) + int(b)
        return (int(a), n) in pools.counts or (int(b), n) in pools.counts
    if role == "count":
        m = COUNT_RE.fullmatch(tok)
        k1, k2, n = m.group(1), m.group(2), int(m.group(3))
        return all((int(k), n) in pools.counts for k in (k1, k2) if k is not None)
    if role == "nat":
        return any(number_matches(tok, x) for x, _ in pools.nats)
    if role == "unit":  # pp or %: never an LM loss
        return any(number_matches(tok, x) for x, k in pools.values if not NAT_KEYS.match(k.lstrip("-")))
    return any(number_matches(tok, x) for x, _ in pools.values)  # CI ends: unit not on the token


def check(root: Path, reg: dict, allow: dict[str, AllowEntry]) -> Result:
    pools = build_pools(reg)
    res = Result()
    for tex in sorted(root.rglob("*.tex")):
        for i, line in enumerate(tex.read_text(encoding="utf-8").splitlines(), 1):
            for tok, role, _ in scan_line(normalise(line)):
                res.checked += 1
                if token_ok(tok, role, pools):
                    res.registry += 1
                elif tok in allow:
                    res.allowlisted += 1
                else:
                    pool = pools.pvals if role == "p" else pools.values
                    hint = _nearest(tok, pool) if role in ("p", "unit", "nat", "ci") else ""
                    res.misses.append(Hit(tex, i, tok, role, hint))
    return res


def main(argv: list[str]) -> int:
    reg = json.loads(NUMBERS.read_text(encoding="utf-8"))
    res = check(TEX_ROOT, reg, load_allowlist(ALLOWLIST))
    for h in res.misses:
        print(f"{h.path}:{h.line}: {h.token} ({h.role})" + (f"  [{h.hint}]" if h.hint and "-v" in argv else ""))
    print(f"checked {res.checked} numbers: {res.registry} registry, {res.allowlisted} allowlisted, "
          f"{len(res.misses)} misses")
    if not res.misses:
        print("numbers OK")
    return 1 if res.misses else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
