#!/usr/bin/env bash
# Build the anonymized code package for double-blind review.
#
# Works ONLY on a temporary copy made with `git archive main`; nothing inside
# the repository is renamed, edited or deleted. Steps:
#   1. export main to a temp dir;
#   2. drop everything that is not code, protocols or result write-ups
#      (results, manuscript drafts, planning notes, audits, local tool state,
#      decks, PDFs, notebooks, this script itself);
#   3. scrub personal paths, host names and author identity;
#   4. rename the method/package names in file contents AND in file names
#      (SlowHeat -> MaskedUpdate, dual_heater -> maskupd, dual heat -> two-rate);
#   5. grep the result for any identifying string; fail loudly on a hit;
#   6. byte-compile every .py file (catches a broken rename), then zip.
#
# Usage: bash scripts/make_anon_zip.sh [OUT.zip]   (default /tmp/anon_code.zip)
set -euo pipefail

OUT=$(realpath -m "${1:-/tmp/anon_code.zip}")
REPO=${REPO:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
PY=${PYTHON:-python3}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
PKG="$TMP/code"
mkdir -p "$PKG"

git -C "$REPO" archive main | tar -x -C "$PKG"

# --- 2. drop non-code material -------------------------------------------
DROP=(
  results article docs/audits tmp output artifacts notebooks
  .hermes .hermes.md .heat .codex .claude .github
  scripts/make_anon_zip.sh
)
for d in "${DROP[@]}"; do rm -rf "${PKG:?}/$d"; done
# goals/: keep only the frozen protocols and the two declared calibration /
# pilot notes they cite; drop planning notes and roadmaps.
find "$PKG/goals" -maxdepth 1 -type f ! -name 'protocol_*.md' \
  ! -name 'calibracao_3b.md' ! -name 'piloto_tempo_da_mascara.md' -delete
find "$PKG" -type f \( -iname '*.pdf' -o -iname '*.pptx' -o -iname '*.docx' \
  -o -iname '*.ndjson' -o -iname '*.ipynb' \) -delete
find "$PKG" -type d -empty -delete

# --- 3+4. scrub contents (text files only) --------------------------------
SCRUB='
  s#/home/fachel/novoenv/bin/python#python#g;
  s#/mnt/B-SSD/fachel/[\w.-]+/\.venv/bin/(python|pytest)#$1#g;
  s#\.venv/bin/(python|pytest)#$1#g;
  s#/mnt/B-SSD/fachel/ncp#../lm-repo#g;
  s#/mnt/B-SSD/fachel/(?:dual-heater-mlp|dh-[\w-]+)/?#./#g;
  s#/mnt/B-SSD/fachel#/path/to/workdir#g;
  s#/mnt/B-SSD#/path/to/disk#g;
  s#/home/fachel#~#g;
  s#/home/\w+#~#g;
  s#arthur\.nunes\d*\@gmail\.com#anonymous\@example.com#gi;
  s#Arthur\s+Fachel(\s+Nunes)?#Anonymous Authors#g;
  s#Arthur\s*Fachel#Anonymous#g;
  s#Fachel#Anonymous#g; s#fachel#anonymous#gi;
  s#Arthur#Anonymous#g; s#arthur#anonymous#gi;
  s#Nunes#Anonymous#g; s#\bnunes\b#anonymous#gi;
  s#PUCRS#Anonymous Institution#g; s#pucrs#anon-institution#gi;
  s#motoz#gpu-host#gi; s#rafaelprestes#another-user#gi;
  s#SlowHeat#MaskedUpdate#g; s#Slowheat#Maskedupdate#g; s#SLOWHEAT#MASKEDUPDATE#g;
  s#slowheat#maskedupdate#gi;
  s#dual_heater#maskupd#g; s#dual-heater#maskupd#g; s#DUAL_HEATER#MASKUPD#g;
  s#DualHeater#MaskUpd#g; s#Dual[ -]Heater#MaskUpd#g; s#dual heater#maskupd#gi;
  s#DualHeat#TwoRate#g; s#Dualheat#Tworate#g; s#DUALHEAT#TWORATE#g; s#dualheat#tworate#g;
  s#DUAL_HEAT#TWO_RATE#g; s#Dual_Heat#Two_Rate#g; s#Dual_heat#Two_rate#g; s#dual_heat#two_rate#g;
  s#Dual-Heat#Two-Rate#g; s#Dual-heat#Two-rate#g; s#dual-heat#two-rate#g;
  s#Dual Heat#Two-Rate#g; s#Dual heat#Two-rate#g; s#dual heat#two-rate#g;
  s#dual(.?)heat#two${1}rate#gi;
  s#Slow([_ ]?)Heat#Slow${1}Rate#g; s#slow([_ ]?)heat#slow${1}rate#gi;
  s#Fast([_ ]?)Heat#Fast${1}Rate#g; s#fast([_ ]?)heat#fast${1}rate#gi;
'
# LC_ALL=C: in a UTF-8 locale grep -I would treat files with a stray
# non-UTF-8 byte as binary and skip them.
LC_ALL=C grep -rIlZ '' "$PKG" | xargs -0 -r perl -pi -e "$SCRUB"

# --- 4b. rename files and directories (deepest first) ---------------------
find "$PKG" -depth -mindepth 1 | while IFS= read -r path; do
  base=$(basename "$path")
  new=$(printf '%s' "$base" | perl -pe "$SCRUB")
  if [ "$new" != "$base" ]; then
    dest="$(dirname "$path")/$new"
    if [ -e "$dest" ]; then echo "RENAME COLLISION: $path -> $dest" >&2; exit 1; fi
    mv "$path" "$dest"
    echo "renamed: ${path#"$PKG"/} -> $new"
  fi
done

cat > "$PKG/ANONYMIZATION.md" <<'NOTE'
# About this package

Anonymized copy of the research code for double-blind review.

- Method, package and module names were replaced mechanically (the method is
  called MaskedUpdate, the package `maskupd`, the two-rate mechanism `two_rate`);
  file names were renamed the same way. Code is otherwise unchanged.
- Experimental outputs (`results/`), manuscript drafts, planning notes, audits,
  slides and notebooks are not included. Frozen protocols are under
  `docs/protocols/` and `goals/protocol_*.md`; result write-ups under `docs/results/`.
- Absolute paths of the original machine were replaced by `./`, `../lm-repo`,
  `/path/to/workdir` or `~`; the LM-410M experiments live in a separate
  repository that is not part of this package.
- Expected test outcome (CPU, `PYTHONPATH=.:src pytest -q`): everything passes
  or skips except `tests/test_confirmatory_statistics.py::
  test_confirmatory_protocol_is_frozen_and_nonoverlapping`, which checks the
  SHA-256 of the frozen protocol file; anonymization edits that file, so the
  hash cannot match. Tests that need `results/` artifacts skip.
NOTE

# --- 5. identity check ---------------------------------------------------
PATTERN='fachel|pucrs|arthur|nunes|@gmail|github\.com/Arthur|/home/|/mnt/B-SSD|motoz|rafaelprestes|slowheat|dual.?heat|slow.?heat|fast.?heat'
HITS=$(mktemp)
LC_ALL=C grep -rIl -i -E "$PATTERN" "$PKG" > "$HITS" || true
find "$PKG" | grep -i -E "$PATTERN" >> "$HITS" || true
# binary files are not grepped above: refuse any that carry an identity string
find "$PKG" -type f -print0 | LC_ALL=C xargs -0 grep -l -a -i -E 'fachel|arthur|nunes|pucrs|slowheat|dual.?heat|slow.?heat|fast.?heat' 2>/dev/null >> "$HITS" || true
sort -u -o "$HITS" "$HITS"
if [ -s "$HITS" ]; then echo "ANON FAIL"; sed "s#$PKG/##" "$HITS"; rm -f "$HITS"; exit 1; fi
rm -f "$HITS"

# --- 6. the renamed tree must still byte-compile --------------------------
"$PY" - "$PKG" <<'PYEOF'
import pathlib, sys
bad = []
for f in pathlib.Path(sys.argv[1]).rglob("*.py"):
    try:
        compile(f.read_text(encoding="utf-8"), str(f), "exec")
    except SyntaxError as e:
        bad.append(f"{f}: {e}")
if bad:
    print("COMPILE FAIL"); print("\n".join(bad)); sys.exit(1)
PYEOF

rm -f "$OUT"
(cd "$PKG" && zip -qrX "$OUT" .)
echo "files: $(find "$PKG" -type f | wc -l)  size: $(du -h "$OUT" | cut -f1)"
echo "ANON OK $OUT"
