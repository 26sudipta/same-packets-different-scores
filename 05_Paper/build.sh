#!/usr/bin/env bash
# Build the manuscript, its supplement and the graphical abstract, and check the number rules
# (plan step 9.2).
#   cd 05_Paper && bash build.sh                  full build, regenerates numbers and tables
#   cd 05_Paper && bash build.sh --no-regen       same build from the numbers.tex and the tables as they
#                                                 stand: needs neither 04_Results nor the Python
#                                                 environment of the analysis, only python3 and LaTeX
#   cd 05_Paper && bash build.sh --graphical-only builds only figures/graphical_abstract.pdf
# 1. regenerate numbers.tex and the tables from 04_Results (03_Code/make_numbers.py); skipped by
#    --no-regen, and the tables of an earlier run are used as they are
# 2. lint: no number typed in the prose, no \VERIFYNUM left (lint_numbers.py), for the manuscript
#    and for the supplement
# 3. compile springer/manuscript.tex and springer/supplement.tex (pdflatex, bibtex, pdflatex; the
#    two documents read each other's .aux through xr-hyper, so each is compiled twice in turn); fail
#    on undefined references or citations in either
# 4. write the single-file submission copies (flatten.py) and compile them as well
# 5. port the submission copy to svjour3 two-column (port_svjour3.py) and compile that too; the
#    supplement stays in the sn-jnl class there
# 6. build the graphical abstract from 03_Code/tikz/fig_graphical_abstract.tex
# Draft markers (\pending, \tocheck) are counted and reported; they must be zero at submission
# (Gate 10), not at the freeze.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-../.venv/bin/python}"
[ -x "$PY" ] || PY=python3

REGEN=1
GRAPHICAL_ONLY=0
for a in "$@"; do
  case "$a" in
    --no-regen) REGEN=0 ;;
    --graphical-only) GRAPHICAL_ONLY=1 ;;
    *) echo "unknown option: $a (use --no-regen or --graphical-only)"; exit 2 ;;
  esac
done

# Graphical abstract: the release counts are read from the arm lists of 03_Code/fig_flows_per_conv.py
# without running it, and passed to pdflatex as fig_schematics.py does for fig_instrument.tex. No
# number is typed in the drawing.
build_graphical() {
  local counts tmp
  counts=$("$PY" -I - <<'EOF'
import ast, pathlib
tree = ast.parse(pathlib.Path("../03_Code/fig_flows_per_conv.py").read_text())
n = {}
for node in tree.body:
    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("CIC_ARMS", "UNSW_ARMS"):
        n[node.targets[0].id] = len(ast.literal_eval(node.value))
print(n["CIC_ARMS"], n["UNSW_ARMS"])
EOF
)
  set -- $counts
  tmp=$(mktemp -d)
  if ! ( cd ../03_Code/tikz &&
         SOURCE_DATE_EPOCH=0 FORCE_SOURCE_DATE=1 pdflatex -interaction=nonstopmode -halt-on-error \
           -output-directory "$tmp" -jobname graphical_abstract \
           "\\pdfinfoomitdate=1 \\pdftrailerid{}\\def\\NCic{$1}\\def\\NUnsw{$2}\\input{fig_graphical_abstract.tex}" \
           > "$tmp/ga.log" ); then
    tail -n 30 "$tmp/ga.log"
    echo "FAIL: graphical abstract"
    exit 1
  fi
  cp "$tmp/graphical_abstract.pdf" figures/graphical_abstract.pdf
  if command -v pdftops >/dev/null 2>&1; then
    mkdir -p figures/eps
    pdftops -eps figures/graphical_abstract.pdf figures/eps/graphical_abstract.eps
  fi
  if command -v pdfinfo >/dev/null 2>&1; then
    echo "graphical abstract: $(pdfinfo figures/graphical_abstract.pdf | grep 'Page size')"
  fi
  rm -rf "$tmp"
  echo "wrote figures/graphical_abstract.pdf ($1 CICIDS2017 and $2 UNSW-NB15 releases)"
}

if [ "$GRAPHICAL_ONLY" -eq 1 ]; then
  build_graphical
  exit 0
fi

if [ "$REGEN" -eq 1 ]; then
  "$PY" ../03_Code/make_numbers.py > build_numbers.log
  echo "make_numbers: $(tail -n 1 build_numbers.log)"
else
  echo "make_numbers: skipped (--no-regen), tables/numbers.tex and the tables are used as they stand"
fi

set +e
"$PY" lint_numbers.py springer/manuscript.tex > build_lint.log
lint=$?
"$PY" lint_numbers.py springer/supplement.tex > build_lint_supplement.log
lint_s=$?
# Computers & Security version (the one to submit, decision of 2 December 2026)
"$PY" lint_numbers.py cose/manuscript.tex > build_lint_cose.log
lint_c=$?
"$PY" lint_numbers.py cose/supplement.tex > build_lint_cose_supplement.log
lint_cs=$?
set -e
tail -n 1 build_lint.log
tail -n 1 build_lint_supplement.log
tail -n 1 build_lint_cose.log
tail -n 1 build_lint_cose_supplement.log
if [ "$lint" -ne 0 ] || [ "$lint_s" -ne 0 ] || [ "$lint_c" -ne 0 ] || [ "$lint_cs" -ne 0 ]; then
  cat build_lint.log build_lint_supplement.log build_lint_cose.log build_lint_cose_supplement.log
  echo "FAIL: typed numbers or VERIFYNUM markers left"
  exit 1
fi

# The manuscript and the supplement refer to each other (xr-hyper), so each is compiled before the
# other has a current .aux and once more after it; a missing .aux on the first pass only warns.
compile() {
  local dir=$1
  ( cd "$dir"
    pdflatex -interaction=nonstopmode -halt-on-error supplement.tex > build_supplement.log
    pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex > build.log
    bibtex manuscript >> build.log
    # the C&S supplement cites works of its own; bibtex fails on an .aux with no citation
    if grep -q '\\citation' supplement.aux; then bibtex supplement >> build_supplement.log; fi
    pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex >> build.log
    pdflatex -interaction=nonstopmode -halt-on-error supplement.tex >> build_supplement.log
    pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex >> build.log
    pdflatex -interaction=nonstopmode -halt-on-error supplement.tex >> build_supplement.log )
  for doc in manuscript supplement; do
    if grep -E "undefined (references|citations)|Reference .* undefined|Citation .* undefined" "$dir/$doc.log" >/dev/null; then
      grep -E "undefined" "$dir/$doc.log" | head -20
      echo "FAIL: undefined references or citations in $dir/$doc"
      exit 1
    fi
  done
  echo "compiled $dir/manuscript.pdf ($(grep -c "" "$dir/manuscript.log") log lines) and $dir/supplement.pdf ($(grep -c "" "$dir/supplement.log") log lines)"
}

compile springer
"$PY" flatten.py
compile springer/submission
"$PY" overleaf_package.py   # Overleaf copy: cross-document references written as numbers
"$PY" port_svjour3.py
compile svjour3
compile cose
if command -v texcount >/dev/null 2>&1; then
  # C&S limit: 12,000 words with abstract and references; texcount omits the bibliography
  echo "cose words (texcount, text+headers+captions, references not counted): $(cd cose && texcount -merge -sum -q -1 manuscript.tex 2>/dev/null)"
fi
for d in springer/submission svjour3 cose; do
  echo "overfull boxes in $d: manuscript $(grep -c '^Overfull' "$d/manuscript.log" || true), supplement $(grep -c '^Overfull' "$d/supplement.log" || true)"
done

build_graphical

pending=$( (grep -h -v '^[[:space:]]*%' springer/manuscript.tex springer/supplement.tex sections/*.tex cose/manuscript.tex cose/supplement.tex cose/sections/*.tex | grep -o '\\pending{' || true) | wc -l)
tocheck=$( (grep -h -v '^[[:space:]]*%' springer/manuscript.tex springer/supplement.tex sections/*.tex cose/manuscript.tex cose/supplement.tex cose/sections/*.tex | grep -o '\\tocheck{' || true) | wc -l)
verify=$( (grep -h -v '^[[:space:]]*%' springer/manuscript.tex springer/supplement.tex sections/*.tex cose/manuscript.tex cose/supplement.tex cose/sections/*.tex | grep -o '\\VERIFYNUM{' || true) | wc -l)
echo "VERIFYNUM markers: $verify"
echo "draft markers: $pending pending, $tocheck tocheck (zero required at Gate 10)"
