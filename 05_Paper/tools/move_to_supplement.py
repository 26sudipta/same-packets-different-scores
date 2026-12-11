"""Length cut for Computers & Security (00_Plan/CoSe_Length_Cut_Plan_2Dec2026.md): move text
verbatim from cose/manuscript.tex or cose/sections/*.tex into cose/sections/supplement_body.tex.

    python3 05_Paper/tools/move_to_supplement.py SPEC.py

SPEC.py defines SECTION (supplement heading), LABEL, INTRO (optional) and MOVES, a list of
(file, start, end, replacement[, subheading]): the text from start (inclusive) to end (exclusive,
None for end of file) moves, the replacement takes its place, and an optional subheading opens it
in the supplement. Afterwards, references that now cross between the two documents are fixed:
\\ref{X} in the manuscript becomes \\ref{S-X} for labels only the supplement defines, and
\\ref{S-X} in the supplement becomes \\ref{X} for its own labels. Generated tables in ../tables are
shared with the Springer version and are not edited; a label they cite that moved needs
\\supplabel{X} in the cose preamble.
"""
import re
import sys
from pathlib import Path

COSE = Path(__file__).resolve().parent.parent / "cose"
SUPP = COSE / "sections" / "supplement_body.tex"


def main_files():
    return [COSE / "manuscript.tex"] + [p for p in (COSE / "sections").glob("*.tex") if p != SUPP]


def labels(text):
    """Labels defined in the text and in the files it inputs (tables live in ../tables)."""
    for m in re.findall(r"\\input\{([^}]+)\}", text):
        if (COSE / m).is_file():
            text += (COSE / m).read_text()
    return set(re.findall(r"\\label\{([^}]+)\}", text))


def fix_refs():
    main_text = "".join(p.read_text() for p in main_files())
    supp_labels, main_labels = labels(SUPP.read_text()), labels(main_text)
    for p in main_files():
        t = p.read_text()
        t2 = re.sub(r"\\(ref|eqref)\{([^}]+)\}",
                    lambda m: f"\\{m.group(1)}{{S-{m.group(2)}}}"
                    if m.group(2) in supp_labels and m.group(2) not in main_labels else m.group(0), t)
        if t2 != t:
            p.write_text(t2)
    t = SUPP.read_text()
    SUPP.write_text(re.sub(r"\\(ref|eqref)\{S-([^}]+)\}",
                           lambda m: f"\\{m.group(1)}{{{m.group(2)}}}" if m.group(2) in supp_labels
                           else m.group(0), t))


def run(spec):
    ns = {}
    exec(Path(spec).read_text(), ns)
    moved = []
    for item in ns["MOVES"]:
        fname, start, end, repl = item[:4]
        head = f"\\subsection{{{item[4]}}}\n\n" if len(item) > 4 else ""
        p = COSE / fname
        s = p.read_text()
        assert s.count(start) == 1, f"start not unique in {fname}: {start[:60]}"
        i = s.index(start)
        j = s.index(end, i) if end else len(s)
        moved.append(head + s[i:j].rstrip() + "\n")
        p.write_text(s[:i] + repl + s[j:])
    body = "\n".join(moved)
    SUPP.write_text(SUPP.read_text().rstrip() + f"\n\n\\section{{{ns['SECTION']}}}\\label{{{ns['LABEL']}}}"
                    f"\n\n{ns.get('INTRO', '')}\n\n{body}")
    fix_refs()
    print(f"moved {len(body.split())} words into supplement section {ns['LABEL']}")


def _selftest():
    assert labels(r"\label{a} x \label{b:c}") == {"a", "b:c"}


if __name__ == "__main__":
    _selftest()
    run(sys.argv[1])
