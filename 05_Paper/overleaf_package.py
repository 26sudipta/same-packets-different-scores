"""
Write the Overleaf copy of the JNSM submission: springer/submission with every reference across the
two documents written out as the number the other document gives it, and xr-hyper removed.
The Online Resource source is written as ESM_1.tex, so it compiles to ESM_1.pdf, the file name
JNSM asks for. Overleaf compiles one main file under its own job name, so a document there
cannot read the other's .aux; with the numbers written in, manuscript.tex and ESM_1.tex each
compile alone, anywhere.
Figure files are renamed Fig1.pdf, Fig2.pdf, ... (FigS1.pdf, ... in the Online Resource) from the
printed figure numbers, as the JNSM artwork rules ask; the repository keeps descriptive names.
Run after build.sh has compiled springer/submission (the numbers come from its .aux files).

    python3 05_Paper/overleaf_package.py   # writes 05_Paper/springer/overleaf_jnsm/ and its .zip
"""
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "springer" / "submission"
OUT = ROOT / "springer" / "overleaf_jnsm"
XR_LINES = re.compile(r"^\\(usepackage\{xr-hyper\}|externaldocument|hypersetup\{filecolor=blue\}).*\n", re.M)
REF = re.compile(r"\\(eq)?ref\{([^}]+)\}")
FIG_ENV = re.compile(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", re.S)
GRAPHIC = re.compile(r"(\\includegraphics(?:\[[^]]*\])?\{)([^}]+)\}")


def labels(aux):
    """Label -> printed number, from the \\newlabel lines of a .aux file."""
    return dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^{}]*)\}", aux.read_text()))


def resolve(text, numbers, wanted):
    """Replace each \\ref or \\eqref whose label passes wanted(label) by its number; fail on a miss."""
    def rep(m):
        eq, key = m.groups()
        if not wanted(key):
            return m.group(0)
        assert key in numbers, f"label {key} not in the other document's .aux"
        return f"\\textup{{({numbers[key]})}}" if eq else numbers[key]
    return REF.sub(rep, text)


def rename_figures(text, numbers):
    """Name each figure's file after its printed number: (text with new names, {old: new})."""
    renamed = {}

    def env(m):
        block = m.group(0)
        graphics, labels_ = GRAPHIC.findall(block), re.findall(r"\\label\{(fig:[^}]+)\}", block)
        assert len(graphics) == 1 and len(labels_) == 1, f"figure needs one file and one label: {labels_}"
        old, new = graphics[0][1], f"Fig{numbers[labels_[0]]}.pdf"
        renamed[old] = new
        return GRAPHIC.sub(lambda g: g.group(1) + new + "}", block)

    text = FIG_ENV.sub(env, text)
    assert len(GRAPHIC.findall(text)) == len(renamed), "an \\includegraphics outside a figure"
    return text, renamed


def strip_xr(text, comment_old, comment_new):
    assert comment_old in text, "xr comment block changed; update overleaf_package.py"
    text = XR_LINES.sub("", text.replace(comment_old, comment_new))
    assert "xr-hyper}" not in text and "externaldocument" not in text
    return text


def main():
    man_n, sup_n = labels(SRC / "manuscript.aux"), labels(SRC / "supplement.aux")
    own = set(sup_n)
    assert not own & set(man_n), f"labels defined in both documents: {own & set(man_n)}"
    note = "% References to the other document are written as numbers by overleaf_package.py.\n"

    man = (SRC / "manuscript.tex").read_text()
    n_man = len(re.findall(r"\\(?:eq)?ref\{S-", man))
    man = resolve(man, {f"S-{k}": v for k, v in sup_n.items()}, lambda k: k.startswith("S-"))
    man = strip_xr(man, man[man.index("% The supplement (supplement.tex"):man.index(r"\usepackage{xr-hyper}")], note)

    sup = (SRC / "supplement.tex").read_text()
    n_sup = sum(1 for m in REF.finditer(sup) if m.group(2) not in own)
    sup = resolve(sup, man_n, lambda k: k not in own)
    sup = strip_xr(sup, sup[sup.index("% Table and section numbers"):sup.index("% Same writing rules")],
                   "% Table and section numbers carry the prefix S.\n" + note)
    assert r"ref{S-" not in man
    man, man_figs = rename_figures(man, man_n)
    sup, sup_figs = rename_figures(sup, sup_n)

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    (OUT / "manuscript.tex").write_text(man)
    (OUT / "ESM_1.tex").write_text(sup)  # JNSM names supplementary files ESM_1, ESM_2, ...
    for old, new in {**man_figs, **sup_figs}.items():
        shutil.copy2(SRC / old, OUT / new)
    for name in ("refs.bib", "sn-jnl.cls", "sn-mathphys-num.bst"):
        shutil.copy2(SRC / name, OUT / name)
    # named in the declarations; not set in either document, so the supervisor sees it here
    shutil.copy2(ROOT / "figures" / "graphical_abstract.pdf", OUT / "graphical_abstract.pdf")
    zip_path = shutil.make_archive(str(OUT), "zip", OUT)
    print(f"wrote {OUT.relative_to(ROOT.parent)} ({len(list(OUT.iterdir()))} files, "
          f"{n_man} manuscript and {n_sup} supplement references written as numbers) and {Path(zip_path).name}")


if __name__ == "__main__":
    main()
