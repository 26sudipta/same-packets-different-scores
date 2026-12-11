"""Turn booktabs tables into fully ruled grids: a vertical rule at every column edge and a rule
under every row (requested by Sudipta, 2 December 2026).

make_numbers.write passes every generated table through grid(); the hand-written tables in
05_Paper are converted once with
    python 03_Code/table_grid.py FILE.tex [...]
Rows whose leading cells are empty continue the group above them, so the rule under the previous
row starts after those cells (\\cline) and the group reads as one merged cell. tabular* loses its
\\extracolsep{\\fill}, which would open gaps beside the vertical rules, and becomes a centred
tabular. Running grid() on a table it already converted leaves it unchanged.
"""
import re
import sys
from pathlib import Path

BEGIN = re.compile(r"\\begin\{(tabular\*?|tabularx)\}")
RULE = re.compile(r"\\(?:toprule|midrule|bottomrule|botrule)(?:\[[^\]]*\])?")
CMIDRULE = re.compile(r"\\cmidrule(?:\[[^\]]*\])?(?:\([lr]*\))?\{(\d+-\d+)\}")
ADDSPACE = re.compile(r"\\addlinespace(?:\[[^\]]*\])?\s*")
HAS_RULE = re.compile(r"\\(?:hline|cline)")


def braced(s, i):
    """Return (content, end) of the {...} group starting at s[i] == '{'."""
    assert s[i] == "{", s[i:i + 20]
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "\\":
            continue
        if s[j] == "{" and s[j - 1] != "\\":
            depth += 1
        elif s[j] == "}" and s[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    raise ValueError("unbalanced braces: " + s[i:i + 60])


def columns(spec):
    """Split a column spec into its columns, each with its >{} and <{} parts; drop @{}, !{} and |."""
    cols, pre, i = [], "", 0
    while i < len(spec):
        c = spec[i]
        if c.isspace() or c == "|":
            i += 1
        elif c in "@!":
            _, i = braced(spec, i + 1)
        elif c == ">":
            arg, i = braced(spec, i + 1)
            pre += ">{" + arg + "}"
        elif c == "<":
            arg, i = braced(spec, i + 1)
            cols[-1] += "<{" + arg + "}"
        elif c == "*":
            n, i = braced(spec, i + 1)
            sub, i = braced(spec, i)
            cols += columns(sub) * int(n)
        elif c in "pmb":
            arg, i = braced(spec, i + 1)
            cols.append(pre + c + "{" + arg + "}")
            pre = ""
        else:
            cols.append(pre + c)
            pre = ""
            i += 1
    return cols


def split_top(body, sep):
    """Split at sep ('\\\\' or '&') outside braces and nested tabulars."""
    parts, start, depth, i = [], 0, 0, 0
    while i < len(body):
        c = body[i]
        if c == "%":            # a comment (an escaped \% is skipped by the backslash branch)
            nl = body.find("\n", i)
            i = len(body) if nl < 0 else nl + 1
            continue
        if c == "\\":
            if body.startswith("\\begin{tabular", i):
                depth += 1
            elif body.startswith("\\end{tabular", i):
                depth -= 1
            elif sep == "\\\\" and depth == 0 and body.startswith("\\\\", i):
                parts.append(body[start:i])
                i += 2
                start = i
                continue
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif c == sep and depth == 0:
            parts.append(body[start:i])
            start = i + 1
        i += 1
    parts.append(body[start:])
    return parts


def lead_rules(row):
    """Split a row into the rule commands before it and its cells."""
    m = re.match(r"(\s*(?:\\(?:hline|cline\{[^}]*\})\s*)*)", row)
    return m.group(1), row[m.end():]


def multicolumn_spec(cell, first):
    """Give a \\multicolumn its right rule, and a left one when it starts the row."""
    s = cell.lstrip()
    if not s.startswith("\\multicolumn"):
        return cell
    n, i = braced(s, s.index("{"))
    spec, j = braced(s, i)
    core = "".join(columns(spec))
    return cell[:len(cell) - len(s)] + "\\multicolumn{" + n + "}{" + ("|" if first else "") + core + "|}" + s[j:]


def grid_body(body, ncol):
    body = ADDSPACE.sub("", CMIDRULE.sub(r"\\cline{\1}", RULE.sub(r"\\hline", body)))
    rows = split_top(body, "\\\\")
    out = []
    for k, row in enumerate(rows):
        rules, content = lead_rules(row)
        cells = split_top(content, "&")
        cells = [multicolumn_spec(c, j == 0) for j, c in enumerate(cells)]
        content = "&".join(cells)
        if 0 < k and not HAS_RULE.search(rules) and content.strip():
            empty = 0
            while empty < len(cells) - 1 and not cells[empty].strip():
                empty += 1
            rules = rules.rstrip(" ") + ("\\hline\n" if empty == 0 else f"\\cline{{{empty + 1}-{ncol}}}\n")
        out.append(rules + content)
    return "\\\\".join(out)


def grid(tex):
    out, i = [], 0
    while True:
        m = BEGIN.search(tex, i)
        if not m:
            out.append(tex[i:])
            return "".join(out)
        env = m.group(1)
        j = m.end()
        pos = ""
        if env == "tabular" and tex.startswith("[", j):
            k = tex.index("]", j) + 1
            pos, j = tex[j:k], k
        width = ""
        if env != "tabular":
            width, j = braced(tex, j)
        spec, j = braced(tex, j)
        end = r"\end{" + env + "}"
        depth, k = 1, j
        while depth:            # matching \end, skipping nested tabulars of any kind
            nb, ne = BEGIN.search(tex, k), tex.find(r"\end{tabular", k)
            if nb and nb.start() < ne:
                depth, k = depth + 1, nb.end()
            else:
                depth, k = depth - 1, ne + 1
        stop = k - 1
        assert tex.startswith(end, stop), tex[stop:stop + 30]
        cols = columns(spec)
        newspec = "|" + "|".join(cols) + "|"
        body = grid_body(tex[j:stop], len(cols))
        out.append(tex[i:m.start()])
        if env == "tabular*":
            out.append("\\centering\n\\begin{tabular}" + "{" + newspec + "}" + body + "\\end{tabular}")
        else:
            w = "{" + width + "}" if width else ""
            out.append("\\begin{" + env + "}" + pos + w + "{" + newspec + "}" + body + end)
        i = stop + len(end)


def _self_check():
    t = (r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llr@{}}" "\n\\toprule\n"
         r" & \multicolumn{2}{c}{H} \\" "\n" r"\cmidrule(lr){2-3}" "\n"
         r"B & C & 1 \\" "\n\\midrule\n"
         r"\begin{tabular}[t]{@{}l@{}}U,\\d\end{tabular} & x & 2 \\" "\n"
         r" & y & 3 \\" "\n\\bottomrule\n\\end{tabular*}")
    g = grid(t)
    assert r"\begin{tabular}{|l|l|r|}" in g, g
    assert r"\begin{tabular}[t]{@{}l@{}}U,\\d\end{tabular}" in g, g      # nested one untouched
    assert r"\multicolumn{2}{c|}{H}" in g and r"\cline{2-3}" in g, g
    assert r"\cline{2-3}" + "\n" + r"& y" in g, g                       # continuation row
    assert "toprule" not in g and "midrule" not in g and "extracolsep" not in g, g
    assert grid(g) == g, "not idempotent"
    assert columns(r"@{}Llr*{2}{>{\raggedright\arraybackslash}p{2cm}}@{}") == \
        ["L", "l", "r", r">{\raggedright\arraybackslash}p{2cm}", r">{\raggedright\arraybackslash}p{2cm}"]


if __name__ == "__main__":
    _self_check()
    for f in sys.argv[1:]:
        p = Path(f)
        p.write_text(grid(p.read_text(encoding="utf-8")), encoding="utf-8")
        print("gridded", p)
