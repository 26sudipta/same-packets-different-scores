"""
Gate 5 preflight: is every input of the freeze run there when its step starts?

Written 8 Dec 2026 after the fourth freeze run stopped at step 24 of 129: freeze_clear.py had
removed two files a person writes (the M5 review verdicts), and no step writes them again.
Rerun before every freeze:

    .venv/bin/python 03_Code/freeze_preflight.py [--clone ../Journal_Paper_2026_freeze4]
    .venv/bin/python 03_Code/freeze_preflight.py --selftest

For each step of run_all.sh, in order, it lists the files the step reads under 04_Results,
05_Paper/tables and 05_Paper/figures (the folders freeze_clear.py empties), and marks each OK only
if it matches KEEP or an earlier step writes it. What a step reads and writes comes from

  1. the latest manifest of the same script and arguments (manifest.write_manifest), and
  2. the script's code: an AST scan of the script and the local modules it calls, following the
     subcommand the step names. Paths are resolved from module constants (ROOT / "04_Results"
     ...), local assignments and f-strings ("*" for a part only known at run time). A path that
     reaches a read or write through a helper's argument is followed one call deep per pass.

Statuses: OK kept, OK earlier (an earlier step writes it), own (the step writes it and reads it
back, so a partial file from a killed step may be reused: see the A3 check), ORDER (only a later
step writes it), GAP (no step writes it and KEEP lacks it), unsure (a read whose path the scan
could not resolve, or that matches no file and no write). Nothing is marked OK on a guess; every
unsure row needs a look by hand. The report goes to 00_Plan/Freeze_Preflight_Report.md.

shortcut: the scan follows only module-level functions of local modules (03_Code/*.py), not
methods or functions passed around in data; a write the scan misses shows up as a GAP or unsure
row, never as a silent OK. With --clone, files the clone's finished steps wrote again are checked
against the scan, which measures how many writes the scan misses.
"""
import argparse
import ast
import fnmatch
import json
import re
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOTS = ["04_Results", "05_Paper/tables", "05_Paper/figures"]
READ0 = {"read_csv", "read_parquet", "read_json", "read_feather", "read_excel", "read_pickle",
         "read_table", "read_fwf", "ParquetFile", "load", "loadtxt", "genfromtxt", "read_metadata",
         "read_schema", "dataset", "listdir", "scandir", "exists", "isfile", "isdir", "getsize"}
PROBE0 = {"exists", "isfile", "isdir", "getsize"}
WRITE0 = {"to_csv", "to_parquet", "to_json", "to_feather", "to_excel", "to_pickle", "to_latex",
          "savefig", "save", "savez", "savez_compressed", "savetxt"}
READSELF = {"read_text", "read_bytes", "iterdir"}
PROBESELF = {"exists", "is_file", "is_dir", "stat"}
WRITESELF = {"write_text", "write_bytes", "touch", "symlink_to", "hardlink_to"}
DELSELF = {"unlink", "rmdir"}


# ---------------------------------------------------------------- steps of run_all.sh
@dataclass
class Step:
    name: str
    cmd: list
    calls: list = field(default_factory=list)   # (script path relative to ROOT, argv), in order
    shell_writes: list = field(default_factory=list)


def _subst(line, var, val):
    return re.sub(r"\$\{?" + var + r"\}?\b", val, line)


def parse_run_all(text):
    """(name, tokens) of every step in order; loop bodies expanded, if blocks kept."""
    lines = [x.split("#")[0].rstrip() if not x.lstrip().startswith("step") else x.rstrip()
             for x in text.splitlines()]
    out, i = [], 0
    while i < len(lines):
        x = lines[i].strip()
        one = re.match(r"for (\w+) in (.*?); do (.*); done$", x)
        multi = re.match(r"for (\w+) in (.*?); do$", x)
        if one:
            for v in one.group(2).split():
                out += _step_lines([_subst(s, one.group(1), v) for s in one.group(3).split(";")])
        elif multi:
            j = i + 1
            while lines[j].strip() != "done":
                j += 1
            for v in multi.group(2).split():
                out += _step_lines([_subst(s, multi.group(1), v) for s in lines[i + 1:j]])
            i = j
        else:
            out += _step_lines([x])
        i += 1
    return out


def _step_lines(lines):
    out = []
    for x in lines:
        x = x.strip()
        if x.startswith("step ") and not x.startswith("step()"):
            t = shlex.split(x.replace("$PY6", ".venv-m6/bin/python").replace("$PY", ".venv/bin/python"))
            out.append((t[1], t[2:]))
    return out


def shell_calls(root, rel, args=(), env=None):
    """Python scripts a bash step runs, with cwd handled, plus files it copies into ROOTS."""
    path = root / rel
    text = path.read_text(encoding="utf-8")
    cwd = path.parent if re.search(r'cd "\$\(dirname "\$0"\)"\s*$', text, re.M) else root
    if re.search(r'cd "\$\(dirname "\$0"\)/\.\."', text):
        cwd = path.parent.parent
    calls, writes = [], []
    loopvars = re.findall(r"for (\w+) in", text)
    svars = {}             # NAME=value lines, substituted in later lines
    skip = 0
    lines = text.splitlines()
    k = 0
    while k < len(lines):
        x = lines[k].split(" #")[0].strip()
        k += 1
        if x.startswith("#"):
            continue
        h = re.search(r"(?:\$\{?\w+\}?|\"\$\{?\w+\}?\"|python3?)\s+(?:-I\s+)?-\s+<<'?(\w+)'?", x)
        if h:              # Python in a heredoc: scanned like a script
            j = k
            while j < len(lines) and lines[j].strip() != h.group(1):
                j += 1
            calls.append((f"{rel}#heredoc{len(calls)}", [], "\n".join(lines[k:j])))
            k = j + 1
            continue
        a = re.match(r'(\w+)=("?)([^"\s$]+)\2$', x)
        if a:
            svars[a.group(1)] = a.group(3)
        for v, val in svars.items():
            x = re.sub(r'"?\$\{?' + v + r'\}?"?', val, x) if not re.match(r"\$\{?" + v + r"\}?\s", x) else x
        c = re.match(r'if \[ "\$\{(\w+):-([^}]*)\}" = "?([^" ]*)"? \]; then', x)
        if c:
            skip = int((env or {}).get(c.group(1), c.group(2)) != c.group(3))
            continue
        if x == "fi":
            skip = 0
            continue
        if skip:
            continue
        for v in loopvars:
            x = _subst(x, v, "*")
        m = re.search(r'(?:\$\{?\w+\}?|"\$\{?\w+\}?"|python3?)\s+(-m unittest\s+)?(\S+\.py)\b(.*)', x)
        if m and not x.startswith("tree ="):
            script = (cwd / m.group(2).strip('"')).resolve()
            argv = [a for a in shlex.split(re.split(r"[>|]", m.group(3))[0].replace('"', " "))]
            if script.is_file():
                calls.append((str(script.relative_to(root)), argv, None))
        c = re.match(r'cp\s+(?:-\w+\s+)?\S+\s+(\S+)', x)
        if c:
            dest = (cwd / c.group(1).strip('"')).resolve()
            if dest.is_relative_to(root):
                writes.append(str(dest.relative_to(root)))
    return calls, writes


def resolve_steps(root, text):
    steps = []
    for name, cmd in parse_run_all(text):
        st = Step(name, cmd)
        c = list(cmd)
        senv = dict(x.split("=", 1) for x in c[1:] if "=" in x) if c and c[0] == "env" else {}
        while c and c[0] == "env":
            c = [t for t in c[1:] if "=" not in t] if "=" in c[1] else c[1:]
            c = c[c.index("bash"):] if "bash" in c else c
        if c and c[0].endswith("python"):
            if c[1:3] == ["-m", "unittest"]:
                rest = c[3:]
                if rest and rest[0] == "discover":
                    d = root / rest[rest.index("-s") + 1]
                    st.calls = [(str(p.relative_to(root)), [], None) for p in sorted(d.glob("test*.py"))]
                else:
                    st.calls = [(r, [], None) for r in rest]
            else:
                st.calls = [(c[1], c[2:], None)]
        elif c and c[0] == "bash" and c[1] != "-c":
            st.calls, st.shell_writes = shell_calls(root, c[1], c[2:], senv)
        steps.append(st)
    return steps


# ---------------------------------------------------------------- static scan
# values: ("p", base, rel) a path, base "ROOT", "EXT" (outside the workspace) or "?" (unknown);
# ("s", text) a string with "*" for parts known only at run time; None when unknown.
STAR = ("s", "*")
PARAM = ("s", "\x01")    # a parameter whose value only a caller knows


def _join(a, b):
    a, b = a.strip("/"), b.strip("/")
    return f"{a}/{b}" if a and b else a or b


def _div(a, b):
    if b and b[0] == "l":
        return ("l", tuple(_div(a, x) for x in b[1]))
    bs = b[1] if b and b[0] == "s" else b[2] if b and b[0] == "p" else "*"
    if a and a[0] == "p":
        return ("p", a[1], _join(a[2], bs))
    return ("p", "?", _join("*", bs))


def _flat(v):
    """The paths a value may stand for: a list or dict gives each of its elements."""
    if v and v[0] in ("l", "d"):
        out = []
        for x in v[1]:
            out += _flat(x[1] if v[0] == "d" else x)
        return out
    return [v]


def _parent(v, n=1):
    for _ in range(n):
        if v[1] == "ROOT" and v[2] in ("", "."):
            v = ("p", "EXT", "*")
        else:
            v = ("p", v[1], v[2].rsplit("/", 1)[0] if "/" in v[2] else "")
    return v


class Module:
    def __init__(self, scan, name, path, src=None):
        self.scan, self.name, self.path = scan, name, path
        self.tree = ast.parse(src if src is not None else path.read_text(encoding="utf-8"))
        self.alias, self.names, self.funcs, self.env = {}, {}, {}, {}
        self.main = []
        for node in self.tree.body:
            if isinstance(node, ast.Import):
                for a in node.names:
                    if scan.local(a.name):
                        self.alias[a.asname or a.name] = a.name
            elif isinstance(node, ast.ImportFrom) and node.module and scan.local(node.module):
                for a in node.names:
                    self.names[a.asname or a.name] = (node.module, a.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.funcs[node.name] = node
            elif isinstance(node, ast.ClassDef):    # test cases: every method runs
                for f in node.body:
                    if isinstance(f, ast.FunctionDef):
                        self.funcs[f"{node.name}.{f.name}"] = f
            elif (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                  and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__"):
                self.main = node.body

    def const(self, name, depth=0):
        if (self.name, name) in self.scan.patch:      # alias.NAME = value in the running script
            return self.scan.patch[(self.name, name)]
        if name in self.env:
            return self.env[name]
        if name in self.names and depth < 5:
            mod, attr = self.names[name]
            return self.scan.module(mod).const(attr, depth + 1)
        return None


class Scan:
    def __init__(self, root):
        self.root = root.resolve()
        self.code = self.root / "03_Code"
        self.mods = {}
        self.memo = {}       # (module, function, bound arguments) -> events
        self.argv, self.top = [], None
        self.patch = {}      # (module, NAME) -> value set by the running script (G.OUT = OUT)
        self.depth = 0

    def local(self, name):
        return (self.code / f"{name}.py").is_file()

    def module(self, name, path=None, src=None):
        if name not in self.mods:
            m = Module(self, name, path or self.code / f"{name}.py", src)
            self.mods[name] = m
            env = {}
            m.env = env
            for node in m.tree.body:   # module constants, in order
                if isinstance(node, ast.Assign):
                    v = self.ev(node.value, env, m)
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            env[t.id] = v
        return self.mods[name]

    # -- expressions
    def ev(self, n, env, m, depth=0):
        if depth > 12:
            return None
        e = lambda x: self.ev(x, env, m, depth + 1)
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            return ("s", n.value)
        if isinstance(n, ast.Name):
            if n.id == "__file__":
                return ("p", "ROOT", str(m.path.relative_to(self.root)))
            return env.get(n.id, m.const(n.id))
        if isinstance(n, ast.JoinedStr):
            parts = []
            for v in n.values:
                x = e(v.value) if isinstance(v, ast.FormattedValue) else ("s", v.value)
                parts.append(x[1] if x and x[0] == "s" else x[2] if x and x[0] == "p" else "*")
            return ("s", "".join(parts))
        if isinstance(n, (ast.List, ast.Tuple, ast.Set)):
            return ("l", tuple(e(x) for x in n.elts if not isinstance(x, ast.Starred)))
        if isinstance(n, ast.Dict):
            return ("d", tuple((k.value if isinstance(k, ast.Constant) else None, e(v))
                               for k, v in zip(n.keys, n.values)))
        if isinstance(n, (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)) and len(n.generators) == 1:
            g = n.generators[0]
            it = e(g.iter)
            items = it[1] if it and it[0] == "l" else (STAR,)
            vals = []
            for x in items[:40]:
                env2 = dict(env)
                for nm in ast.walk(g.target):
                    if isinstance(nm, ast.Name):
                        env2[nm.id] = x if isinstance(g.target, ast.Name) else STAR
                vals.append(self.ev(n.value if isinstance(n, ast.DictComp) else n.elt, env2, m, depth + 1))
            return ("l", tuple(vals))
        if isinstance(n, ast.BinOp):
            a, b = e(n.left), e(n.right)
            if isinstance(n.op, ast.Div):
                if a and a[0] == "l":
                    return ("l", tuple(_div(x, b) for x in a[1]))
                return _div(a, b)
            if isinstance(n.op, ast.Add) and a and b and a[0] == b[0] == "s":
                return ("s", a[1] + b[1])
            if isinstance(n.op, ast.Add) and a and b and {a[0], b[0]} <= {"s", "l"}:
                la = a[1] if a[0] == "l" else (a,)
                lb = b[1] if b[0] == "l" else (b,)
                return ("l", tuple(("s", x[1] + y[1]) if x and y and x[0] == y[0] == "s" else STAR
                                   for x in la for y in lb))
            return STAR if (a and a[0] == "s") else None
        if isinstance(n, ast.Attribute):
            base = e(n.value) if isinstance(n.value, ast.Name) else None
            if base and base[0] == "a":
                return self.arg_value(self.mods[base[1]], n.attr)
            if isinstance(n.value, ast.Name) and n.value.id in m.alias:
                return self.module(m.alias[n.value.id]).const(n.attr)
            v = e(n.value)
            if v and v[0] == "l" and n.attr == "parent":
                return ("l", tuple(_parent(x) if x and x[0] == "p" else None for x in v[1]))
            if v and v[0] == "p":
                if n.attr == "parent":
                    return _parent(v)
                if n.attr in ("name", "stem", "suffix"):
                    return ("s", v[2].rsplit("/", 1)[-1] if n.attr == "name" else "*")
            return None
        if isinstance(n, ast.Subscript):
            if isinstance(n.value, ast.Attribute) and n.value.attr == "parents":
                v = e(n.value.value)
                k = n.slice.value if isinstance(n.slice, ast.Constant) else None
                if v and v[0] == "p" and isinstance(k, int):
                    return _parent(v, k + 1)
            v = e(n.value)
            k = n.slice.value if isinstance(n.slice, ast.Constant) else None
            if v and v[0] == "l":
                return v[1][k] if isinstance(k, int) and -len(v[1]) <= k < len(v[1]) else v
            if v and v[0] == "d":
                hit = [x for kk, x in v[1] if kk == k]
                return hit[0] if hit else ("l", tuple(x for _, x in v[1]))
            return None
        if isinstance(n, ast.IfExp):
            a, b = e(n.body), e(n.orelse)
            if a and b and a != b and a[0] in ("s", "p") and b[0] in ("s", "p"):
                return ("l", (a, b))
            return a or b
        if isinstance(n, ast.Call):
            return self.ev_call(n, env, m, e, depth)
        return None

    def ev_call(self, n, env, m, e, depth):
        f = n.func
        fname = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
        if fname in ("Path", "PurePath", "str", "fspath", "abspath", "realpath"):
            v = e(n.args[0]) if n.args else None
            if v and v[0] == "s":
                s = v[1]
                if s.startswith("/"):
                    r = str(self.root)
                    return ("p", "ROOT", s[len(r):].strip("/")) if s.startswith(r) else ("p", "EXT", s)
                return ("p", "ROOT", s) if s != "*" else ("p", "?", "*")
            return v
        if isinstance(f, ast.Attribute):
            if fname == "join" and isinstance(f.value, ast.Attribute) and f.value.attr == "path":
                vs = [e(a) for a in n.args]
                out = vs[0] if vs and vs[0] else ("p", "?", "*")
                for v in vs[1:]:
                    out = ("p", out[1] if out[0] == "p" else "?",
                           _join(out[2] if out[0] == "p" else out[1],
                                 v[1] if v and v[0] == "s" else v[2] if v and v[0] == "p" else "*"))
                return out
            if fname == "get" and isinstance(f.value, ast.Attribute) and f.value.attr == "environ":
                return e(n.args[1]) if len(n.args) > 1 else None
            if fname == "getenv":
                return e(n.args[1]) if len(n.args) > 1 else None
            v = e(f.value)
            if v and v[0] == "p":
                if fname in ("resolve", "absolute", "expanduser"):
                    return v
                if fname in ("with_suffix", "with_name"):
                    s = e(n.args[0]) if n.args else None
                    s = s[1] if s and s[0] == "s" else "*"
                    if fname == "with_name":
                        return ("p", v[1], _join(_parent(v)[2], s))
                    return ("p", v[1], re.sub(r"\.[^./]*$", "", v[2]) + s)
                if fname == "joinpath":
                    for a in n.args:
                        x = e(a)
                        v = ("p", v[1], _join(v[2], x[1] if x and x[0] == "s" else "*"))
                    return v
            if v and v[0] == "s" and fname in ("format", "replace", "lower", "upper", "strip"):
                return STAR
        tgt = self.callee(f, m)
        if tgt and depth < 6:     # a local helper that returns a path
            mod, fn = tgt
            for r in ast.walk(fn):
                if isinstance(r, ast.Return) and r.value is not None:
                    v = self.ev(r.value, self.params(fn, mod), mod, depth + 1)
                    if v and v[0] == "p":
                        return v
        return None

    def arg_value(self, m, dest):
        """An argparse value: the step's own argument when it gives one, else the default."""
        if not hasattr(m, "args"):
            m.args = []
            for c in ast.walk(m.tree):
                if (isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "add_argument"
                        and c.args and isinstance(c.args[0], ast.Constant)):
                    flags = [a.value for a in c.args if isinstance(a, ast.Constant)]
                    kw = {k.arg: k.value for k in c.keywords}
                    d = kw["dest"].value if "dest" in kw else flags[-1].lstrip("-").replace("-", "_")
                    m.args.append((d, flags, kw.get("default")))
        argv = self.argv if m is self.top else []
        pos = [x for i, x in enumerate(argv) if not x.startswith("-")
               and not (i and argv[i - 1].startswith("-") and argv[i - 1] not in ("--selftest",))]
        npos = 0
        for d, flags, default in m.args:
            positional = not flags[0].startswith("-")
            if d == dest:
                if positional:
                    return ("s", pos[npos]) if npos < len(pos) else STAR
                for f in flags:
                    if f in argv and argv.index(f) + 1 < len(argv):
                        return ("s", argv[argv.index(f) + 1])
                return self.ev(default, m.env, m) if default is not None else None
            npos += positional
        return None

    def params(self, fn, m, bound=None):
        """Parameters: the caller's values when known, else the default, else PARAM."""
        env = {}
        a = fn.args
        pos = a.posonlyargs + a.args
        defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
        for p, d in zip(pos + a.kwonlyargs, defaults + list(a.kw_defaults)):
            v = self.ev(d, {}, m) if d is not None else None
            env[p.arg] = v if v else PARAM
        for k, v in (bound or {}).items():
            if k in env and v is not None:
                env[k] = v
        return env

    def callee(self, f, m):
        if isinstance(f, ast.Name):
            if f.id in m.funcs:
                return m, m.funcs[f.id]
            if f.id in m.names:
                mod, attr = m.names[f.id]
                mm = self.module(mod)
                if attr in mm.funcs:
                    return mm, mm.funcs[attr]
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in m.alias:
            mm = self.module(m.alias[f.value.id])
            if f.attr in mm.funcs:
                return mm, mm.funcs[f.attr]
        return None

    # -- one function body: I/O events in order, with local assignments
    def walk_fn(self, fn, m, events, refs, sub=None):
        env = self.params(fn, m) if fn is not None else dict(m.env)
        pnames = set(env) if fn is not None else set()
        body = fn.body if fn is not None else [s for s in m.tree.body if not isinstance(
            s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom))
            and s not in ([] if not m.main else [x for x in m.tree.body if isinstance(x, ast.If)
                                                    and x.body is m.main])]
        self.stmts(body, env, m, events, refs, pnames, fn, sub)

    def stmts(self, body, env, m, events, refs, pnames, fn, sub):
        for s in body:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.stmts(s.body, dict(env), m, events, refs, pnames, fn, sub)
                continue
            if isinstance(s, ast.If):
                self.exprs(s.test, env, m, events, refs, pnames, fn, sub)
                take = self.branch(s.test, sub)
                if take is None and sub is not None:
                    take = self.flag(s.test, env, m)
                if take in (None, True):
                    self.stmts(s.body, env, m, events, refs, pnames, fn, sub)
                if take in (None, False):
                    self.stmts(s.orelse, env, m, events, refs, pnames, fn, sub)
                continue
            if isinstance(s, (ast.For, ast.AsyncFor)):
                self.exprs(s.iter, env, m, events, refs, pnames, fn, sub)
                it = s.iter.args[0] if (isinstance(s.iter, ast.Call) and isinstance(s.iter.func, ast.Name)
                                        and s.iter.func.id in ("sorted", "list") and s.iter.args) else s.iter
                globv = None
                if isinstance(it, ast.Call) and isinstance(it.func, ast.Attribute) and it.func.attr in ("glob", "rglob", "iterdir"):
                    base = self.ev(it.func.value, env, m)
                    pat = self.ev(it.args[0], env, m) if it.args else ("s", "*")
                    if base and base[0] == "p":
                        globv = ("p", base[1], _join(base[2], pat[1] if pat and pat[0] == "s" else "*"))
                for t in ast.walk(s.target):
                    if isinstance(t, ast.Name):
                        env[t.id] = globv if (globv and isinstance(s.target, ast.Name)) else STAR
                if not globv:
                    self.bind_loop(s.target, it, env, m)
                self.stmts(s.body, env, m, events, refs, pnames, fn, sub)
                self.stmts(s.orelse, env, m, events, refs, pnames, fn, sub)
                continue
            if isinstance(s, (ast.While,)):
                self.exprs(s.test, env, m, events, refs, pnames, fn, sub)
                self.stmts(s.body, env, m, events, refs, pnames, fn, sub)
                continue
            if isinstance(s, (ast.With, ast.AsyncWith)):
                for it in s.items:
                    self.exprs(it.context_expr, env, m, events, refs, pnames, fn, sub)
                self.stmts(s.body, env, m, events, refs, pnames, fn, sub)
                continue
            if isinstance(s, ast.Try):
                for blk in (s.body, *[h.body for h in s.handlers], s.orelse, s.finalbody):
                    self.stmts(blk, env, m, events, refs, pnames, fn, sub)
                continue
            if isinstance(s, ast.ClassDef):
                continue
            self.exprs(s, env, m, events, refs, pnames, fn, sub)
            if isinstance(s, ast.Assign):
                v = self.ev(s.value, env, m)
                for t in s.targets:
                    for x in ast.walk(t):
                        if isinstance(x, ast.Name):
                            env[x.id] = v if isinstance(t, ast.Name) else STAR
                    if (isinstance(t, ast.Tuple) and isinstance(s.value, ast.Tuple)
                            and len(t.elts) == len(s.value.elts)):
                        for x, y in zip(t.elts, s.value.elts):
                            if isinstance(x, ast.Name):
                                env[x.id] = self.ev(y, env, m)
            if (isinstance(s, ast.Assign) and isinstance(s.value, ast.Call)
                    and isinstance(s.value.func, ast.Attribute) and s.value.func.attr in ("parse_args", "parse_known_args")):
                for tg in s.targets:
                    if isinstance(tg, ast.Name):
                        env[tg.id] = ("a", m.name)
            elif isinstance(s, (ast.AnnAssign, ast.AugAssign)) and isinstance(s.target, ast.Name):
                env[s.target.id] = self.ev(s.value, env, m) if s.value is not None else STAR

    def bind_loop(self, target, it, env, m):
        fname = it.func.attr if isinstance(it, ast.Call) and isinstance(it.func, ast.Attribute) else \
            it.func.id if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) else ""
        if isinstance(target, ast.Name):
            v = self.ev(it, env, m)
            if v and v[0] in ("l", "p"):
                env[target.id] = v
        elif isinstance(target, ast.Tuple):
            if fname == "zip":
                parts = [self.ev(a, env, m) for a in it.args]
            elif fname == "enumerate" and it.args:
                parts = [None, self.ev(it.args[0], env, m)]
            elif fname == "items" and isinstance(it.func, ast.Attribute):
                d = self.ev(it.func.value, env, m)
                parts = [None, ("l", tuple(x for _, x in d[1])) if d and d[0] == "d" else None]
            else:
                return
            for t, v in zip(target.elts, parts):
                if isinstance(t, ast.Name) and v and v[0] in ("l", "p"):
                    env[t.id] = v

    def flag(self, test, env, m):
        """if a.x: / if not a.x: on an argparse value the step leaves unset (None or False)."""
        neg = isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
        x = test.operand if neg else test
        if not (isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name)):
            return None
        base = env.get(x.value.id)
        if not (base and base[0] == "a"):
            return None
        mod = self.mods[base[1]]
        self.arg_value(mod, x.attr)
        spec = [s for s in mod.args if s[0] == x.attr]
        if not spec or mod is not self.top:
            return None
        d, flags, default = spec[0]
        given = any(f in self.argv for f in flags)
        unset = default is None or (isinstance(default, ast.Constant) and not default.value)
        if not given and unset:
            return neg
        if given:
            return not neg
        return None

    @staticmethod
    def branch(test, sub):
        """True, False, or None (both) for a test on the subcommand: x == "lit", x in (lits)."""
        if sub is None or not isinstance(test, ast.Compare) or len(test.ops) != 1:
            return None
        lits = []
        for side in (test.left, *test.comparators):
            if isinstance(side, ast.Constant) and isinstance(side.value, str):
                lits.append(side.value)
            elif isinstance(side, (ast.Tuple, ast.List, ast.Set)):
                lits += [x.value for x in side.elts if isinstance(x, ast.Constant)]
        if not lits or not any(isinstance(s, ast.Attribute) for s in (test.left, *test.comparators)):
            return None
        hit = any(x in sub for x in lits)
        if isinstance(test.ops[0], (ast.Eq, ast.In)):
            return hit
        if isinstance(test.ops[0], (ast.NotEq, ast.NotIn)):
            return not hit
        return None

    def exprs(self, node, env, m, events, refs, pnames, fn, sub):
        stack = [node]
        while stack:
            n = stack.pop()
            if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Dict) and sub is not None:
                keys = [k.value if isinstance(k, ast.Constant) else None for k in n.value.keys]
                pick = [v for k, v in zip(keys, n.value.values) if k in sub]
                stack += pick or n.value.values
                stack.append(n.slice)
                continue
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "get"
                    and isinstance(n.func.value, ast.Dict) and sub is not None):
                d = n.func.value
                keys = [k.value if isinstance(k, ast.Constant) else None for k in d.keys]
                pick = [v for k, v in zip(keys, d.values) if k in sub]
                stack += pick or n.args[1:]
                continue
            if isinstance(n, ast.Call):
                self.io(n, env, m, events, pnames, fn)
            if isinstance(n, (ast.Name, ast.Attribute)):
                t = self.callee(n, m)
                if t:
                    refs.add((t[0].name, t[1].name))
            stack += list(ast.iter_child_nodes(n))

    def io(self, n, env, m, events, pnames, fn):
        f = n.func
        name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
        line = f"{m.path.name}:{n.lineno}"
        kw = {k.arg: k.value for k in n.keywords}

        def add(kind, expr, how):
            for v in _flat(self.ev(expr, env, m)):
                events.append((kind, v, line, how))

        recv = f.value if isinstance(f, ast.Attribute) else None
        if name == "open" and isinstance(f, ast.Name) and n.args:
            mode = n.args[1] if len(n.args) > 1 else kw.get("mode")
            mv = mode.value if isinstance(mode, ast.Constant) else "r"
            add("write" if any(c in str(mv) for c in "wax") else "read", n.args[0], "open")
        elif name == "open" and recv is not None:
            mode = n.args[0] if n.args else kw.get("mode")
            mv = mode.value if isinstance(mode, ast.Constant) else "r"
            add("write" if any(c in str(mv) for c in "wax") else "read", recv, "Path.open")
        elif name in ("glob", "rglob") and recv is not None:
            if isinstance(recv, ast.Name) and recv.id == "glob" and n.args:
                add("read", n.args[0], "glob")
            elif n.args:
                base = self.ev(recv, env, m)
                pat = self.ev(n.args[0], env, m)
                if base and base[0] == "p":
                    events.append(("read", ("p", base[1], _join(base[2], pat[1] if pat and pat[0] == "s" else "*")), line, "glob"))
                elif isinstance(recv, ast.Name) and recv.id in pnames:
                    add("read", recv, "glob")
                else:
                    events.append(("read", None, line, "glob"))
        elif name in READSELF and recv is not None:
            add("read", recv, name)
        elif name in PROBESELF and recv is not None and not (isinstance(recv, ast.Attribute) and recv.attr == "path"):
            v = self.ev(recv, env, m)
            if v and v[0] == "p":
                events.append(("probe", v, line, name))
        elif name in WRITESELF and recv is not None:
            add("write", recv, name)
        elif name in DELSELF and recv is not None:
            add("delete", recv, name)
        elif name == "rmtree" and n.args:
            add("delete", n.args[0], name)
        elif name in WRITE0 and n.args and (name not in ("save", "savez", "savez_compressed", "savetxt")
                                            or (isinstance(recv, ast.Name) and recv.id in ("np", "numpy"))):
            add("write", n.args[0], name)
        elif name in ("write_table", "write_atomic") and len(n.args) > 1:   # releases.write_atomic
            add("write", n.args[1], name)
        elif (name in ("replace", "rename") and recv is not None and len(n.args) == 1
              and (self.ev(recv, env, m) or ("",))[0] == "p"):
            add("write", n.args[0], name)
        elif name in ("copy", "copy2", "copyfile", "copytree", "replace", "rename", "move") and len(n.args) > 1 and not (recv is not None and isinstance(recv, ast.Name) and recv.id not in ("shutil", "os")):
            add("read", n.args[0], name)
            add("write", n.args[1], name)
        elif name in READ0 and n.args and name not in ("load",) or (name == "load" and isinstance(recv, ast.Name) and recv.id in ("np", "numpy") and n.args):
            kind = "probe" if name in PROBE0 else "read"
            if not (name == "dataset" and not (isinstance(recv, ast.Name) and recv.id in ("ds", "pads"))):
                add(kind, n.args[0], name)
        elif name == "write_manifest":
            out_dir = kw.get("out_dir") or (n.args[4] if len(n.args) > 4 else None)
            nm = self.ev(n.args[0], env, m) if n.args else None
            base = self.ev(out_dir, env, m) if out_dir is not None else ("p", "ROOT", "04_Results/manifests")
            if base and base[0] == "p":
                events.append(("write", ("p", base[1], _join(base[2], f"{nm[1] if nm and nm[0] == 's' else '*'}_*.json")), line, "manifest"))
            for key, kind in (("inputs", "read"), ("outputs", "write")):
                lst = kw.get(key)
                if lst is not None:
                    add(kind, lst, f"manifest {key}")
        # a local helper: walk it again with this call's arguments, so that a path built from a
        # parameter resolves (the walk without them leaves PARAM, dropped in script_events)
        t = self.callee(f, m)
        if t and self.depth < 3:
            mm, cf = t
            a = cf.args
            pos = [p.arg for p in a.posonlyargs + a.args]
            bound = {p: self.ev(x, env, m) for p, x in zip(pos, n.args) if not isinstance(x, ast.Starred)}
            bound.update({k.arg: self.ev(k.value, env, m) for k in n.keywords if k.arg})
            bound = {k: v for k, v in bound.items() if v is not None}
            if bound:
                key = (mm.name, cf.name, tuple(sorted(bound.items())), tuple(self.argv), self.top.name,
                       tuple(sorted(self.patch.items())))
                if key not in self.memo:
                    evs = []
                    self.depth += 1
                    try:
                        self.stmts(cf.body, self.params(cf, mm, bound), mm, evs, set(), set(), cf, None)
                    finally:
                        self.depth -= 1
                    self.memo[key] = [(k, v, ln, f"{h} via {cf.name}()") for k, v, ln, h in evs]
                events += self.memo[key]

    # -- a script run with argv: every function reachable from its import and main block
    def script_events(self, rel, argv, src=None):
        path = self.root / rel
        name = path.stem
        if src is not None:
            m = self.module(rel, self.code / "_heredoc.py", src)
        else:
            m = self.module(name, path) if path.parent == self.code else self.module_at(path)
        self.patch = {}
        for x in ast.walk(m.tree):     # G.OUT = OUT: G's functions see the new value at run time
            if isinstance(x, ast.Assign):
                for tg in x.targets:
                    if (isinstance(tg, ast.Attribute) and isinstance(tg.value, ast.Name)
                            and tg.value.id in m.alias):
                        v = self.ev(x.value, m.env, m)
                        if v and v[0] == "p":
                            self.patch[(m.alias[tg.value.id], tg.attr)] = v
        sub = set(a for a in argv if not a.startswith("-")) | set(argv)
        self.argv, self.top = list(argv), m
        events, refs, seen = [], set(), set()
        # import-time code of the script and of every local module it reaches, the main block
        # (following the subcommand), every function reachable from them; unittest runs every
        # test method
        mods_done = {m.name}
        self.walk_fn(None, m, events, refs)
        self.stmts(m.main, dict(m.env), m, events, refs, set(), None, sub)
        if m.name.startswith("test") or "/tests/" in str(path):
            for k in m.funcs:
                refs.add((m.name, k))
        todo = list(refs)
        while todo:
            key = todo.pop()
            if key in seen:
                continue
            seen.add(key)
            mm = self.mods[key[0]]
            if mm.name not in mods_done:
                mods_done.add(mm.name)
                self.walk_fn(None, mm, events, set())
            fn = mm.funcs.get(key[1])
            r = set()
            # the step's arguments steer only the script's own functions (main(), run(...))
            self.walk_fn(fn, mm, events, r, sub if mm is m else None)
            todo += [x for x in r if x not in seen]
        # a source line with a resolved event drops its PARAM-only ones (the walk without the
        # caller's arguments); PARAM left over is a run-time value, written "*"
        coarse = lambda v: v is None or PARAM[1] in str(v)
        fine = {(k, ln) for k, v, ln, h in events if not coarse(v)}
        out = []
        for k, v, ln, h in events:
            if coarse(v) and (k, ln) in fine:
                continue
            if v is not None:
                v = tuple(x.replace(PARAM[1], "*") if isinstance(x, str) else x for x in v)
                if v[0] == "s":    # a path given as a string: relative to the workspace root
                    s, r = v[1], str(self.root)
                    v = (("p", "ROOT", s[len(r):].strip("/")) if s.startswith(r) else ("p", "EXT", s)) \
                        if s.startswith("/") else ("p", "ROOT", s) if s and not s.startswith("*") else None
            out.append((k, v, ln, h))
        return out

    def module_at(self, path):
        key = str(path.relative_to(self.root))
        if key not in self.mods:
            self.module(key, path)
        return self.mods[key]


# ---------------------------------------------------------------- manifests
def manifests(root):
    out = {}
    for p in list((root / "04_Results").rglob("manifests/*.json")) + list((root / "05_Paper").rglob("manifests/*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        key = (Path(d.get("script") or "").name, " ".join(d.get("argv") or []))
        if key not in out or d["created_utc"] > out[key]["created_utc"]:
            out[key] = d
    return out


def manifest_paths(d, kind, root):
    rels = []
    for r in d.get(kind, []):
        p = r["path"]
        # a manifest of the workspace names workspace paths; take the part after the workspace
        m = re.search(r"/(04_Results/.*|05_Paper/.*)$", p)
        rels.append(m.group(1) if m else None)
    return [x for x in rels if x]


# ---------------------------------------------------------------- the closure check
def in_roots(rel):
    return any(rel == r or rel.startswith(r + "/") for r in ROOTS)


def analyse(root, run_all_text, keep, universe):
    scan = Scan(root)
    steps = resolve_steps(root, run_all_text)
    man = manifests(root)
    reads, writes = [], []      # (step index, pattern, line, how)
    unsure = []
    for i, st in enumerate(steps):
        for w in st.shell_writes:
            writes.append((i, w, st.name, "cp in shell"))
        for rel, argv, src in st.calls:
            d = man.get((Path(rel).name, " ".join(argv))) if src is None else None
            if d:
                reads += [(i, p, "manifest", "manifest input") for p in manifest_paths(d, "inputs", root)]
                writes += [(i, p, "manifest", "manifest output") for p in manifest_paths(d, "outputs", root)]
            try:
                evs = scan.script_events(rel, argv, src)
            except (SyntaxError, FileNotFoundError, KeyError) as e:
                unsure.append((i, f"{rel}: scan failed ({e!r})", "", "scan"))
                continue
            for kind, v, line, how in evs:
                if v is None or v[0] != "p" or v[1] == "?":
                    if kind == "read":
                        unsure.append((i, f"unresolved path ({v[2] if v else 'unknown'})", line, how))
                    continue
                if v[1] != "ROOT" or not in_roots(v[2]):
                    continue
                (writes if kind in ("write",) else reads).append((i, v[2], line, how if kind != "probe" else "probe"))
    return steps, reads, writes, unsure


def match(pat, files):
    if "*" not in pat:
        return [pat] if pat in files else []
    rx = re.compile(fnmatch.translate(pat))
    return [f for f in files if rx.match(f)]


def covers(wpat, rpat):
    """Does the write pattern cover the read pattern, with no file to go on?"""
    return fnmatch.fnmatch(rpat.replace("*", "\x00"), wpat) or fnmatch.fnmatch(rpat, wpat)


# GAP rows checked by hand: the source line, and why it is not an input
HAND_OK = {
    "make_numbers.py:1752": "record only: lists every CSV for the make_numbers manifest, which hashes what exists",
    "make_numbers.py:1753": "record only: lists every CSV for the make_numbers manifest, which hashes what exists",
}


def command_check(root, steps):
    """Each step's script exists and its arguments fit its argparse block (read, never run)."""
    out = []
    for i, st in enumerate(steps):
        for rel, argv, src in st.calls:
            if src is not None:
                continue
            path = root / rel
            if not path.is_file():
                out.append((i, rel, "script missing"))
                continue
            if "/tests/" in rel or not rel.endswith(".py"):
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            specs = []
            for c in ast.walk(tree):
                if (isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "add_argument"
                        and c.args and isinstance(c.args[0], ast.Constant)):
                    kw = {k.arg: k.value for k in c.keywords}
                    lit = lambda x: ast.literal_eval(x) if x is not None else None
                    try:
                        choices = lit(kw.get("choices"))
                    except ValueError:
                        choices = None
                    specs.append(dict(flags=[a.value for a in c.args if isinstance(a, ast.Constant)],
                                      nargs=lit(kw["nargs"]) if isinstance(kw.get("nargs"), ast.Constant) else None,
                                      store=isinstance(kw.get("action"), ast.Constant) and "store_" in kw["action"].value,
                                      choices=choices))
            if not specs:
                uses = sorted({ast.unparse(x) for x in ast.walk(tree) if isinstance(x, ast.Subscript)
                               and ast.unparse(x.value) == "sys.argv"})
                if argv or uses:
                    out.append((i, rel, f"no argparse; arguments {argv} against {', '.join(uses) or 'no sys.argv use'}: look by hand"))
                continue
            pos = [s for s in specs if not s["flags"][0].startswith("-")]
            opt = {f: s for s in specs if s["flags"][0].startswith("-") for f in s["flags"]}
            k, got = 0, []
            while k < len(argv):
                a = argv[k]
                if a.startswith("-"):
                    s = opt.get(a)
                    if s is None:
                        out.append((i, rel, f"unknown option {a}"))
                        k += 1
                        continue
                    if s["store"]:
                        k += 1
                        continue
                    vals = []
                    k += 1
                    while k < len(argv) and not argv[k].startswith("-") and (s["nargs"] in ("*", "+") or not vals):
                        vals.append(argv[k])
                        k += 1
                    if not vals and s["nargs"] not in ("*", "?"):
                        out.append((i, rel, f"option {a} without a value"))
                    for v in vals:
                        if s["choices"] and v not in s["choices"] and "*" not in v:
                            out.append((i, rel, f"{a} {v} not in {s['choices']}"))
                else:
                    got.append(a)
                    k += 1
            j = 0
            for s in pos:
                if s["nargs"] in ("*", "+"):
                    take, got_rest = got[j:], []
                    j = len(got)
                elif s["nargs"] == "?":
                    take = got[j:j + 1]
                    j += len(take)
                else:
                    take = got[j:j + 1]
                    if not take:
                        out.append((i, rel, f"positional {s['flags'][0]} missing"))
                    j += 1
                for v in take:
                    if s["choices"] and v not in s["choices"] and "*" not in v:
                        out.append((i, rel, f"{s['flags'][0]} {v} not in {s['choices']}"))
            if j < len(got):
                out.append((i, rel, f"extra arguments {got[j:]}"))
    return out


def classify(steps, reads, writes, unsure, keep, universe):
    kept = lambda f: any(f.startswith(k) for k in keep)
    files = sorted(universe)
    writer = {}            # file -> earliest step writing it
    wpats = []
    for i, pat, line, how in writes:
        wpats.append((i, pat))
        for f in match(pat, files):
            writer[f] = min(writer.get(f, 10 ** 6), i)
    rows = []
    seen = set()
    for i, pat, line, how in reads:
        if (i, pat) in seen:
            continue
        seen.add((i, pat))
        fs = match(pat, files)
        if fs:
            stat = {}
            for f in fs:
                if kept(f):
                    s = "OK kept"
                elif f not in writer and line in HAND_OK:
                    s = "OK hand-checked"
                elif f not in writer:
                    s = "GAP"
                elif writer[f] < i:
                    s = "OK earlier"
                elif writer[f] == i:
                    s = "own"
                else:
                    s = "ORDER"
                stat.setdefault(s, []).append(f)
            for s, fl in stat.items():
                ws = sorted({steps[writer[f]].name for f in fl if f in writer})
                rows.append(dict(step=i, name=steps[i].name, status=s, pattern=pat, n=len(fl),
                                 example=fl[0], writer=", ".join(ws[:3]), line=line, how=how))
        else:
            earlier = [j for j, w in wpats if covers(w, pat) and j < i]
            own = [j for j, w in wpats if covers(w, pat) and j == i]
            later = [j for j, w in wpats if covers(w, pat) and j > i]
            s = ("OK kept" if kept(pat) else "OK earlier" if earlier else "own" if own
                 else "probe, no file" if how == "probe" else "ORDER" if later else "unsure")
            js = earlier or own or later
            rows.append(dict(step=i, name=steps[i].name, status=s, pattern=pat, n=0, example="",
                             writer=", ".join(sorted({steps[j].name for j in js})[:3]), line=line, how=how))
    for i, what, line, how in unsure:
        # a known file name under an unknown folder: what the files of that name in the result
        # folders would give. Still "unsure": the folder may be another one (Datasets, a cache).
        pat = re.match(r"unresolved path \((.*)\)$", what)
        pat = pat.group(1) if pat else "unknown"
        note = "no name known"
        if pat not in ("unknown", "*", "*/*") and not pat.endswith("/*"):
            fs = match(pat if pat.startswith("*") else "*/" + pat, files)
            st = {"kept" if kept(f) else "GAP" if f not in writer else "earlier" if writer[f] < i
                  else "own" if writer[f] == i else "ORDER" for f in fs}
            note = ("no file of that name in the result folders" if not fs else
                    f"{len(fs)} files of that name, all written earlier or kept" if st <= {"kept", "earlier"}
                    else f"{len(fs)} files of that name: " + ", ".join(sorted(st)))
        rows.append(dict(step=i, name=steps[i].name, status="unsure", pattern=what, n=0, example="",
                         writer=note, line=line, how=how))
    return rows, writer


def universe_of(root):
    def ls(*a):
        r = subprocess.run(["git", "-C", str(root), "ls-files", *a, "--", *ROOTS],
                           capture_output=True, text=True, check=True)
        return r.stdout.splitlines()
    return set(ls()) | set(ls("--others"))


def clone_check(clone, steps, writer):
    """Files the clone's finished steps wrote again, against the writers the scan found."""
    done = {p.stem for p in (clone / "04_Results/freeze/steps").glob("*.done")}
    idx = {s.name: i for i, s in enumerate(steps)}
    cleared = (clone / "04_Results/freeze/cleared.txt").read_text().split()
    back = [f for f in cleared if (clone / f).is_file()]
    missed = [f for f in back if f not in writer and "/manifests/" not in f]
    wrong = [f for f in back if f in writer and steps[writer[f]].name not in done]
    pred = [f for f, j in writer.items() if steps[j].name in done and f in cleared
            and not (clone / f).is_file() and "/manifests/" not in f]
    return dict(done=len(done), back=len(back), missed=missed, later=wrong, predicted_absent=pred,
                last_done=max((idx[d] for d in done if d in idx), default=-1))


def regen_check(root, keep, writer, writes):
    """Committed files the clear removes and no step writes: the last step (regen) would fail."""
    r = subprocess.run(["git", "-C", str(root), "ls-files", "--", *ROOTS], capture_output=True,
                       text=True, check=True)
    tracked = [f for f in r.stdout.splitlines() if not any(f.startswith(k) for k in keep)]
    stamp = re.compile(r"_\d{8}T\d{6}Z\.json$")
    mpats = [w for _, w, _, _ in writes if "manifests/" in w]
    miss = []
    for f in tracked:
        if "/manifests/" in f and stamp.search(f):
            name = stamp.sub("_20260101T000000Z.json", Path(f).name)
            if not any(fnmatch.fnmatch(name, w.rsplit("/", 1)[-1]) for w in mpats):
                miss.append(f)
        elif f not in writer:
            miss.append(f)
    return len(tracked), miss


# ---------------------------------------------------------------- report
def report(rows, steps, clone_res, out, regen=None, cmds=()):
    import collections
    bad = [r for r in rows if r["status"] in ("GAP", "ORDER", "unsure")]
    own = [r for r in rows if r["status"] == "own"]
    cnt = collections.Counter(r["status"] for r in rows)
    L = ["# Freeze preflight report (generated by 03_Code/freeze_preflight.py)", "",
         f"{len(steps)} steps in run_all.sh. Read patterns by status: "
         + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())) + ".", "",
         "GAP: no step writes it and KEEP lacks it. ORDER: only a later step writes it. unsure: "
         "the scan could not resolve the path, or it matches no file and no write; look by hand.",
         ""]
    if clone_res:
        c = clone_res
        L += [f"Clone check: {c['done']} steps done; {c['back']} cleared files written again. Of "
              f"those, the scan names no writer for {len(c['missed'])} (writes the scan misses) "
              f"and a step not yet done for {len(c['later'])}; it predicts {len(c['predicted_absent'])} "
              "files from done steps that the clone does not hold.", ""]
        for k in ("missed", "later", "predicted_absent"):
            for f in c[k][:15]:
                L.append(f"- {k}: {f}")
        L.append("")
    if regen is not None:
        n, miss = regen
        L += [f"Regen check: {n} committed files are cleared at the start; the scan finds no writer "
              f"for {len(miss)} (the last step, freeze_clear.py --check, fails on any not written again).", ""]
        L += [f"- not written again: {f}" for f in miss] + [""]
    L += [f"Command check (each script exists, its arguments fit its argparse block; read, not run): "
          f"{len(cmds)} findings.", ""]
    L += [f"- step {i + 1} {steps[i].name}: {rel}: {what}" for i, rel, what in cmds] + [""]
    hand = sorted({(r["line"], r["pattern"]) for r in rows if r["status"] == "OK hand-checked"})
    L += [f"- hand-checked, not a gap: {ln} `{pt}`: {HAND_OK[ln]}" for ln, pt in hand] + ([""] if hand else [])
    groups = {}
    for r in bad:
        g = groups.setdefault((r["status"], r["pattern"], r["line"], r["how"]), dict(r, steps=[]))
        g["steps"].append(r["step"])
    L += ["## Rows to look at (GAP, ORDER, unsure), one row per source line", "",
          "| First step | Steps | Status | Path or pattern | Files | Writer | Where | How |",
          "| - | - | - | - | - | - | - | - |"]
    for g in sorted(groups.values(), key=lambda g: (min(g["steps"]), g["status"], g["line"])):
        first = min(g["steps"])
        L.append(f"| {first + 1} {steps[first].name} | {len(set(g['steps']))} | {g['status']} | `{g['pattern']}` | "
                 f"{g['n']} | {g['writer']} | {g['line']} | {g['how']} |")
    L += ["", "## Own outputs read back (A3: a partial file from a killed step could be reused)", "",
          "| # | Step | Path or pattern | Files | Where | How |", "| - | - | - | - | - | - |"]
    for r in sorted(own, key=lambda r: r["step"]):
        L.append(f"| {r['step'] + 1} | {r['name']} | `{r['pattern']}` | {r['n']} | {r['line']} | {r['how']} |")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return cnt, bad


# ---------------------------------------------------------------- self-check on a toy workspace
TOY_RUN = """\
PY=.venv/bin/python
step a    $PY 03_Code/a.py
for x in one two; do step b_$x $PY 03_Code/b.py $x; done
if [ "$RP" -eq 5 ]; then
  step c    $PY 03_Code/c.py go
fi
"""
TOY_A = """\
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "04_Results" / "toy"
def save(df, path):
    df.to_csv(path)
if __name__ == "__main__":
    save(None, OUT / "a.csv")
"""
TOY_B = """\
import sys
import pandas as pd
import a as A
def load(name):
    return pd.read_csv(A.OUT / f"{name}.csv")
def main(w):
    load("a"); load("missing"); load("c")
    pd.read_csv(A.OUT / "keep.csv")
    (A.OUT / f"b_{w}.csv").write_text("x")
    R.write_atomic(pd.DataFrame().to_csv, A.OUT / f"w_{w}.csv", index=False)
if __name__ == "__main__":
    main(sys.argv[1])
"""
TOY_C = """\
import argparse
from a import OUT
def go():
    (OUT / "c.csv").write_text("x")
def other():
    (OUT / "never.csv").read_text()
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what"); a = ap.parse_args()
    {"go": go, "other": other}[a.what]()
"""


def selftest():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "03_Code").mkdir()
        (root / "04_Results/toy").mkdir(parents=True)
        for n, t in (("a", TOY_A), ("b", TOY_B), ("c", TOY_C)):
            (root / f"03_Code/{n}.py").write_text(t)
        for f in ("a", "keep", "c", "b_one"):
            (root / f"04_Results/toy/{f}.csv").write_text("x")
        uni = {f"04_Results/toy/{f}.csv" for f in ("a", "keep", "c", "b_one")}
        steps, reads, writes, uns = analyse(root, TOY_RUN, ["04_Results/toy/keep"], uni)
        assert [s.name for s in steps] == ["a", "b_one", "b_two", "c"], [s.name for s in steps]
        rows, _ = classify(steps, reads, writes, uns, ["04_Results/toy/keep"], uni)
        got = {(r["name"], r["pattern"].rsplit("/", 1)[-1]): r["status"] for r in rows}
        want = {("b_one", "a.csv"): "OK earlier", ("b_one", "missing.csv"): "unsure",
                ("b_one", "c.csv"): "ORDER", ("b_one", "keep.csv"): "OK kept"}
        for k, v in want.items():
            assert got.get(k) == v, (k, got.get(k), got)
        assert not any(k[1] == "never.csv" for k in got), "subcommand not followed"
        # the helper save(df, path) carries the write of a.csv to step a
        assert any(w[0] == 0 and w[1].endswith("a.csv") for w in writes), writes
        # releases.write_atomic(write, path) writes path
        assert any(w[0] == 1 and w[1].endswith("w_*.csv") and w[3] == "write_atomic" for w in writes), writes
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clone", type=Path, help="a freeze clone, to measure the writes the scan misses")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE.parent / "00_Plan" / "Freeze_Preflight_Report.md")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    sys.path.insert(0, str(HERE))
    from freeze_clear import KEEP
    root = HERE.parent
    uni = universe_of(root)
    steps, reads, writes, uns = analyse(root, (HERE / "run_all.sh").read_text(), KEEP, uni)
    rows, writer = classify(steps, reads, writes, uns, KEEP, uni)
    cres = clone_check(a.clone.resolve(), steps, writer) if a.clone else None
    regen = regen_check(root, KEEP, writer, writes)
    cmds = command_check(root, steps)
    cnt, bad = report(rows, steps, cres, a.out, regen, cmds)
    print(f"{len(steps)} steps; " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items()))
          + f"; report {a.out}")
    return 1 if any(r["status"] in ("GAP", "ORDER") for r in bad) else 0


if __name__ == "__main__":
    sys.exit(main())
