"""
flowalign: a command line wrapper around the measurement instrument (instrument.py, Phase 3).

It takes the flow records that two or more published releases export for the same traffic
and does what the paper's instrument does with them, and nothing else:

    conversations   records are blocked on the unordered endpoint pair plus protocol and split
                    where a gap of more than T seconds opens (instrument.build_conversations)
    pairs           record to record pairing between every two releases inside a conversation
                    (instrument.pair_arms)
    cardinality     per conversation, 1:1, n:1, 1:n, n:m, a_only or b_only (instrument.cardinality)

The alignment and grouping code is imported from instrument.py and releases.py unchanged. No
label, schedule or ground truth is applied: this is the part of the instrument that needs no
benchmark side files, so it runs on release files alone.

    python 03_Code/flowalign.py align --arm lycos=A.csv --arm nfs2023_nte=B.csv --out OUT
    python 03_Code/flowalign.py selftest                  fixture in 03_Code/flowalign_fixture/
    python 03_Code/flowalign.py manifest DIR              write DIR/SHA256SUMS
    python 03_Code/flowalign.py verify DIR/SHA256SUMS     check files against it
    python 03_Code/flowalign.py verify --data DATASETS    every input file of the freeze, by SHA-256
    python 03_Code/flowalign.py fetch --list              published files this tool can fetch
    python 03_Code/flowalign.py fetch crisis2022/Exp_RPD/Monday --dest DIR

Arm names are the keys of releases.RELEASES (lycos, nfs2023_nte, nfs2023_te, wtmc2021,
crisis2022_rpd, bccc2017, cic_original, cic_unsw, nf_unsw_v3, unsw_original); each file is read by
that release's loader in releases.py, so it must be in the release's own published format. All
arms must belong to one benchmark. unsw_original also needs NUSW-NB15_features.csv under NIDS_DATA
(releases.unsw_names). Give an arm twice to pass several files (the CIC original comes in
several files per day). Files are expected to cover the same day; the tool does not cut by day.

Exit codes: 0 ok, 1 a check failed (checksum, expected output, blob id), 2 bad input or usage.
Output times are rounded to the millisecond so that the expected files do not depend on the
platform's float printing.
"""
import argparse
import hashlib
import itertools
import json
import re
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIXTURE = HERE / "flowalign_fixture"
FIXTURE_ARMS = {"lycos": "lycos_synth.csv", "nfs2023_nte": "nfs2023_nte_synth.csv",
                "wtmc2021": "wtmc2021_synth.csv"}
SUMS = "SHA256SUMS"
EXPECTED_FILES = ["conversations.csv", "pairs.csv", "pair_summary.csv"]
FETCH_SCRIPT = HERE / "fetch_crisis2022.sh"
INPUT_HASHES = ROOT / "04_Results" / "freeze" / "input_hashes.csv"


class Usage(Exception):
    """Bad input or usage (exit 2)."""


# ---------------------------------------------------------------------------
# checksums

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cmd_manifest(a):
    d = Path(a.dir)
    if not d.is_dir():
        raise Usage(f"not a folder: {d}")
    out = d / SUMS
    if out.exists() and not a.force:
        raise Usage(f"{out} exists; pass --force to replace it")
    skip = {SUMS, "README.md"}
    files = sorted(p for p in d.rglob("*") if p.is_file() and p.name not in skip
                   and "__pycache__" not in p.parts)
    if not files:
        raise Usage(f"no files under {d}")
    lines = [f"{sha256(p)}  {p.relative_to(d).as_posix()}" for p in files]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(lines)} files)")
    return 0


def check_sums(sums_path, quiet=False):
    """Check every file of a sha256sum style list; returns the number of bad entries."""
    sums_path = Path(sums_path)
    if not sums_path.is_file():
        raise Usage(f"no checksum file: {sums_path}")
    base = sums_path.parent
    bad = n = 0
    for k, line in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        m = re.fullmatch(r"([0-9a-f]{64})  (\S.*)", line)
        if not m:
            raise Usage(f"{sums_path}:{k}: not a 'hash  path' line")
        want, rel = m.groups()
        parts = Path(rel).parts
        if Path(rel).is_absolute() or ".." in parts:
            raise Usage(f"{sums_path}:{k}: path leaves the folder: {rel}")
        n += 1
        bad += check_one(base / rel, want, rel, quiet)
    if n == 0:
        raise Usage(f"{sums_path} lists no files")
    return bad


def check_one(p, want, rel, quiet=False):
    """Print OK, MISSING or MISMATCH for one file; returns 1 when it is not OK."""
    status = "MISSING" if not p.is_file() else "MISMATCH" if sha256(p) != want else "OK"
    if not quiet or status != "OK":
        print(f"{status:9s} {rel}")
    return int(status != "OK")


def check_data(data, hashes=INPUT_HASHES, quiet=True):
    """Check a dataset folder against the SHA-256 of every input the freeze read
    (04_Results/freeze/input_hashes.csv); symlinked inputs carry no hash and are skipped."""
    import csv
    data, hashes = Path(data), Path(hashes)
    if not data.is_dir():
        raise Usage(f"not a folder: {data}")
    if not hashes.is_file():
        raise Usage(f"no input hash list: {hashes}")
    # .git internals of the authors' repositories differ between any two clones; skip them
    rows = [r for r in csv.DictReader(open(hashes, encoding="utf-8"))
            if r["sha256"] and ".git" not in Path(r["path"]).parts]
    for r in rows:
        if Path(r["path"]).is_absolute() or ".." in Path(r["path"]).parts:
            raise Usage(f"{hashes}: path leaves the folder: {r['path']}")
    bad = sum(check_one(data / r["path"], r["sha256"], r["path"], quiet) for r in rows)
    print(f"{len(rows) - bad} of {len(rows)} inputs match")
    return bad


def cmd_verify(a):
    if (a.sums is None) == (a.data is None):
        raise Usage("give a SHA256SUMS file or --data DIR")
    bad = check_sums(a.sums) if a.sums else check_data(a.data)
    print("all files match" if not bad else f"{bad} file(s) do not match")
    return 1 if bad else 0


# ---------------------------------------------------------------------------
# align

def _benchmark_of(arms):
    import instrument as I
    known = {x for b in I.BENCHMARKS.values() for x in b["arms"]}
    unknown = [x for x in arms if x not in known]
    if unknown:
        raise Usage(f"unknown arm(s) {unknown}; choose from {sorted(known)}")
    common = [b for b, c in I.BENCHMARKS.items() if all(x in c["arms"] for x in arms)]
    if not common:
        raise Usage(f"arms {sorted(arms)} do not belong to one benchmark")
    return common[0]


def load_records(arm_files):
    import numpy as np
    import pandas as pd
    import instrument as I
    import releases as R
    parts = []
    for arm in sorted(arm_files):      # sorted, so the result does not depend on argument order
        for f in arm_files[arm]:
            try:
                raw = R.load_keys(arm, f, extra=True)
            except FileNotFoundError as e:
                raise Usage(f"{arm}: {e.filename or f} not found "
                            "(unsw_original needs NUSW-NB15_features.csv under NIDS_DATA)")
            except (KeyError, ValueError) as e:
                raise Usage(f"{arm}: {f.name} is not in the published format of this release "
                            f"({type(e).__name__}: {e})")
            df = I.normalise(raw, arm)
            if len(df) == 0:
                raise Usage(f"{arm}: {f.name} holds no records")
            if df["t0"].isna().any():
                raise Usage(f"{arm}: {int(df['t0'].isna().sum())} record(s) of {f.name} have "
                            "no readable start time")
            df.insert(0, "row", np.arange(len(df), dtype=np.int64))
            df.insert(0, "file", f.name)
            df.insert(0, "arm", arm)
            parts.append(df)
    return I.add_keys(pd.concat(parts, ignore_index=True))


def align(arm_files, gap):
    """Conversations, record pairs and a pair summary for the given release files."""
    import numpy as np
    import pandas as pd
    import instrument as I
    bench = _benchmark_of(list(arm_files))
    rec = load_records(arm_files)
    arms = list(rec["arm"].cat.categories)
    defining = [x for x in arms if x in I.BENCHMARKS[bench]["defining"]]
    if not defining:
        raise Usage("every given arm is mapped onto conversations, none defines them; "
                    "add a release with a finer clock")
    conv, table, stats = I.build_conversations(rec, gap, defining)
    rec["conv"] = conv
    rec["rev"] = I.reversed_flag(rec, conv, table)
    file_, row_ = rec["file"].astype(str).to_numpy(), rec["row"].to_numpy()
    pair_frames, summary = [], []
    counts = rec["arm"].astype(str).value_counts()
    for a, b in itertools.combinations(arms, 2):
        p, _ = I.pair_arms(rec, conv, a, b)
        ia, ib = p["ia"].to_numpy(), p["ib"].to_numpy()
        pf = pd.DataFrame({"arm_a": a, "file_a": file_[ia], "row_a": row_[ia],
                           "arm_b": b, "file_b": file_[ib], "row_b": row_[ib],
                           "conv": conv[ia], "ov": p["ov"].to_numpy()})
        pair_frames.append(pf.sort_values(["row_a", "row_b"], kind="mergesort"))
        card = pd.Series(I.cardinality(table, a, b)).value_counts()
        row = {"arm_a": a, "arm_b": b, "pairs": len(p), "records_a": int(counts[a]),
               "records_b": int(counts[b]),
               "paired_share_a": round(len(p) / counts[a], 6),
               "paired_share_b": round(len(p) / counts[b], 6)}
        for col, name in (("c_1to1", "1:1"), ("c_nto1", "n:1"), ("c_1ton", "1:n"),
                          ("c_ntom", "n:m"), ("c_a_only", "a_only"), ("c_b_only", "b_only")):
            row[col] = int(card.get(name, 0))
        summary.append(row)
    pairs = pd.concat(pair_frames, ignore_index=True) if pair_frames else pd.DataFrame(
        columns=["arm_a", "file_a", "row_a", "arm_b", "file_b", "row_b", "conv", "ov"])
    keep = ["conv", "key_str", "proto", "a_ip", "a_port", "b_ip", "b_port", "cs", "ce"] + \
        [f"n_{x}" for x in arms] + ["n_arms", "in_all", "in_all_defining"]
    conversations = table[keep].copy()
    conversations["key_str"] = conversations["key_str"].astype(str)
    records = rec[["arm", "file", "row", "conv", "rev", "src", "sport", "dst", "dport", "proto",
                   "t0", "t1", "bytes", "label"]].copy()
    records["arm"] = records["arm"].astype(str)
    records["file"] = records["file"].astype(str)
    records = records.sort_values(["arm", "file", "row"], kind="mergesort")
    return dict(records=records, conversations=conversations, pairs=pairs,
                pair_summary=pd.DataFrame(summary)), dict(
        benchmark=bench, arms=arms, defining=defining, gap_seconds=gap,
        n_records=len(rec), n_conversations=len(table),
        nondefining_mapped=stats["n_mapped"], nondefining_unmapped=stats["n_unmapped"],
        nondefining_ambiguous=stats["n_ambiguous"])


def write_tables(tables, out):
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False, float_format="%.3f", lineterminator="\n")


def cmd_align(a):
    arm_files = {}
    for spec in a.arm:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            raise Usage(f"--arm wants NAME=PATH, got {spec!r}")
        p = Path(path)
        if not p.is_file():
            raise Usage(f"{name}: no such file: {p}")
        arm_files.setdefault(name, []).append(p)
    if len(arm_files) < 2:
        raise Usage("give at least two different releases with --arm")
    if a.gap <= 0:
        raise Usage("--gap must be positive")
    out = Path(a.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise Usage(f"{out} exists and is not an empty folder")
    tables, info = align(arm_files, a.gap)
    write_tables(tables, out)
    import numpy as np
    import pandas as pd
    import instrument as I
    info["inputs"] = {n: [{"file": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)}
                          for p in ps] for n, ps in sorted(arm_files.items())}
    info["tool"] = {"command": sys.argv[1:], "python": sys.version.split()[0],
                    "pandas": pd.__version__, "numpy": np.__version__,
                    "pair_tolerance_seconds": I.PAIR_TOL, "candidate_cap": I.CAND_CAP}
    (out / "run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    s = tables["pair_summary"]
    print(f"{info['n_records']} records, {info['n_conversations']} conversations, "
          f"{int(s['pairs'].sum())} pairs over {len(s)} release pair(s); written to {out}")
    return 0


# ---------------------------------------------------------------------------
# selftest

def cmd_selftest(a):
    fixture = Path(a.fixture)
    expected = Path(a.expected) if a.expected else fixture / "expected"
    sums = fixture / SUMS
    if not sums.is_file():
        print(f"FAIL: {sums} is missing; write it once with: flowalign.py manifest {fixture}")
        return 1
    bad = check_sums(sums, quiet=True)
    if bad:
        print(f"FAIL: {bad} fixture file(s) differ from {SUMS}")
        return 1
    arm_files = {n: [fixture / f] for n, f in FIXTURE_ARMS.items()}
    for ps in arm_files.values():
        for p in ps:
            if not p.is_file():
                raise Usage(f"fixture file missing: {p}")
    tables, info = align(arm_files, 15)
    fails = 0
    with tempfile.TemporaryDirectory() as tmp:
        write_tables({k: tables[k] for k in ("conversations", "pairs", "pair_summary")}, Path(tmp))
        for name in EXPECTED_FILES:
            want_p = expected / name
            if not want_p.is_file():
                raise Usage(f"expected file missing: {want_p}")
            got, want = (Path(tmp) / name).read_text(), want_p.read_text()
            if got == want:
                print(f"OK        {name}")
            else:
                fails += 1
                print(f"DIFFERS   {name}")
                g, w = got.splitlines(), want.splitlines()
                for k in range(max(len(g), len(w))):
                    gl = g[k] if k < len(g) else "<none>"
                    wl = w[k] if k < len(w) else "<none>"
                    if gl != wl:
                        print(f"  line {k + 1}\n    got:      {gl}\n    expected: {wl}")
    print("selftest passed" if not fails else f"selftest FAILED ({fails} file(s))")
    return 1 if fails else 0


# ---------------------------------------------------------------------------
# fetch: published files, checked against the repository's own blob ids

def catalogue():
    """crisis2022/<variant>/<day> -> dict(url, blob, dest, bytes, sha256). Blob ids come from
    fetch_crisis2022.sh (commit c4aa1f3 of gitlab.inria.fr/mlanvin/crisis2022), sizes and
    SHA-256 from 04_Results/freeze/input_hashes.csv where the file is listed there."""
    if not FETCH_SCRIPT.is_file():
        raise Usage(f"{FETCH_SCRIPT} not found")
    text = FETCH_SCRIPT.read_text(encoding="utf-8")
    m = re.search(r'^RAW="([^"]+)"', text, re.M)
    if not m:
        raise Usage(f"no RAW url in {FETCH_SCRIPT}")
    raw = m.group(1)
    known = {}
    if INPUT_HASHES.is_file():
        import csv
        for r in csv.DictReader(open(INPUT_HASHES, encoding="utf-8")):
            if r["sha256"] and not r["link_to"]:
                known[r["path"]] = (int(float(r["bytes"])), r["sha256"])
    items = {}
    for v, day, blob in re.findall(r"^(Exp_[A-Za-z]+) ([A-Z][a-z]+day) ([0-9a-f]{40})$",
                                   text, re.M):
        rel = f"CRiSIS2022_{v[4:]}/{day}-WorkingHours.csv"
        size, sha = known.get(rel, (None, None))
        items[f"crisis2022/{v}/{day}"] = dict(url=f"{raw}/{v}/{day}-WorkingHours.csv",
                                              blob=blob, dest=rel, bytes=size, sha256=sha)
    return items


def git_blob_id(path):
    h = hashlib.sha1(b"blob %d\0" % Path(path).stat().st_size)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verified(path, item):
    if git_blob_id(path) != item["blob"]:
        return False
    return item["sha256"] is None or sha256(path) == item["sha256"]


def cmd_fetch(a):
    cat = catalogue()
    if a.list or not a.item:
        for k, v in cat.items():
            size = f"{v['bytes'] / 2**20:7.1f} MB" if v["bytes"] else "   size ?"
            print(f"{k:28s} {size}  -> {v['dest']}")
        return 0
    if not a.dest:
        raise Usage("--dest DIR is required")
    bad = [k for k in a.item if k not in cat]
    if bad:
        raise Usage(f"not in the catalogue: {bad}; see --list")
    failed = 0
    for key in a.item:
        item = cat[key]
        dest = Path(a.dest) / item["dest"]
        if dest.is_symlink() or (dest.exists() and not dest.is_file()):
            raise Usage(f"{dest} is a link or not a file; not touching it")
        if dest.is_file():
            if verified(dest, item):
                print(f"ok (present) {dest}")
                continue
            raise Usage(f"{dest} exists but does not match the published file; "
                        "move it away first (nothing was deleted)")
        _, variant, day = key.split("/")
        url = (f"{a.base_url.rstrip('/')}/{variant}/{day}-WorkingHours.csv" if a.base_url
               else item["url"])
        size = f"{item['bytes'] / 2**20:.0f} MB" if item["bytes"] else "unknown size"
        print(f"{'would fetch' if a.dry_run else 'fetching'} {key} ({size})\n  from {url}\n"
              f"  to   {dest}")
        if a.dry_run:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        if item["bytes"]:
            free = shutil.disk_usage(dest.parent).free
            if free < item["bytes"] * 1.1:
                raise Usage(f"only {free / 2**20:.0f} MB free under {dest.parent}, "
                            f"need {item['bytes'] * 1.1 / 2**20:.0f} MB")
        part = dest.with_name(dest.name + ".part")
        ok = False
        for k in range(1, a.tries + 1):
            try:
                with urllib.request.urlopen(url, timeout=60) as resp, open(part, "wb") as f:
                    for block in iter(lambda: resp.read(1 << 20), b""):
                        f.write(block)
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                print(f"  attempt {k}: download failed: {e}")
                continue
            if verified(part, item):
                part.replace(dest)
                print(f"  ok (attempt {k}) {dest.stat().st_size} bytes, blob id and "
                      f"{'SHA-256' if item['sha256'] else 'no SHA-256 listed'} checked")
                ok = True
                break
            print(f"  attempt {k}: blob id is {git_blob_id(part)}, published {item['blob']}")
        part.unlink(missing_ok=True)
        if not ok:
            print(f"FAILED {key}; nothing kept")
            failed += 1
    return 1 if failed else 0


# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(prog="flowalign", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("align", help="conversations and record pairs for release files")
    p.add_argument("--arm", action="append", required=True, metavar="NAME=PATH")
    p.add_argument("--out", required=True, help="new or empty folder")
    p.add_argument("--gap", type=float, default=None,
                   help="conversation gap T in seconds (default: the study's 15)")
    p.set_defaults(fn=cmd_align)
    p = sub.add_parser("selftest", help="run the synthetic fixture and compare with expected/")
    p.add_argument("--fixture", default=str(FIXTURE))
    p.add_argument("--expected", default=None)
    p.set_defaults(fn=cmd_selftest)
    p = sub.add_parser("manifest", help="write DIR/SHA256SUMS")
    p.add_argument("dir")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_manifest)
    p = sub.add_parser("verify", help="check files against a SHA256SUMS file, or a dataset "
                       "folder against every input of the freeze (--data)")
    p.add_argument("sums", nargs="?")
    p.add_argument("--data", help="dataset folder, laid out as NIDS_DATA")
    p.set_defaults(fn=cmd_verify)
    p = sub.add_parser("fetch", help="download one published file and check it")
    p.add_argument("item", nargs="*", help="e.g. crisis2022/Exp_RPD/Monday")
    p.add_argument("--dest")
    p.add_argument("--list", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--tries", type=int, default=3)
    p.add_argument("--base-url", help="replace the published .../Labels url (testing)")
    p.set_defaults(fn=cmd_fetch)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(HERE))
    try:
        if a.cmd == "align" and a.gap is None:
            import instrument as I
            a.gap = float(I.DEFAULT_T)
        return a.fn(a)
    except Usage as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
