"""
Restore the two author repositories that the RQ5 per-flow rebuilds read (phase8_flow.py,
phase8_conv.py), after the Datasets folder was lost (00_Plan/Recovery_and_Revision_Plan_30Nov2026.md):

  LYCOS-IDS2017_GitHubMirror/   official repository maupiti-git.univ-lemans.fr/lycos/lycos-ids2017
                                 (create_datasets.py is read for R1)
  _downloads/crisis2022_extra/repo/Performance_Evaluation/
                                 gitlab.inria.fr/mlanvin/crisis2022 at commit c4aa1f3, the commit of
                                 fetch_crisis2022.sh (the reordered notebook is read for R3)

Every file is checked against its SHA-256 in 04_Results/freeze/input_hashes.csv; a file that does
not match is deleted and reported. A file already present with the right hash is skipped. Only
working-tree files are fetched: the .git internals of the October checkout, and our own download
logs and scripts in _downloads, cannot be re-fetched and are not needed by any script.

    .venv/bin/python 03_Code/fetch_author_repos.py [--skip-large] [--only PREFIX]
                                                                (NIDS_DATA overrides Datasets)

--skip-large leaves out files over 100 MB (the five pcap_lycos CSVs, 1.4 GB, which no script reads).
The LYCOS server was slow on 1 Dec 2026 (about 30 KB/s); --only _downloads fetches the CRiSIS files
first. Five LYCOS files of the October copy (README.md, analysis.py, LycoSTand_features.pdf and the
two metrics .xls) match no file on the official master branch; no script reads them.
"""
import argparse
import csv
import hashlib
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("NIDS_DATA", "/home/sudipta/Research/AI-Driven Cyber Threat Detection "
                                       "and Log Analysis/Datasets"))
HASHES = ROOT / "04_Results" / "freeze" / "input_hashes.csv"
LYCOS = "https://maupiti-git.univ-lemans.fr/lycos/lycos-ids2017"
CRISIS = "https://gitlab.inria.fr/mlanvin/crisis2022/-/raw/c4aa1f3ded78848185f699b88e8a9b70bebdd363/"
SOURCES = {   # local prefix -> list of URL prefixes to try, in order
    "LYCOS-IDS2017_GitHubMirror/": [LYCOS + "/raw/master/", LYCOS + "/media/branch/master/"],
    "_downloads/crisis2022_extra/repo/Performance_Evaluation/": [CRISIS + "Performance_Evaluation/"],
}
LARGE = 100 * 2 ** 20


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2 ** 20), b""):
            h.update(block)
    return h.hexdigest()


def wanted():
    for r in csv.DictReader(open(HASHES)):
        for prefix, urls in SOURCES.items():
            rel = r["path"][len(prefix):]
            if r["path"].startswith(prefix) and "/.git/" not in "/" + rel and not r["link_to"]:
                yield r["path"], rel, int(float(r["bytes"])), r["sha256"], urls


def fetch(dest, rel, want, urls):
    tmp = dest.with_name(dest.name + ".part")
    for u in urls:
        try:
            with urllib.request.urlopen(u + urllib.request.quote(rel), timeout=60) as resp, \
                    open(tmp, "wb") as f:
                for block in iter(lambda: resp.read(2 ** 20), b""):
                    f.write(block)
        except (urllib.error.URLError, TimeoutError) as e:
            last = f"{u}: {e}"
            continue
        if sha256(tmp) == want:
            tmp.replace(dest)
            return "fetched"
        last = f"{u}: hash differs"
    tmp.unlink(missing_ok=True)
    return f"FAILED ({last})"


def main(skip_large, only):
    bad = 0
    for path, rel, size, want, urls in wanted():
        if only and not path.startswith(only):
            continue
        dest = DATA / path
        if dest.is_file() and sha256(dest) == want:
            print(f"ok (present) {path}")
            continue
        if skip_large and size > LARGE:
            print(f"skipped (large, {size / 2 ** 20:.0f} MB) {path}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        status = fetch(dest, rel, want, urls)
        bad += status.startswith("FAILED")
        print(f"{status} {path}", flush=True)
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-large", action="store_true")
    ap.add_argument("--only", help="fetch only paths starting with this prefix, e.g. _downloads")
    a = ap.parse_args()
    sys.exit(1 if main(a.skip_large, a.only) else 0)
