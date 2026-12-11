"""
Does flowalign (the command line tool) give what the frozen instrument gives? Run on every
UNSW-NB15 release file, whose three releases all define conversations and whose two capture days
are weeks apart, so the tool's output must equal the union of the instrument's two days: the same
records, each in the same conversation (key and start time) with the same direction flag, and
the same record pairs. CICIDS2017 is not used: BCCC ships one file per class across days, and
flowalign does not cut by day.

    .venv/bin/python 03_Code/check_flowalign.py        needs 04_Results/instrument/UNSW-NB15/
                                                         (run_phase3.sh); about 5 min, 6 GB

Writes 04_Results/revision/flowalign_check.csv (one row per release and per release pair) and
exits 1 if anything differs.
"""
import glob
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import releases as R  # noqa: E402

ARMS = ["unsw_original", "nf_unsw_v3", "cic_unsw"]
OUT = ROOT / "04_Results" / "revision" / "flowalign_check.csv"


def conv_ids(conv):
    """conversation id -> key plus start time, the identity both outputs share."""
    return pd.Series((conv.key_str + "|" + conv.cs.round(3).astype(str)).values, index=conv.conv)


def main():
    days = sorted(glob.glob(str(ROOT / "04_Results" / "instrument" / "UNSW-NB15" / "*/")))
    if len(days) != 2:
        sys.exit(f"expected two UNSW-NB15 days under 04_Results/instrument, found {len(days)}")
    frozen = [(Path(d), conv_ids(pd.read_parquet(Path(d) / "conversations.parquet",
                                                 columns=["conv", "key_str", "cs"]))) for d in days]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        args = [x for a in ARMS for f in R.files(a) for x in ("--arm", f"{a}={f}")]
        subprocess.run([sys.executable, str(HERE / "flowalign.py"), "align", *args, "--out", tmp],
                       check=True)
        fc = conv_ids(pd.read_csv(f"{tmp}/conversations.csv", usecols=["conv", "key_str", "cs"]))
        rows.append(dict(what="conversations", n_frozen=sum(len(c) for _, c in frozen),
                         n_tool=len(fc), differ=len(set(fc) ^ set(pd.concat([c for _, c in frozen])))))
        for arm in ARMS:
            fa = pd.read_csv(f"{tmp}/records.csv", usecols=["arm", "file", "row", "conv", "rev"])
            fa = fa[fa.arm == arm].assign(cid=lambda x: fc.loc[x.conv].values)
            fr = pd.concat(pd.read_parquet(d / "records.parquet", filters=[("arm", "==", arm)],
                                           columns=["file", "row", "conv", "rev"])
                           .assign(cid=lambda x, c=c: c.loc[x.conv].values) for d, c in frozen)
            m = fr.merge(fa, on=["file", "row"], suffixes=("_fr", "_fa"), how="outer", indicator=True)
            both = m._merge == "both"
            differ = (~both).sum() + (m.cid_fr != m.cid_fa)[both].sum() + \
                (m.rev_fr.astype(bool) != m.rev_fa.astype(bool))[both].sum()
            rows.append(dict(what=f"records {arm}", n_frozen=len(fr), n_tool=len(fa), differ=int(differ)))
        pa_all = pd.read_csv(f"{tmp}/pairs.csv",
                             usecols=["arm_a", "file_a", "row_a", "arm_b", "file_b", "row_b"])
    for (aa, ab), pa in pa_all.groupby(["arm_a", "arm_b"]):
        parts = []
        for d, _ in frozen:
            r = pd.read_parquet(d / "records.parquet", columns=["idx", "file", "row"]).set_index("idx")
            p = pd.read_parquet(d / "pairs.parquet", columns=["arm_a", "arm_b", "ia", "ib"])
            p = p[((p.arm_a == aa) & (p.arm_b == ab)) | ((p.arm_a == ab) & (p.arm_b == aa))]
            sw = (p.arm_a == ab).to_numpy()  # the instrument may store the pair the other way round
            ia, ib = p.ia.where(~sw, p.ib), p.ib.where(~sw, p.ia)
            parts.append(pd.DataFrame({"file_a": r.loc[ia, "file"].values, "row_a": r.loc[ia, "row"].values,
                                       "file_b": r.loc[ib, "file"].values, "row_b": r.loc[ib, "row"].values}))
        fp = pd.concat(parts)
        x = fp.merge(pa.drop(columns=["arm_a", "arm_b"]), how="outer", indicator=True)
        rows.append(dict(what=f"pairs {aa} {ab}", n_frozen=len(fp), n_tool=len(pa),
                         differ=int((x._merge != "both").sum())))
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(out.to_string(index=False))
    return 1 if out.differ.any() or (out.n_frozen != out.n_tool).any() else 0


if __name__ == "__main__":
    sys.exit(main())
