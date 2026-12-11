"""
Two checks raised by the referee report of 7 December 2026 (00_Plan/Referee_Report_7Dec2026.md),
read from the stored Phase 5 predictions and split flags. Nothing is trained.

  vote_disagreement.csv  Grouped split, common population, true attack conversations, per arm,
                         model, seed and class: n, any_hit (some record predicts the true class,
                         the event of Eq. 2) and lost (any_hit, but the "any" rule's vote picks
                         another attack class, the event the multiclass score counts as wrong).
  tuning_overlap.csv     Per primary arm: the seed 0 validation conversations of phase5_grid.tune
                         and how many of them sit in the grouped test set of each seed.

Usage, from the workspace root (NIDS_CACHE_ROOT as for run_w3.sh, the rebuilt metadata cache):
    NIDS_CACHE_ROOT=<Datasets>/_cache_w2 .venv/bin/python 03_Code/revision_referee.py
Writes 04_Results/revision/referee/.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import conv_scoring as CS  # noqa: E402
import instrument as I  # noqa: E402
import manifest  # noqa: E402
import phase5_data as D  # noqa: E402
import phase5_grid as G  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PREDS = ROOT / "04_Results" / "phase5" / "preds"
OUT = ROOT / "04_Results" / "revision" / "referee"
SEEDS = range(5)
MODELS = ("rf", "lgbm", "mlp")


def load_meta(bench, arm):
    t = pd.read_parquet(D.CACHE / "main" / bench / f"{G.source_arm(bench, arm)}.parquet")
    if arm == "unsw_dedup":  # same row filter as phase5_grid.load_arm
        t = t[~t["dup"]]
    return t.reset_index(drop=True)


def vote_rows(t, bench, arm, model, seed):
    saved = pd.read_parquet(PREDS / bench / arm / f"{model}_grouped_s{seed}.parquet")
    te = t.iloc[saved["i"].to_numpy()].copy()
    assert te[f"g{seed}"].eq(1).all(), "stored row indices are not the grouped test set"
    te["p"] = saved["pred"].astype(str).to_numpy()
    a = te[te["in_all"] & te["sched"].ne(CS.BENIGN)]
    truth = a.drop_duplicates("gconv").set_index("gconv")["sched"].astype(object)
    hit = truth.index.isin(a.loc[a["sched"].eq(a["p"]), "gconv"].unique())
    vote = CS.aggregate(a["gconv"], a["p"], weight=a["bytes"]).reindex(truth.index)
    lost = hit & truth.ne(vote).to_numpy()
    assert not (truth.eq(vote).to_numpy() & ~hit).any(), "a vote winner must be predicted by a record"
    g = pd.DataFrame({"cls": truth.to_numpy(), "any_hit": hit, "lost": lost}).groupby("cls")
    r = g.agg(n=("any_hit", "size"), any_hit=("any_hit", "sum"), lost=("lost", "sum")).reset_index()
    return r.assign(benchmark=bench, arm=arm, model=model, seed=seed)


def overlap_row(t, bench, arm):
    """Rebuild the validation set exactly as phase5_grid.tune does."""
    conv = t[t["g0"] == 0][["gconv", "sched"]].drop_duplicates("gconv")
    uid = (bench + "|" + conv["gconv"].astype(str)).to_numpy()
    v = I.stratified_hash_split(uid, conv["sched"].to_numpy(), G.VAL_SEED, G.VAL_FRACTION)
    val = set(conv["gconv"].to_numpy()[v == 1].tolist())
    per_conv = t.drop_duplicates("gconv").set_index("gconv")
    row = {"benchmark": bench, "arm": arm, "n_val": len(val)}
    for s in SEEDS:
        row[f"in_test_s{s}"] = int(per_conv.loc[list(val), f"g{s}"].eq(1).sum())
    assert row["in_test_s0"] == 0, "seed 0 validation must not touch the seed 0 test set"
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    votes, overlaps = [], []
    for bench, arms in G.PRIMARY_ARMS.items():
        for arm in arms:
            t = load_meta(bench, arm)
            overlaps.append(overlap_row(t, bench, arm))
            for model in MODELS:
                for seed in SEEDS:
                    votes.append(vote_rows(t, bench, arm, model, seed))
            print(bench, arm, "done", flush=True)
    v = pd.concat(votes, ignore_index=True)[
        ["benchmark", "arm", "model", "seed", "cls", "n", "any_hit", "lost"]]
    o = pd.DataFrame(overlaps)
    outs = [OUT / "vote_disagreement.csv", OUT / "tuning_overlap.csv"]
    v.to_csv(outs[0], index=False)
    o.to_csv(outs[1], index=False)
    manifest.write_manifest("revision_referee", outputs=outs, out_dir=OUT / "manifests",
                            params={"seeds": list(SEEDS), "models": list(MODELS),
                                    "population": "common", "split": "grouped"})
    tot = v.groupby(["benchmark", "arm"])[["n", "any_hit", "lost"]].sum()
    tot["lost_pct"] = (100 * tot["lost"] / tot["n"]).round(2)
    print(tot.to_string())
    print(o.to_string(index=False))


if __name__ == "__main__":
    main()
