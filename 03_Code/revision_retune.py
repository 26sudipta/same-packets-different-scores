"""
Referee item 2 (00_Plan/Referee_Revision_Plan_8Dec2026.md, track A): tune every seed on its own
grouped training conversations instead of reusing the seed 0 choice, and refit the cells whose
choice changes. Reuses phase5_grid (GRID, fit_predict, load_arm, scores) and the validation rule
of phase5_grid.tune unchanged. The frozen 04_Results/phase5/tuning.csv, preds/ and cells/ are only
read.

Usage, from the workspace root, with the feature tables rebuilt on 1 Dec 2026 (their metadata
equals _cache_w2 for every arm, checked 8 Dec 2026):
    export NIDS_CACHE_ROOT=<Datasets>/_cache_w3
    .venv/bin/python 03_Code/revision_retune.py selftest
    .venv/bin/python 03_Code/revision_retune.py tune --seeds 1 2 3 4
    .venv/bin/python 03_Code/revision_retune.py diff
    .venv/bin/python 03_Code/revision_retune.py refit
    .venv/bin/python 03_Code/revision_retune.py sanity

tune      For seed s: validation is phase5_grid.VAL_FRACTION of the seed s grouped training
          conversations, drawn by instrument.stratified_hash_split with phase5_grid.VAL_SEED, as
          phase5_grid.tune does for seed 0. Each GRID setting is fitted with random state s (seed
          0 used 0). String columns keep the cached coding here: validation rows are training
          rows, so no test row enters. Appends to tuning_by_seed.csv; an (arm, model, seed)
          already there is skipped, so an interrupted run resumes.
diff      Each seed's choice against the frozen seed 0 choice: diff.csv.
refit     Grouped cells whose setting changes, plus every seed of BCCC and the original
          UNSW-NB15 with string columns coded from the training rows (CATEGORY_ARMS). Predictions
          (columns i and pred, as frozen) and scores go to preds/ and cells/; every other frozen
          file is linked beside them, so the folder holds one complete grid. A refit cell whose
          score file exists is skipped.
sanity    Plan step A8: three refit cells drawn at random (seed SANITY_DRAW_SEED); every per class
          F1 re-derived from the stored predictions and cached labels, the vote written out
          again. --root 04_Results/phase5 runs the same check on frozen cells. sanity.csv.
selftest  tune for seed 0 on one arm reproduces its val_macro_f1 in tuning.csv exactly; recode
          keeps the order of the levels seen in training and sends unseen ones to minus one.

Outputs: 04_Results/revision/retune/ (tuning_by_seed.csv, diff.csv, preds/, cells/) and a manifest
per command in 04_Results/revision/retune/manifests/.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402
import instrument as I  # noqa: E402
import phase5_grid as G  # noqa: E402
from manifest import write_manifest  # noqa: E402
from metrics_macro_f1 import macro_f1_cplus  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / "04_Results" / "phase5"
OUT = ROOT / "04_Results" / "revision" / "retune"
TUNING = OUT / "tuning_by_seed.csv"
DIFF = OUT / "diff.csv"
MANIFESTS = OUT / "manifests"
CATEGORY_ARMS = {("CICIDS2017", "bccc2017"), ("UNSW-NB15", "unsw_dedup")}
SELFTEST_ARM = ("CICIDS2017", "nfs2023_nte")
SEEDS = [0, 1, 2, 3, 4]


def primary():
    return [(b, a) for b in G.PRIMARY_ARMS for a in G.PRIMARY_ARMS[b]]


def tune_cell(t, fcols, bench, arm, model, seed):
    """The four GRID settings on seed's validation conversations, as phase5_grid.tune for seed 0."""
    tr = t[t[f"g{seed}"] == 0]
    conv = tr[["gconv", "sched"]].drop_duplicates("gconv")
    uid = (bench + "|" + conv["gconv"].astype(str)).to_numpy()
    v = I.stratified_hash_split(uid, conv["sched"].to_numpy(), G.VAL_SEED, G.VAL_FRACTION)
    isval = tr["gconv"].isin(set(conv["gconv"].to_numpy()[v == 1].tolist())).to_numpy()
    x = tr[fcols].to_numpy()
    y = tr["sched"].to_numpy(dtype=object)
    rows = []
    for k, cfg in enumerate(G.GRID[model]):
        t0 = time.time()
        p = G.fit_predict(model, cfg, seed, x[~isval], y[~isval], x[isval])
        f, _ = macro_f1_cplus(y[isval], p)
        rows.append({"benchmark": bench, "arm": arm, "model": model, "seed": seed, "k": k,
                     "config": json.dumps(cfg), "val_macro_f1": f,
                     "seconds": round(time.time() - t0, 1)})
        print(f"tune {bench} {arm} {model} s{seed} {cfg}: {f:.4f} ({time.time() - t0:.0f} s)",
              flush=True)
    r = pd.DataFrame(rows)
    r["chosen"] = False
    r.loc[r["val_macro_f1"].idxmax(), "chosen"] = True   # first maximum, as phase5_grid.tune
    return r


def save(df, path):
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)   # a kill mid-write leaves the previous file whole


def tune(seeds, models=None):
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    old = pd.read_csv(TUNING) if TUNING.is_file() else pd.DataFrame()
    done = set(zip(old["benchmark"], old["arm"], old["model"], old["seed"])) if len(old) else set()
    for bench, arm in primary():
        todo = [(m, s) for s in seeds for m in models or G.MODELS if (bench, arm, m, s) not in done]
        if not todo:
            continue
        t, fcols = G.load_arm(bench, arm)
        for model, seed in todo:
            old = pd.concat([old, tune_cell(t, fcols, bench, arm, model, seed)], ignore_index=True)
            save(old, TUNING)
        del t
    write_manifest("revision_retune_tune", inputs=[FROZEN / "tuning.csv"], outputs=[TUNING],
                   params={"seeds": seeds, "seconds": round(time.time() - t_start),
                           "cache_root": os.environ.get("NIDS_CACHE_ROOT")}, out_dir=MANIFESTS)
    print(f"tuning done in {time.time() - t_start:.0f} s", flush=True)


def frozen_choice():
    fz = pd.read_csv(FROZEN / "tuning.csv")
    return fz[fz["chosen"]].set_index(["benchmark", "arm", "model"])["config"]


def diff():
    tb = pd.read_csv(TUNING)
    fz = frozen_choice()
    vals = tb.set_index(["benchmark", "arm", "model", "seed", "config"])["val_macro_f1"]
    ch = tb[tb["chosen"]].copy()
    ch["config_seed0"] = [fz[(b, a, m)] for b, a, m in zip(ch["benchmark"], ch["arm"], ch["model"])]
    ch["changed"] = [json.loads(a) != json.loads(b) for a, b in zip(ch["config"], ch["config_seed0"])]
    # how much the seed's own choice beats the seed 0 setting on the seed's validation set
    ch["val_gain"] = [v - vals[(b, a, m, s, c0)] for b, a, m, s, c0, v in
                      zip(ch["benchmark"], ch["arm"], ch["model"], ch["seed"], ch["config_seed0"],
                          ch["val_macro_f1"])]
    out = ch[["benchmark", "arm", "model", "seed", "config_seed0", "config", "changed",
              "val_macro_f1", "val_gain"]].sort_values(["seed", "benchmark", "arm", "model"])
    save(out, DIFF)
    print(out.groupby("seed")["changed"].agg(["size", "sum"]).to_string())
    print(out[out["changed"]].to_string(index=False))
    write_manifest("revision_retune_diff", inputs=[TUNING, FROZEN / "tuning.csv"], outputs=[DIFF],
                   params={"changed": int(out["changed"].sum())}, out_dir=MANIFESTS)


def recode(x, fcols, train, arm):
    """String columns coded from the training rows only. The cached codes are sorted levels of the
    whole arm, so the levels seen in training keep their order (renumbered from zero) and levels
    absent from training become minus one, the missing value of features.to_matrix."""
    x = x.copy()
    for c in F.STRING_FEATURES[G.source_arm(None, arm)]:
        j = fcols.index("f:" + c)
        col = x[:, j]
        seen = np.unique(col[train])
        seen = seen[seen >= 0]
        x[:, j] = np.where(np.isin(col, seen), np.searchsorted(seen, col), -1)
    return x


def chosen(bench, arm, model, seed, tb):
    if seed == 0:
        return G.chosen_config(bench, arm, model)
    r = tb[(tb["benchmark"] == bench) & (tb["arm"] == arm) & (tb["model"] == model) &
           (tb["seed"] == seed) & tb["chosen"]]
    assert len(r) == 1, (bench, arm, model, seed)
    return json.loads(r["config"].iloc[0])


def refit_list():
    d = pd.read_csv(DIFF)
    assert len(d) == len(primary()) * len(G.MODELS) * 4, "diff.csv must cover seeds 1 to 4"
    todo = {(b, a, m, int(s)) for b, a, m, s in d.loc[d["changed"], ["benchmark", "arm", "model", "seed"]]
            .itertuples(index=False)}
    todo |= {(b, a, m, s) for b, a in CATEGORY_ARMS for m in G.MODELS for s in SEEDS}
    return sorted(todo)


def link_frozen():
    """Link every frozen prediction and score file that was not refit, so OUT holds one grid."""
    n = 0
    for sub in ("preds", "cells"):
        for src in (FROZEN / sub).rglob("*"):
            if not src.is_file():
                continue
            dst = OUT / sub / src.relative_to(FROZEN / sub)
            if dst.exists() or dst.is_symlink():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(os.path.relpath(src, dst.parent))
            n += 1
    return n


def refit():
    t_start = time.time()
    tb = pd.read_csv(TUNING)
    todo = refit_list()
    print(f"{len(todo)} cells to refit", flush=True)
    outs = []
    for bench, arm in sorted({(b, a) for b, a, _, _ in todo}):
        t, fcols = G.load_arm(bench, arm)
        x = t[fcols].to_numpy()
        y = t["sched"].to_numpy(dtype=object)
        for b, a, model, seed in [c for c in todo if c[:2] == (bench, arm)]:
            name = f"{model}_grouped_s{seed}"
            cp = OUT / "cells" / bench / arm / f"{name}.csv"
            pp = OUT / "preds" / bench / arm / f"{name}.parquet"
            if cp.is_file() and not cp.is_symlink():
                continue
            for p in (cp, pp):           # a link to the frozen cell is replaced by the refit
                if p.is_symlink():
                    p.unlink()
            cfg = chosen(bench, arm, model, seed, tb)
            tr = np.flatnonzero(t[f"g{seed}"].to_numpy() == 0)
            te = np.flatnonzero(t[f"g{seed}"].to_numpy() == 1)
            xx = recode(x, fcols, tr, arm) if (bench, arm) in CATEGORY_ARMS else x
            t0 = time.time()
            pred = G.fit_predict(model, cfg, seed, xx[tr], y[tr], xx[te])
            pp.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"i": te.astype(np.int32), "pred": pd.Categorical(pred)}).to_parquet(pp, index=False)
            sc = G.scores(t, te, pred, bench, arm, model, "grouped", seed)
            sc["config"] = json.dumps(cfg)
            sc["recoded"] = (bench, arm) in CATEGORY_ARMS
            sc["n_train"], sc["n_test"], sc["seconds"] = len(tr), len(te), round(time.time() - t0, 1)
            cp.parent.mkdir(parents=True, exist_ok=True)
            save(sc, cp)
            outs += [pp, cp]
            mac = sc[(sc["cls"] == "MACRO_CPLUS") & (sc["population"] == "own")]
            print(f"refit {bench} {arm} {name} {cfg}: {time.time() - t0:.0f} s, macro "
                  + " ".join(f"{u}={v:.3f}" for u, v in zip(mac["unit"], mac["f1"])), flush=True)
        del t, x
    print(f"linked {link_frozen()} frozen files", flush=True)
    write_manifest("revision_retune_refit", inputs=[TUNING, DIFF, FROZEN / "tuning.csv"], outputs=outs,
                   params={"cells": len(todo), "seconds": round(time.time() - t_start),
                           "cache_root": os.environ.get("NIDS_CACHE_ROOT")}, out_dir=MANIFESTS)


def selftest():
    # recode on a small frame: codes 0 to 3, training sees 1 and 3
    x = np.array([[0, 9], [1, 9], [2, 9], [3, 9]], dtype=np.float32)
    got = recode(x, ["f:protocol", "f:other"], np.array([1, 3]), "bccc2017")
    assert got[:, 0].tolist() == [-1, 0, -1, 1] and got[:, 1].tolist() == [9] * 4, got
    # tune for seed 0 reproduces the frozen validation scores
    bench, arm = SELFTEST_ARM
    fz = pd.read_csv(FROZEN / "tuning.csv")
    t, fcols = G.load_arm(bench, arm)
    for model in G.MODELS:
        r = tune_cell(t, fcols, bench, arm, model, 0)
        f = fz[(fz["benchmark"] == bench) & (fz["arm"] == arm) & (fz["model"] == model)].sort_values("k")
        worst = np.abs(r["val_macro_f1"].to_numpy() - f["val_macro_f1"].to_numpy()).max()
        assert worst == 0 and r["chosen"].tolist() == f["chosen"].tolist(), (model, worst)
        print(f"selftest {arm} {model}: seed 0 tuning reproduced exactly", flush=True)
    print("selftest passed")


SANITY_DRAW_SEED = 20261208
SANITY_CELLS = 3


def f1_by_hand(yt, yp):
    """Per class F1 = 2TP / (2TP + FP + FN), for the classes present in the truth."""
    out = {}
    for c in np.unique(yt):
        tp = int(((yt == c) & (yp == c)).sum())
        out[c] = 2 * tp / (2 * tp + int(((yt != c) & (yp == c)).sum()) + int(((yt == c) & (yp != c)).sum()))
    return out


def vote_by_hand(conv, pred, nbytes):
    """The "any" rule written out again: among records predicted as an attack, most records, then
    most bytes, then class name; benign when no record predicts an attack."""
    d = pd.DataFrame({"conv": conv, "p": pred, "b": nbytes})
    best = {}
    for (cv, p), g in d[d["p"] != "benign"].groupby(["conv", "p"]):
        key = (-len(g), -g["b"].sum(), p)
        if cv not in best or key < best[cv][0]:
            best[cv] = (key, p)
    return {cv: best[cv][1] if cv in best else "benign" for cv in np.unique(conv)}


def sanity(root):
    """Plan step A8 (standing gate 4): three refit cells drawn at random, every per class F1 of
    both units and populations re-derived from the stored predictions and the cached labels,
    without phase5_grid.scores or conv_scoring."""
    import random

    import phase11_analysis as A11
    cells = sorted(p for p in (root / "cells").rglob("*.csv") if root == FROZEN or not p.is_symlink())
    pick = random.Random(SANITY_DRAW_SEED).sample(cells, SANITY_CELLS)
    rows = []
    for cp in pick:
        st = pd.read_csv(cp)
        bench, arm, name = cp.parent.parent.name, cp.parent.name, cp.stem
        meta = A11.load_meta(bench, arm)
        pr = pd.read_parquet(root / "preds" / bench / arm / f"{name}.parquet")
        i = pr["i"].to_numpy()
        conv = meta["gconv"].to_numpy()[i]
        yt = meta["sched"].to_numpy(dtype=object)[i]
        yp = pr["pred"].astype(str).to_numpy(dtype=object)
        nbytes = meta["bytes"].to_numpy(float)[i]
        inall = meta["in_all"].to_numpy(bool)[i]
        for pop, m in (("own", np.ones(len(i), bool)), ("common", inall)):
            vote = vote_by_hand(conv[m], yp[m], nbytes[m])
            truth = pd.Series(yt[m]).groupby(conv[m]).agg(lambda s: s.iloc[0] if s.nunique() == 1 else None)
            assert truth.notna().all(), "a conversation with two labels"
            units = {"flow": (yt[m], yp[m]),
                     "conversation": (truth.to_numpy(dtype=object),
                                      np.array([vote[c] for c in truth.index], dtype=object))}
            for unit, (a, b) in units.items():
                hand = f1_by_hand(a, b)
                s = st[(st["unit"] == unit) & (st["population"] == pop) & ~st["cls"].str.startswith("MACRO")]
                assert set(s["cls"]) == set(hand), f"{cp}: classes differ, {unit} {pop}"
                diff_max = max(abs(hand[c] - f) for c, f in zip(s["cls"], s["f1"]))
                rows.append({"cell": str(cp.relative_to(root)), "unit": unit, "population": pop,
                             "classes": len(hand), "max_abs_diff": diff_max})
                print(f"{cp.relative_to(root)} {unit} {pop}: {len(hand)} classes, max |diff| {diff_max:.2e}",
                      flush=True)
    out = pd.DataFrame(rows)
    path = OUT / ("sanity.csv" if root == OUT else "sanity_selfcheck.csv")
    save(out, path)
    ok = bool((out["max_abs_diff"] < 1e-12).all())
    print("sanity gate", "PASSED" if ok else "FAILED")
    write_manifest("revision_retune_sanity", inputs=[], outputs=[path],
                   params={"root": str(root), "draw_seed": SANITY_DRAW_SEED}, out_dir=MANIFESTS)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["selftest", "tune", "diff", "refit", "sanity"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3, 4])
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--root", type=Path, default=OUT,
                    help="sanity only; the frozen 04_Results/phase5 tests the check itself")
    a = ap.parse_args()
    if "NIDS_CACHE_ROOT" not in os.environ:
        sys.exit("set NIDS_CACHE_ROOT to the folder that holds _cache_phase5 (see the docstring)")
    if a.what == "sanity":
        sanity(a.root.resolve())
    else:
        {"selftest": selftest, "diff": diff, "refit": refit}.get(a.what, lambda: tune(a.seeds, a.models))()
