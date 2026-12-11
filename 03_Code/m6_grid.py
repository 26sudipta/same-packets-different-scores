"""
M6, revision week 5: the five Wednesday re-extractions (03_Code/m6_extract.py) through the frozen
instrument, a hand check of twenty conversations per K run, and the grid on the M6 arms.

From the workspace root, in this order:
    .venv/bin/python 03_Code/m6_grid.py map        # records onto the frozen Wednesday conversations
    .venv/bin/python 03_Code/m6_grid.py hand       # twenty cases per K run (standing gate 3)
    .venv/bin/python 03_Code/m6_grid.py table      # subsample and features, one table per arm
    .venv/bin/python 03_Code/m6_grid.py run [--arms ...] [--models ...]
    .venv/bin/python 03_Code/m6_grid.py summary
    .venv/bin/python 03_Code/m6_grid.py shares [--boot 1000]   # week 6: shares per knob

shares: for each run against A0 (and A0 against nte_wed as the null pair), the RQ2
decomposition (phase11_analysis: setting x model x seed, grouped split, cluster bootstrap over
conversations within class, B = 1000, seed 0) per class, plus the F1 change run minus A0 with
its interval. Not fixed in advance: descriptive, not a test of H2.

Design, decided by Sudipta on 2 Dec 2026: Wednesday only; the frozen Wednesday conversations,
grouped and random splits and subsample rule (20 percent of benign conversations, 20,000 per
attack class); rf, lgbm and mlp, both splits, seeds 0 to 4; each model uses the setting tuned for
nfs2023_nte (04_Results/phase5/tuning.csv), so only the extraction changes between arms.

Instrument unchanged. An M6 arm joins as a non-defining arm, the path cic_original takes, so the
defining arms build exactly the frozen conversations (asserted), and every M6 record goes to a
frozen conversation (asserted; true for all five runs on 2 Dec 2026). So the M6 arms reuse the
frozen schedule labels, grouped splits and subsample unchanged; only the random flow split is
drawn per arm, as build_instrument draws it.

Reference arm nte_wed: nfs2023_nte's frozen Wednesday records (a defining arm) through the same
tables and cells. A0 holds the same flows as NFS-2023-nTE, so A0 against nte_wed measures what
joining as a non-defining arm changes.

Outputs: CSVs in 04_Results/revision/m6/, parquets in <cache root>/_cache_m6/ (not in git).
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
import phase5_data as D  # noqa: E402
import phase5_grid as G  # noqa: E402
import releases as R  # noqa: E402
from manifest import write_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BENCH, DAY = "CICIDS2017", "Wednesday"
FROZEN = ROOT / "04_Results" / "instrument" / BENCH / DAY
OUT = ROOT / "04_Results" / "revision" / "m6"
CACHE = R.CACHE_ROOT / "_cache_m6"
# the phase 5 tables: those of the run's own cache when NIDS_CACHE_ROOT is set (the freeze reads no
# earlier cache), else the cache rebuilt on 1 Dec 2026 and checked against the freeze (run_w3.sh)
_P5 = R.CACHE_ROOT if "NIDS_CACHE_ROOT" in os.environ else R.DATA / "_cache_w3"
MAIN_TABLE = _P5 / "_cache_phase5" / "main" / BENCH / "nfs2023_nte.parquet"
M6 = list(R.M6_RELEASES)
REF = "nte_wed"
ARMS = M6 + [REF]
K_RUNS = ["m6_k1", "m6_k2", "m6_k3"]
DEFINING = I.BENCHMARKS[BENCH]["defining"]
SEEDS = D.SEEDS
SPLIT_COLS = [f"g{s}" for s in SEEDS] + [f"r{s}" for s in SEEDS]
REC_COLS = ["arm", "file", "row", "src", "sport", "dst", "dport", "proto", "t0", "t1", "bytes",
            "label"]


def frozen_table():
    return pd.read_parquet(FROZEN / "conversations.parquet")


def frozen_records(arms, cols):
    r = pd.read_parquet(FROZEN / "records.parquet", columns=cols, filters=[("arm", "in", arms)])
    r["arm"] = r["arm"].astype(str)
    r["file"] = r["file"].astype(str)
    return r


def load_m6(arm):
    paths = R.files(arm)
    assert len(paths) == 1, f"{arm}: expected one Wednesday file, found {paths}"
    df = I.normalise(R.load_keys(arm, paths[0], extra=True), arm)
    df.insert(0, "row", np.arange(len(df), dtype=np.int64))
    df.insert(0, "file", paths[0].name)
    df.insert(0, "arm", arm)
    return df


# ---------------------------------------------------------------------------
# map

def random_splits(rec):
    """Random flow split per seed, as build_instrument draws it (per arm, by schedule class)."""
    rid = (rec["arm"] + "|" + rec["file"] + "|" + rec["row"].astype(str)).to_numpy()
    for s in SEEDS:
        rec[f"r{s}"] = I.stratified_hash_split(rid, rec["sched"].to_numpy(), s)
    return rec


def map_arm(arm, d, ftab):
    """One M6 arm onto the frozen conversations. Returns (records, stats)."""
    m = load_m6(arm)
    rec = I.add_keys(pd.concat([d, m.assign(fconv=-1)], ignore_index=True))
    conv, table, stats = I.build_conversations(rec, I.DEFAULT_T, DEFINING)
    isdef = rec["arm"].isin(DEFINING).to_numpy()
    link = pd.DataFrame({"new": conv[isdef], "old": rec["fconv"].to_numpy()[isdef]})
    link = link.drop_duplicates()
    if not (link["new"].is_unique and link["old"].is_unique and len(link) == len(ftab)):
        raise AssertionError(f"{arm}: the defining arms no longer build the frozen conversations")
    if len(table) != len(ftab):
        raise AssertionError(f"{arm}: {len(table) - len(ftab)} conversations hold only M6 records;"
                             " they would need their own labels, splits and subsample rule")
    old = pd.Series(link["old"].to_numpy(), index=link["new"].to_numpy())
    mine = ~isdef
    out = rec.loc[mine, REC_COLS].reset_index(drop=True)
    out["arm"] = arm
    out["file"] = out["file"].astype(str)
    out["conv"] = old.loc[conv[mine]].to_numpy()
    f = ftab.set_index("conv")
    for c in ["sched"] + [f"g{s}" for s in SEEDS]:
        out[c] = f[c].reindex(out["conv"]).to_numpy()
    if (out["sched"] == I.EXCLUDED).any():
        raise AssertionError("Wednesday has no exclusion rule; an excluded record means a bug")
    out["own"] = I.canonical(BENCH, out["label"].to_numpy(dtype=object))[0]
    out = random_splits(out)
    st = {"arm": arm, "records": len(out), "frozen_reached": int(out["conv"].nunique()),
          "ambiguous": stats["n_ambiguous"]}
    return out, st


def ref_records():
    cols = REC_COLS + ["conv", "own", "sched"] + SPLIT_COLS
    r = frozen_records(["nfs2023_nte"], cols)
    r["arm"] = REF
    return r


def per_conv_counts(rec, ftab):
    return rec.groupby("conv").size().reindex(ftab["conv"]).fillna(0).astype(np.int64).to_numpy()


def do_map():
    t0 = time.time()
    ftab = frozen_table()
    d = frozen_records(DEFINING, REC_COLS + ["conv"]).rename(columns={"conv": "fconv"})
    (CACHE / "instrument").mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    nte = ftab["n_nfs2023_nte"].to_numpy()
    stats, by_class, outputs = [], [], []
    for arm in M6:
        rec, st = map_arm(arm, d, ftab)
        n = per_conv_counts(rec, ftab)
        both = (n > 0) | (nte > 0)
        st["conv_same_count_as_nte"] = float((n[both] == nte[both]).mean())
        st["conv_without_record"] = int(((n == 0) & (nte > 0)).sum())
        stats.append(st)
        print(st, f"({time.time() - t0:.0f} s)", flush=True)
        by_class.append(rec.groupby("sched").agg(records=("row", "size"),
                                                 conversations=("conv", "nunique"))
                        .reset_index().assign(arm=arm))
        p = CACHE / "instrument" / f"{arm}.parquet"
        rec.to_parquet(p, index=False)
        outputs.append(p)
    ref = ref_records()
    p = CACHE / "instrument" / f"{REF}.parquet"
    ref.to_parquet(p, index=False)
    outputs.append(p)
    pd.DataFrame(stats).to_csv(OUT / "map_stats.csv", index=False)
    pd.concat(by_class).to_csv(OUT / "map_by_class.csv", index=False)
    write_manifest("m6_map", inputs=[FROZEN / "records.parquet", FROZEN / "conversations.parquet"]
                   + [R.files(a)[0] for a in M6], outputs=outputs + [OUT / "map_stats.csv"],
                   params={"T": I.DEFAULT_T, "defining": DEFINING,
                           "seconds": round(time.time() - t0)})


def load_rec(arm):
    return pd.read_parquet(CACHE / "instrument" / f"{arm}.parquet")


# ---------------------------------------------------------------------------
# hand check (gate 3)

def _line(r, cs):
    return (f"  {r.arm:8s} row {r.row:>7d}  {r.src}:{r.sport} > {r.dst}:{r.dport}  "
            f"start {r.t0 - cs:+9.3f} s  dur {r.t1 - r.t0 - 1e-3:9.3f} s  "
            f"bytes {int(r.bytes):>9d}  own {r.own}  conv {r.conv}")


def key_strings(rec):
    """The instrument's conversation key (instrument.add_keys) per record."""
    ea = rec["src"] + ":" + rec["sport"].astype(str)
    eb = rec["dst"] + ":" + rec["dport"].astype(str)
    lo, hi = ea.where(ea <= eb, eb), eb.where(ea <= eb, ea)
    pr = pd.Series(I.key_proto(rec["proto"]).astype(str).to_numpy(), index=rec.index)
    return (lo + "|" + hi + "|" + pr).to_numpy()


def pick_cases(k, a0, ftab, rng, n_cases=20):
    """Twenty conversations around where run k and A0 differ."""
    nk, na = per_conv_counts(k, ftab), per_conv_counts(a0, ftab)
    sched = ftab["sched"].to_numpy()
    atk = sched != I.BENIGN
    chosen, why = [], []

    def take(mask, reason, n=1):
        idx = np.flatnonzero(mask & ~np.isin(np.arange(len(ftab)), chosen))
        for i in rng.choice(idx, size=min(n, len(idx)), replace=False):
            chosen.append(int(i))
            why.append(reason)

    for c in sorted(set(sched[atk]) - {"heartbleed"}):
        take((sched == c) & (nk < na) & (nk > 0), f"{c}: fewer records than A0")
        take((sched == c) & (nk == 0) & (na > 0), f"{c}: A0 present, this run absent")
    take(atk & (nk > na), "attack: more records than A0", 2)
    take(~atk & (nk > na), "benign: more records than A0", 2)
    take(~atk & (nk < na), "benign: fewer records than A0", 2)
    take((nk == na) & (na > 1), "same count as A0, several records")
    take(nk != na, "differs from A0 (filler)", n_cases - len(chosen))
    take((nk > 0) | (na > 0), "random conversation (filler)", n_cases - len(chosen))
    return [(ftab.iloc[i], r) for i, r in zip(chosen, why)]


def do_hand():
    ftab = frozen_table()
    a0 = load_rec("m6_a0")
    a0["key_str"] = key_strings(a0)
    out = OUT / "hand_check"
    out.mkdir(parents=True, exist_ok=True)
    for arm in K_RUNS:
        k = load_rec(arm)
        k["key_str"] = key_strings(k)
        rng = np.random.default_rng(5)
        lines = [f"M6 hand check, {arm} against A0, Wednesday (m6_grid.py hand)", ""]
        for j, (c, reason) in enumerate(pick_cases(k, a0, ftab, rng), 1):
            lines.append(f"case {j}: {reason}; frozen conversation {c['conv']}, sched {c['sched']}, "
                         f"key {c['key_str']}, span {c['ce'] - c['cs']:.3f} s")
            for name, df in (("A0", a0), (arm, k)):
                near = (df["key_str"] == c["key_str"]) & (df["t0"] > c["cs"] - 300) & \
                    (df["t0"] < c["ce"] + 300)
                for r in df[near].sort_values("t0").itertuples():
                    tag = "*" if r.conv == c["conv"] else " "
                    lines.append(tag + _line(r, c["cs"]))
            lines.append("")
        p = out / f"{arm}_cases.txt"
        p.write_text("\n".join(lines))
        print(f"{p} ({len(lines)} lines)", flush=True)


# ---------------------------------------------------------------------------
# tables

def check_against_main(ref_table):
    """The Wednesday rows of the main nfs2023_nte table must equal the reference table."""
    if not MAIN_TABLE.is_file():
        print(f"main table {MAIN_TABLE} not found, check skipped", flush=True)
        return "skipped"
    main = pd.read_parquet(MAIN_TABLE)
    main = main[main["day"] == DAY].sort_values(["file", "row"]).reset_index(drop=True)
    ref = ref_table.sort_values(["file", "row"]).reset_index(drop=True)
    cols = [c for c in main.columns if c.startswith("f:")] + ["sched", "bytes"] + SPLIT_COLS
    if len(main) != len(ref) or not main[cols].equals(ref[cols]):
        raise AssertionError("reference table differs from the main table's Wednesday rows")
    return f"equal, {len(ref):,} rows"


def arm_table(arm, rec, kept, in_all):
    r = rec[rec["conv"].isin(kept)].reset_index(drop=True)
    feat_arm = "nfs2023_nte" if arm == REF else arm
    path = next(p for p in R.files(feat_arm) if p.name == r["file"].iloc[0])
    assert r["file"].nunique() == 1
    x, _ = F.read_features(feat_arm, path, r["row"].to_numpy(), r["src"].to_numpy(dtype=object),
                           r["dst"].to_numpy(dtype=object))
    x, _ = F.code_strings(x, feat_arm)
    meta = pd.DataFrame({"gconv": r["conv"].to_numpy(), "day": DAY, "sched": r["sched"],
                         "in_all": r["conv"].isin(in_all).to_numpy(), "bytes": r["bytes"],
                         "file": r["file"], "row": r["row"]})
    meta = pd.concat([meta, r[SPLIT_COLS]], axis=1)
    return pd.concat([meta, pd.DataFrame(F.to_matrix(x), columns=["f:" + c for c in x.columns])],
                     axis=1)


def do_table():
    t0 = time.time()
    ftab = frozen_table()
    # Wednesday's attack classes occur on no other day, so the main subsample (drawn over all
    # five days) restricted to Wednesday equals this one; check_against_main confirms it
    s = D.load_settings()
    bf = s["benign_fraction"]
    keep = D.subsample(ftab, BENCH, [(DAY, ftab)], bf, s["attack_cap"])
    kept = set(ftab.loc[keep, "conv"].tolist())
    present = [set(pd.read_parquet(CACHE / "instrument" / f"{a}.parquet", columns=["conv"])
                   ["conv"].tolist()) for a in ARMS]
    in_all = set.intersection(*present) & kept
    (CACHE / "tables").mkdir(parents=True, exist_ok=True)
    rows, outputs, fcols = [], [], None
    for arm in ARMS:
        tab = arm_table(arm, load_rec(arm), kept, in_all)
        f = [c for c in tab.columns if c.startswith("f:")]
        if fcols is not None and f != fcols:
            raise AssertionError(f"{arm}: feature columns differ from the other arms")
        fcols = f
        if arm == REF:
            print("reference against main table:", check_against_main(tab), flush=True)
        p = CACHE / "tables" / f"{arm}.parquet"
        R.write_atomic(tab.to_parquet, p, index=False)
        outputs.append(p)
        rows.append(tab.groupby("sched").agg(records=("gconv", "size"),
                                             conversations=("gconv", "nunique"),
                                             in_all_records=("in_all", "sum"))
                    .reset_index().assign(arm=arm))
        print(f"{arm}: {len(tab):,} records, {len(f)} features ({time.time() - t0:.0f} s)",
              flush=True)
    pd.concat(rows).to_csv(OUT / "table_counts.csv", index=False)
    write_manifest("m6_table", inputs=[CACHE / "instrument" / f"{a}.parquet" for a in ARMS],
                   outputs=outputs + [OUT / "table_counts.csv"],
                   params={"benign_fraction": bf, "attack_cap": s["attack_cap"],
                           "in_all": len(in_all), "seconds": round(time.time() - t0)})


# ---------------------------------------------------------------------------
# grid

def do_run(arms, models):
    for arm in arms or ARMS:
        t = pd.read_parquet(CACHE / "tables" / f"{arm}.parquet")
        fcols = [c for c in t.columns if c.startswith("f:")]
        x, y = t[fcols].to_numpy(), t["sched"].to_numpy(dtype=object)
        for model in models or G.MODELS:
            cfg = G.chosen_config(BENCH, "nfs2023_nte", model)
            for split, pre in G.SPLITS.items():
                for seed in SEEDS:
                    name = f"{model}_{split}_s{seed}"
                    cp = OUT / "cells" / arm / f"{name}.csv"
                    if cp.is_file():
                        continue
                    tr = np.flatnonzero(t[f"{pre}{seed}"].to_numpy() == 0)
                    te = np.flatnonzero(t[f"{pre}{seed}"].to_numpy() == 1)
                    t0 = time.time()
                    pred = G.fit_predict(model, cfg, seed, x[tr], y[tr], x[te])
                    sec = time.time() - t0
                    pp = CACHE / "preds" / arm / f"{name}.parquet"
                    pp.parent.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame({"i": te.astype(np.int32), "pred": pd.Categorical(pred)}) \
                        .to_parquet(pp, index=False)
                    sc = G.scores(t, te, pred, BENCH, arm, model, split, seed)
                    sc = sc.assign(config=json.dumps(cfg), n_train=len(tr), n_test=len(te),
                                   seconds=round(sec, 1))
                    cp.parent.mkdir(parents=True, exist_ok=True)
                    R.write_atomic(sc.to_csv, cp, index=False)
                    mac = sc[(sc["cls"] == "MACRO_CPLUS") & (sc["population"] == "own")]
                    print(f"{arm} {name}: {sec:.0f} s, peak {G.peak_mb():.0f} MB, macro "
                          + " ".join(f"{u}={v:.3f}" for u, v in zip(mac["unit"], mac["f1"])),
                          flush=True)


def do_summary():
    cells = pd.concat([pd.read_csv(p) for p in sorted((OUT / "cells").glob("*/*.csv"))])
    n = cells.groupby(["arm", "model", "split"])["seed"].nunique()
    if (n != len(SEEDS)).any() or len(n) != len(ARMS) * len(G.MODELS) * len(G.SPLITS):
        raise AssertionError(f"grid incomplete:\n{n[n != len(SEEDS)]}")
    res = cells.groupby(["arm", "model", "split", "unit", "population", "cls"]).agg(
        f1_mean=("f1", "mean"), f1_sd=("f1", "std"), support=("support", "mean"),
        seeds=("seed", "nunique")).reset_index()
    res.to_csv(OUT / "results.csv", index=False)
    mac = res[(res["cls"] == "MACRO_CPLUS") & (res["population"] == "own")]
    print(mac.pivot_table(index=["model", "split", "unit"], columns="arm", values="f1_mean")
          .round(3).to_string())


# ---------------------------------------------------------------------------
# shares per knob (week 6)

# (run, base, the one setting the run changes against base). nte_wed against A0 is the null
# pair: the same flows, so its setting share measures the noise of the non-defining path.
PAIRS = [("m6_a1", "m6_a0", "FIN/RST expiry on"), ("m6_k1", "m6_a0", "original packets"),
         ("m6_k2", "m6_a0", "idle timeout 120 s"), ("m6_k3", "m6_a0", "active timeout 1800 s"),
         ("m6_a0", REF, "null pair")]


def m6_cells():
    """phase11_analysis cells of the grouped split for every M6 arm (same code as RQ2)."""
    import phase11_analysis as A11
    tabs = {a: pd.read_parquet(CACHE / "tables" / f"{a}.parquet",
                               columns=["gconv", "sched", "in_all", "bytes"]) for a in ARMS}
    classes = sorted(set().union(*[set(t["sched"].unique()) for t in tabs.values()]))
    cells = A11.Cells(classes)
    for arm, t in tabs.items():
        conv, y = t["gconv"].to_numpy(), t["sched"].to_numpy(dtype=object)
        sched, inall = dict(zip(conv, y)), dict(zip(conv, t["in_all"].to_numpy()))
        for model in G.MODELS:
            for s in SEEDS:
                pr = pd.read_parquet(CACHE / "preds" / arm / f"{model}_grouped_s{s}.parquet")
                i = pr["i"].to_numpy()
                cells.add((arm, model, s), conv[i], y[i],
                          pr["pred"].astype(str).to_numpy(dtype=object),
                          t["bytes"].to_numpy(float)[i], sched, inall)
    return cells.finalize()


def check_point(cells, point):
    """The bootstrap's point F1 must equal the scores the grid wrote (own population)."""
    cells_csv = pd.concat([pd.read_csv(p) for p in sorted((OUT / "cells").glob("*/*_grouped_*.csv"))])
    cells_csv = cells_csv[(cells_csv["population"] == "own") & ~cells_csv["cls"].str.startswith("MACRO")]
    worst = 0.0
    for q in cells_csv.itertuples():
        v = point["own"][(q.arm, q.model, q.seed, q.unit)][0, cells.cidx[q.cls]]
        if np.isfinite(q.f1) or np.isfinite(v):
            worst = max(worst, abs(q.f1 - v))
    if worst > 1e-9:
        raise AssertionError(f"bootstrap point F1 differs from the grid cells by {worst}")


def do_shares(B):
    import phase11_analysis as A11
    t0 = time.time()
    cells = m6_cells()
    point, reps, _ = A11.replicate(cells, B)
    check_point(cells, point)
    print(f"cells and bootstrap ready, point estimates equal the grid ({time.time() - t0:.0f} s)",
          flush=True)
    models, rows = G.MODELS, []
    for run, base, knob in PAIRS:
        arms = [base, run]
        elig, mins = A11.eligible(cells, arms, models, cells.classes)
        for unit in ("flow", "conversation"):
            for pop in ("own", "common"):
                P = A11.stack(point[pop], arms, models, unit)[0]       # A, M, S, K
                R = A11.stack(reps[pop], arms, models, unit)           # B, A, M, S, K
                d, dr = (P[1] - P[0]).mean(axis=(0, 1)), (R[:, 1] - R[:, 0]).mean(axis=(1, 2))
                for h in A11.h2_rows(BENCH, knob, P, R, cells.classes, elig):
                    k = cells.classes.index(h["cls"])
                    lo, hi = A11.iv(dr[:, k])
                    rows.append({"run": run, "base": base, "knob": knob, "unit": unit,
                                 "population": pop, "cls": h["cls"],
                                 "min_test_conversations": int(mins[h["cls"]]),
                                 "f1_base": P[0, ..., k].mean(), "f1_run": P[1, ..., k].mean(),
                                 "delta_f1": d[k], "delta_lo": lo, "delta_hi": hi,
                                 "setting_share": h["arm_share"], "setting_lo": h["arm_lo"],
                                 "setting_hi": h["arm_hi"], "model_share": h["model_share"],
                                 "model_lo": h["model_lo"], "model_hi": h["model_hi"],
                                 "contrast": h["contrast"], "contrast_lo": h["lo"],
                                 "contrast_hi": h["hi"],
                                 "verdict": h["verdict"].replace("exporter", "setting")})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "knob_shares.csv", index=False)
    write_manifest("m6_shares", inputs=sorted((OUT / "cells").glob("*/*_grouped_*.csv")),
                   outputs=[OUT / "knob_shares.csv"],
                   params={"boot": B, "seed": 0, "split": "grouped", "pairs": PAIRS,
                           "seconds": round(time.time() - t0)})
    show = out[(out["unit"] == "flow") & (out["population"] == "own")]
    print(show[["knob", "cls", "f1_base", "f1_run", "delta_f1", "setting_share", "model_share",
                "verdict"]].round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["map", "hand", "table", "run", "summary", "shares"])
    ap.add_argument("--arms", nargs="*")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    {"map": do_map, "hand": do_hand, "table": do_table, "summary": do_summary,
     "shares": lambda: do_shares(a.boot)}.get(a.what, lambda: do_run(a.arms, a.models))()
