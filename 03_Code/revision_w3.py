"""
Revision week 3 (supervisor feedback of 30 November 2026): retraining runs beside the frozen
Phase 5 grid. Same arm tables, models, Phase 5 tuned settings and seeds as Phase 5 (as in
phase11_ttl.py); only the features, the rows or the split differ. Nothing frozen is overwritten:
every output goes to 04_Results/revision/w3/<variant>/{preds,cells}/<bench>/<arm>/.

  shortcut  M7. CICIDS2017 arms retrained without the TCP initial window, header length and
            minimum segment size fields (SHORTCUT). The NFStream arms have none of them and
            keep their Phase 5 cells.
  harm      M7. CICIDS2017 arms on the harmonized features HARM: the 15 concepts every arm
            carries, each as its release computes it (NFStream bytes include headers, the
            others count payload; durations and gaps are in each release's own unit, which
            does not matter since every arm trains its own model).
  convagg   M3. The harmonized features summed per conversation, one row per conversation
            (sums for counts and durations, max and min for the gap extremes, the gap mean
            weighted by gaps). The number of records is left out: it is the segmentation
            itself. Builds tag "conv" tables in the cache, then trains.
  episode   Campaign dependence. UNSW-NB15 primary arms on an episode held-out split: attack
            episodes (instrument step 3.6) go to test whole, stratified by class, fraction
            0.3, seed s; benign conversations keep the grouped split g<s>. One split for all
            arms, drawn on every episode of the frozen instrument. Not possible on CICIDS2017,
            which has at most five episodes per class (04_Results/phase3/all_episodes.csv).
  full      Full-data check with LightGBM and the MLP, seed 0, grouped split, on the
            phase11_full.py tables (tag "full"); the random forest cells are those of
            Phase 11 (04_Results/phase11/full). First a gate: rf seed 0 on one arm must
            reproduce the Phase 11 predictions (full_repro_check.csv).
  packets   M5. Packets summed per conversation, agreement for every pair of primary arms,
            on the tag "full" tables (every scored conversation); writes
            04_Results/revision/packet_conservation_<tag>.csv. No training.

Usage, from the workspace root, NIDS_CACHE_ROOT set to the rebuilt cache (run_w3.sh):
    .venv/bin/python 03_Code/revision_w3.py shortcut|harm|convagg|episode|full [--bench ...]
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import instrument as I  # noqa: E402
import phase5_data as D  # noqa: E402
import phase5_grid as G  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
W3 = ROOT / "04_Results" / "revision" / "w3"
CIC, UNSW = "CICIDS2017", "UNSW-NB15"
SHORTCUT = re.compile(r"init.?win|header|hdr|seg.?size.?min|min_seg_size", re.I)

CONCEPTS = ["proto", "dur", "fwd_pkts", "bwd_pkts", "fwd_bytes", "bwd_bytes", "syn", "fin", "rst",
            "psh", "ack", "urg", "iat_mean", "iat_max", "iat_min"]
_CFM = ["Protocol", "Flow Duration", None, None, None, None, "SYN Flag Count", "FIN Flag Count",
        "RST Flag Count", "PSH Flag Count", "ACK Flag Count", "URG Flag Count", "Flow IAT Mean",
        "Flow IAT Max", "Flow IAT Min"]


def _cfm(fp, bp, fb, bb):
    return _CFM[:2] + [fp, bp, fb, bb] + _CFM[6:]


_NFS = ["protocol", "bidirectional_duration_ms", "src2dst_packets", "dst2src_packets",
        "src2dst_bytes", "dst2src_bytes"] + [f"bidirectional_{f}_packets" for f in
                                            ("syn", "fin", "rst", "psh", "ack", "urg")] + \
    ["bidirectional_mean_piat_ms", "bidirectional_max_piat_ms", "bidirectional_min_piat_ms"]
HARM = {
    "cic_original": _cfm("Total Fwd Packets", "Total Backward Packets",
                         "Total Length of Fwd Packets", "Total Length of Bwd Packets"),
    "wtmc2021": _cfm("Total Fwd Packet", "Total Bwd packets", "Total Length of Fwd Packet",
                     "Total Length of Bwd Packet"),
    "lycos": ["ip_prot", "flow_duration", "fwd_pkt_cnt", "bwd_pkt_cnt", "fwd_pkt_len_tot",
              "bwd_pkt_len_tot", "flag_SYN", "flag_fin", "flag_rst", "flag_psh", "flag_ack",
              "flag_urg", "iat_mean", "iat_max", "iat_min"],
    "nfs2023_nte": _NFS, "nfs2023_te": _NFS,
    "bccc2017": ["protocol", "duration", "fwd_packets_count", "bwd_packets_count",
                 "fwd_total_payload_bytes", "bwd_total_payload_bytes"] +
                [f"{f}_flag_counts" for f in ("syn", "fin", "rst", "psh", "ack", "urg")] +
                ["packets_IAT_mean", "packet_IAT_max", "packet_IAT_min"],
}
HARM["crisis2022_rpd"] = HARM["wtmc2021"]
SUM = ["dur", "fwd_pkts", "bwd_pkts", "fwd_bytes", "bwd_bytes", "syn", "fin", "rst", "psh", "ack",
       "urg"]
assert all(len(v) == len(CONCEPTS) for v in HARM.values())

_load = G.load_arm


def shortcut_cols(fcols):
    return [c for c in fcols if SHORTCUT.search(c[2:])]


def harmonized(t, arm):
    """The HARM columns of an arm table, renamed to the concepts."""
    cols = ["f:" + c for c in HARM[arm]]
    missing = [c for c in cols if c not in t.columns]
    if missing:
        raise KeyError(f"{arm}: no column {missing}")
    return t[cols].set_axis(["f:" + c for c in CONCEPTS], axis=1)


def per_conversation(t, arm):
    """One row per conversation: meta of the conversation, harmonized features aggregated."""
    h = harmonized(t, arm)
    h["gconv"] = t["gconv"].to_numpy()
    gaps = (h["f:fwd_pkts"] + h["f:bwd_pkts"] - 1).clip(lower=0)
    h["_wm"] = h["f:iat_mean"] * gaps
    h["_w"] = gaps
    g = h.groupby("gconv", sort=True)
    out = g[["f:" + c for c in SUM] + ["_wm", "_w"]].sum()
    out["f:proto"] = g["f:proto"].first()
    out["f:iat_max"] = g["f:iat_max"].max()
    out["f:iat_min"] = g["f:iat_min"].min()
    out["f:iat_mean"] = np.where(out["_w"] > 0, out["_wm"] / out["_w"].where(out["_w"] > 0, 1), 0.0)
    split = [f"g{s}" for s in D.SEEDS]
    meta = t.groupby("gconv", sort=True).agg(
        day=("day", "first"), sched=("sched", "first"), in_all=("in_all", "first"),
        bytes=("bytes", "sum"), **{c: (c, "first") for c in split})
    # the grouped split, the schedule label and in_all are per conversation
    for c in split + ["sched", "in_all"]:
        assert (t.groupby("gconv")[c].nunique() == 1).all(), f"{arm}: {c} varies in a conversation"
    meta["file"], meta["row"] = "", -1
    out = meta.join(out[["f:" + c for c in CONCEPTS]].astype(np.float32))
    return out.reset_index()


def episode_split(bench=UNSW):
    """gconv -> e0..e4 on every scored conversation of the frozen instrument."""
    cfg = I.BENCHMARKS[bench]
    parts = []
    for di, day in enumerate(cfg["days"]):
        c = pd.read_parquet(D.FROZEN / bench / day / "conversations.parquet",
                            columns=["conv", "sched", "episode"])
        c = c[c["sched"] != I.EXCLUDED]
        c["gconv"] = di * 10 ** 8 + c["conv"].to_numpy()
        c["euid"] = bench + "|" + day + "|" + c["episode"].astype(str)
        parts.append(c)
    c = pd.concat(parts, ignore_index=True)
    att = c["episode"].to_numpy() >= 0
    if (c.loc[att].groupby("euid")["sched"].nunique() > 1).any():
        raise AssertionError("an episode holds two classes")
    ep = c.loc[att, ["euid", "sched"]].drop_duplicates("euid")
    out = pd.DataFrame({"gconv": c["gconv"].to_numpy()})
    for s in D.SEEDS:
        test = dict(zip(ep["euid"], I.stratified_hash_split(ep["euid"].to_numpy(),
                                                             ep["sched"].to_numpy(), s)))
        e = np.full(len(c), -1, dtype=np.int8)       # benign: filled from g<s> per arm table
        e[att] = c.loc[att, "euid"].map(test).to_numpy()
        out[f"e{s}"] = e
    return out.set_index("gconv")


def run_shortcut(models=None, seeds=None):
    arms = [a for a in G.PRIMARY_ARMS[CIC] if shortcut_cols(_load(CIC, a)[1])]

    def load_arm(bench, arm, tag="main"):
        t, fcols = _load(bench, arm, tag)
        drop = set(shortcut_cols(fcols))
        return t, [c for c in fcols if c not in drop]
    G.load_arm = load_arm
    return G.run(CIC, arms, models, ["grouped"], seeds, "main", W3 / "shortcut")


def run_harm(models=None, seeds=None):
    def load_arm(bench, arm, tag="main"):
        t, _ = _load(bench, arm, tag)
        h = harmonized(t, arm)
        meta = t[[c for c in t.columns if not c.startswith("f:")]]
        return pd.concat([meta, h], axis=1), list(h.columns)
    G.load_arm = load_arm
    return G.run(CIC, G.PRIMARY_ARMS[CIC], models, ["grouped"], seeds, "main", W3 / "harm")


def build_convagg():
    for arm in G.PRIMARY_ARMS[CIC]:
        t, _ = _load(CIC, arm)
        out = per_conversation(t, arm)
        p = D.CACHE / "conv" / CIC / f"{arm}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        D.R.write_atomic(out.to_parquet, p, index=False)
        print(f"convagg {arm}: {len(t):,} records -> {len(out):,} conversations", flush=True)


def run_convagg(models=None, seeds=None):
    build_convagg()
    return G.run(CIC, G.PRIMARY_ARMS[CIC], models, ["grouped"], seeds, "conv", W3 / "convagg")


def run_episode(models=None, seeds=None):
    es = episode_split()

    def load_arm(bench, arm, tag="main"):
        t, fcols = _load(bench, arm, tag)
        e = es.reindex(t["gconv"].to_numpy())
        if e.isna().any().any():
            raise AssertionError(f"{arm}: conversations without an episode split")
        for s in D.SEEDS:
            v = e[f"e{s}"].to_numpy()
            t[f"e{s}"] = np.where(v < 0, t[f"g{s}"].to_numpy(), v)
        return t, fcols
    G.load_arm = load_arm
    G.SPLITS["episode"] = "e"
    return G.run(UNSW, G.PRIMARY_ARMS[UNSW], models, ["episode"], seeds, "main", W3 / "episode")


def handcheck(n=10, seed=7):
    """Gate 3: n conversations of the aggregation and n episodes of the split, each re-derived
    with plain loops (asserted) and written out for reading: handcheck.md."""
    rng = np.random.default_rng(seed)
    lines = ["# Week 3 hand check (gate 3)", "",
             "## Conversation aggregation, CICIDS2017 cic_original (multi-record conversations)", ""]
    t, _ = _load(CIC, "cic_original")
    agg = per_conversation(t, "cic_original").set_index("gconv")
    sizes = t.groupby("gconv").size()
    picks = list(rng.choice(sizes[(sizes > 1) & (t.groupby("gconv")["sched"].first() != "benign")
                                  ].index, n // 2, replace=False)) + \
        list(rng.choice(sizes[(sizes > 1) & (t.groupby("gconv")["sched"].first() == "benign")
                              ].index, n - n // 2, replace=False))
    h = harmonized(t, "cic_original")
    for g in picks:
        rec = h[t["gconv"].to_numpy() == g]
        want = {c: float(sum(rec[f"f:{c}"])) for c in SUM}
        want["iat_max"], want["iat_min"] = float(max(rec["f:iat_max"])), float(min(rec["f:iat_min"]))
        gaps = [max(0.0, a + b - 1) for a, b in zip(rec["f:fwd_pkts"], rec["f:bwd_pkts"])]
        want["iat_mean"] = (sum(m * w for m, w in zip(rec["f:iat_mean"], gaps)) / sum(gaps)
                            if sum(gaps) > 0 else 0.0)
        got = agg.loc[g]
        for c, v in want.items():
            assert np.isclose(float(got[f"f:{c}"]), v, rtol=1e-5, atol=1e-3), (g, c, got[f"f:{c}"], v)
        lines += [f"conversation {g} ({got['sched']}, {len(rec)} records): records",
                  "", "```", rec[["f:" + c for c in ("dur", "fwd_pkts", "bwd_pkts", "fwd_bytes",
                                                    "bwd_bytes", "syn", "fin", "iat_mean")]]
                  .to_string(index=False), "```",
                  "aggregate: " + ", ".join(f"{c} {float(got['f:' + c]):g}" for c in
                                            ("dur", "fwd_pkts", "bwd_pkts", "fwd_bytes",
                                             "bwd_bytes", "syn", "fin", "iat_mean")) +
                  " (re-derived: equal)", ""]
    lines += ["## Episode held-out split, UNSW-NB15 seed 0", ""]
    es = episode_split()
    cfg = I.BENCHMARKS[UNSW]
    conv = []
    for di, day in enumerate(cfg["days"]):
        c = pd.read_parquet(D.FROZEN / UNSW / day / "conversations.parquet",
                            columns=["conv", "sched", "episode", "cs", "a_ip", "b_ip"])
        c["gconv"] = di * 10 ** 8 + c["conv"].to_numpy()
        c["day"] = day
        conv.append(c[c["episode"] >= 0])
    conv = pd.concat(conv, ignore_index=True)
    conv["e0"] = es["e0"].reindex(conv["gconv"]).to_numpy()
    eps = conv.groupby(["day", "episode"]).size()
    for day, ep in [eps.index[i] for i in rng.choice(len(eps), n, replace=False)]:
        g = conv[(conv["day"] == day) & (conv["episode"] == ep)].sort_values("cs")
        assert g["e0"].nunique() == 1 and g["sched"].nunique() == 1, (day, ep)
        lines.append(f"- {day} episode {ep}: {g['sched'].iloc[0]}, {len(g)} conversations, "
                     f"hosts {g['a_ip'].iloc[0]} and {g['b_ip'].iloc[0]}, "
                     f"{g['cs'].min():.0f} to {g['cs'].max():.0f} s, "
                     f"{'test' if g['e0'].iloc[0] == 1 else 'train'} as a whole")
    out = W3 / "handcheck.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"handcheck: {2 * n} cases re-derived, written {out}")


PKTS = {arm: cols[2:4] for arm, cols in HARM.items()}
PKTS.update({"unsw_dedup": ["Spkts", "Dpkts"], "nf_unsw_v3": ["IN_PKTS", "OUT_PKTS"],
             "cic_unsw": ["Total Fwd Packet", "Total Bwd packets"]})


def conv_packets(bench, arm, tag):
    """Packets per conversation of one arm (both directions, every record summed)."""
    cols = ["gconv", "sched"] + (["dup"] if arm == "unsw_dedup" else []) + \
        ["f:" + c for c in PKTS[arm]]
    t = pd.read_parquet(D.CACHE / tag / bench / f"{G.source_arm(bench, arm)}.parquet",
                        columns=cols)
    if arm == "unsw_dedup":
        t = t[~t["dup"]]
    t["pk"] = t["f:" + PKTS[arm][0]].astype(float) + t["f:" + PKTS[arm][1]].astype(float)
    g = t.groupby("gconv", sort=True)
    return g["pk"].sum(), g["sched"].first()


def pair_rows(bench, a, c, pa, pc, sched):
    """Agreement of the packet totals of arms a and c on the conversations both hold."""
    x = pd.concat([pa.rename("a"), pc.rename("c")], axis=1, join="inner")
    hi = x.max(axis=1).to_numpy()
    rel = np.where(hi > 0, (x["a"] - x["c"]).abs().to_numpy() / np.where(hi > 0, hi, 1), 0.0)
    grp = np.where(sched.reindex(x.index).to_numpy() == "benign", "benign", "attack")
    more = np.sign((x["a"] - x["c"]).to_numpy())
    rows = []
    for gname in ("all", "attack", "benign"):
        m = np.ones(len(rel), bool) if gname == "all" else grp == gname
        if not m.any():
            continue
        r = rel[m]
        rows.append({"benchmark": bench, "arm_a": a, "arm_b": c, "group": gname,
                     "conversations": int(m.sum()), "exact": float((r == 0).mean()),
                     "within_1pct": float((r <= 0.01).mean()),
                     "within_5pct": float((r <= 0.05).mean()),
                     "median_rel_diff": float(np.median(r)),
                     "a_more": float((more[m] > 0).mean()), "b_more": float((more[m] < 0).mean())})
    return rows


def packets(tag="full"):
    """M5. Packet conservation: for every pair of primary arms, how often the packets summed
    per conversation agree. Packet counts have no payload or header definition to differ on,
    but a release may still read a different copy (NFS-2023: deduplicated input), drop
    records, or count packets by its own rule; the table does not say which."""
    rows = []
    for bench in (CIC, UNSW):
        arms = G.PRIMARY_ARMS[bench]
        pk, sched = {}, None
        for arm in arms:
            pk[arm], s = conv_packets(bench, arm, tag)
            sched = s if sched is None else sched.combine_first(s)
            print(f"packets {bench} {arm}: {len(pk[arm]):,} conversations", flush=True)
        for i, a in enumerate(arms):
            for c in arms[i + 1:]:
                rows += pair_rows(bench, a, c, pk[a], pk[c], sched)
    d = pd.DataFrame(rows)
    out = W3.parent / f"packet_conservation_{tag}.csv"
    d.to_csv(out, index=False)
    print(d[d["group"] == "all"].round(4).to_string())
    return d


def _selfcheck():
    s = pd.Series({1: "benign", 2: "dos", 3: "dos"})
    r = pair_rows("b", "x", "y", pd.Series({1: 10.0, 2: 4.0, 3: 0.0}),
                  pd.Series({1: 10.0, 2: 5.0, 3: 0.0, 4: 7.0}), s)
    al = r[0]
    assert al["conversations"] == 3 and abs(al["exact"] - 2 / 3) < 1e-12      # conv 4 not shared
    assert abs(al["median_rel_diff"] - 0.0) < 1e-12 and abs(al["b_more"] - 1 / 3) < 1e-12
    assert r[1]["group"] == "attack" and r[1]["conversations"] == 2 and r[1]["exact"] == 0.5


FULL_REPRO_ARM = {UNSW: "nf_unsw_v3", CIC: "lycos"}


def full_repro_gate(bench):
    """Gate before trusting the rebuilt full-data tables: the random forest, seed 0, on one arm
    must give predictions identical to the frozen Phase 11 run (04_Results/phase11/full)."""
    arm = FULL_REPRO_ARM[bench]
    G.run(bench, [arm], ["rf"], ["grouped"], [0], "full", W3 / "full_repro")
    rel = Path("preds") / bench / arm / "rf_grouped_s0.parquet"
    new = pd.read_parquet(W3 / "full_repro" / rel)
    old = pd.read_parquet(ROOT / "04_Results" / "phase11" / "full" / rel)
    same = len(new) == len(old) and (new["i"].to_numpy() == old["i"].to_numpy()).all() and \
        (new["pred"].astype(str).to_numpy() == old["pred"].astype(str).to_numpy()).all()
    p = W3 / "full_repro_check.csv"
    row = pd.DataFrame([{"benchmark": bench, "arm": arm, "cell": "rf_grouped_s0",
                         "n_test": len(new), "preds_identical": bool(same)}])
    # this benchmark's row replaces any earlier one: a resumed step must not add a second row
    old = pd.read_csv(p) if p.is_file() else row.iloc[:0]
    D.R.write_atomic(pd.concat([old[old["benchmark"] != bench], row], ignore_index=True).to_csv,
                     p, index=False)
    if not same:
        raise AssertionError(f"{bench} {arm}: full-data predictions differ from Phase 11")


def run_full(bench, models=None):
    full_repro_gate(bench)
    return G.run(bench, G.PRIMARY_ARMS[bench], models or ["lgbm", "mlp"], ["grouped"], [0],
                 "full", W3 / "full")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["shortcut", "harm", "convagg", "episode", "full", "handcheck",
                                        "packets"])
    ap.add_argument("--bench", default=CIC)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--tag", default="full", help="packets: cache tag of the arm tables")
    a = ap.parse_args()
    _selfcheck()
    if a.what == "packets":
        packets(a.tag)
        sys.exit(0)
    if a.what == "handcheck":
        handcheck()
        sys.exit(0)
    if a.what == "full":
        tm = run_full(a.bench, a.models)
    else:
        tm = {"shortcut": run_shortcut, "harm": run_harm, "convagg": run_convagg,
              "episode": run_episode}[a.what](a.models, a.seeds)
    print(tm.to_string())
