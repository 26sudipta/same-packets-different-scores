"""
M5 (feedback of 30 November 2026): semi-automated audit of 300 stratified conversations.

The question behind the audit: how often is the instrument's alignment of the published
flow releases (conversation key, interval, boundary, label, record pairing) wrong, judged
by something other than the instrument itself? This script does the machine half. It
draws the sample, re-derives every checkable property of each sampled conversation from
the stored normalised record rows (no pcap, no new extraction), writes the evidence needed
to locate each source record, and writes a blank sheet for the human half. It never calls
a case correct: a case with no machine flag is "unflagged", nothing more, until a person
has filled in the adjudication fields.

Sampling frame. Every conversation of every day table of the frozen instrument
(04_Results/instrument/<bench>/<day>/conversations.parquet): five CICIDS2017 days and two
UNSW-NB15 days, excluded conversations included as their own status. Stratum =
benchmark x day x status x difficulty.
  status      the schedule label (benign, excluded, or the attack class)
  difficulty  "simple": every defining arm holds exactly one record, no arm holds more than
              one, and no other conversation shares the endpoint key. "hard": anything else
              (an arm splits the conversation, a defining arm is absent, or the key is
              shared, so a boundary decision had to be made).
Allocation. The total n is split between the benchmarks (default half each). Inside a
benchmark every stratum gets min(population, floor) cases, the rest in proportion to the
square root of the stratum population, capped at the population, largest remainder first.
That keeps rare attack classes and hard cases in the sample, which proportional
allocation would not. Each case carries the design weight N_h / n_h.
Draw. Inside a stratum the conversations are ranked by SHA-256 of
seed|benchmark|day|key|start and the n_h smallest are taken. No random state: the draw does
not depend on row order, the conversation numbering or the library version, and the sample
for a smaller n is a subset of the sample for a larger n.

Machine screen. Three kinds of columns, never mixed:
  ctx_*   context and difficulty, descriptive only
  num_*   numbers the flags are made from (so a reviewer can apply a different threshold)
  scr_*   0/1 flags. Tier A flags are integrity checks (the stored table disagrees with
          a re-derivation from the stored record rows); tier B flags mark boundary or
          ambiguity cases where a person has to decide. review_tier is A, B or none.
Re-derivation uses only the stored record rows (arm, five tuple, interval, own label,
direction) and, for the labels, the schedule rules and the UNSW ground truth file. What it
does not use as truth: the stored conversation spans, counts, initiator, direction flags,
label and pairs. They are compared with the re-derivation, not trusted. What it does
share with the instrument: the schedule rule constants (instrument.CIC_SCHEDULE, a
transcription of the LYCOS labelling.py, to be checked against that file once by a person)
and the parsing of the ground truth file (instrument.load_unsw_gt). For the minute clock
arm the candidate conversations are taken from the stored spans of the same key.

Memory. Nothing is loaded whole except the conversation table of one day (needed for the
frame) and, afterwards, only the rows of the sampled conversations: the record and pair
tables are streamed in batches and filtered. The combined records of all days are never in
memory.

Usage, from the workspace root:
    .venv/bin/python 03_Code/feedback_alignment_audit.py
    .venv/bin/python 03_Code/feedback_alignment_audit.py --draw-only
    .venv/bin/python 03_Code/feedback_alignment_audit.py --selftest

Output, in 04_Results/revision/alignment_audit/ (see README.md there). Files under private/
hold IP addresses and are not for publication; a .gitignore in the folder keeps them out of git.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import instrument as I  # noqa: E402
import releases as R  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / "04_Results" / "instrument"
OUT = ROOT / "04_Results" / "revision" / "alignment_audit"

DAYS = [(b, d) for b, cfg in I.BENCHMARKS.items() for d in cfg["days"]]
SEEDS = I.SEEDS
EPS = 1e-5            # seconds; stored times are float64 epoch seconds
RES = R.RESOLUTION
PAIR_CAP = 4_000_000  # largest outer comparison made for the maximality check

TIER_A = ["scr_key_mismatch", "scr_span_mismatch", "scr_count_mismatch", "scr_rev_mismatch",
          "scr_initiator_not_earliest", "scr_gap_violation", "scr_split_inconsistent",
          "scr_sched_mismatch", "scr_attempted_mismatch", "scr_pair_violation",
          "scr_pair_11_mismatch", "scr_pair_not_maximal", "scr_nondef_remap",
          "scr_nondef_unreachable"]
TIER_B = ["scr_gap_near", "scr_window_edge", "scr_overlap_rule_differs",
          "scr_initiator_conflict", "scr_nondef_ambiguous", "scr_start_gap_large",
          "scr_arm_span_disjoint", "scr_label_split", "scr_label_unanimous_dissent",
          "scr_gt_multi_cat", "scr_gt_tol_dependent", "scr_attempted_only"]

HUMAN_FIELDS = ["h_reviewer", "h_review_date", "h_key_ok", "h_span_ok", "h_boundary_ok",
                "h_label_ok", "h_pairing_ok", "h_direction_ok", "h_overall", "h_error_type",
                "h_notes", "h_second_reviewer", "h_second_overall"]


# ---------------------------------------------------------------------------
# small pure helpers

def h64(s):
    """63 bit deterministic hash of a string."""
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "big") >> 1


def allocate(pop, total, floor):
    """Cases per stratum: floor first, the rest in proportion to sqrt(population),
    capped at the population, largest remainder first, ties by stratum name."""
    keys = sorted(pop)
    for f in range(floor, 0, -1):
        alloc = {k: min(pop[k], f) for k in keys}
        if sum(alloc.values()) <= total:
            break
    else:
        raise ValueError(f"{len(keys)} strata do not fit in {total} cases even with one each")
    rem = total - sum(alloc.values())
    while rem > 0:
        open_ = [k for k in keys if alloc[k] < pop[k]]
        if not open_:
            break
        w = {k: math.sqrt(pop[k]) for k in open_}
        tw = sum(w.values())
        raw = {k: min(pop[k] - alloc[k], rem * w[k] / tw) for k in open_}
        add = {k: int(math.floor(raw[k])) for k in open_}
        g = sum(add.values())
        if g == 0:
            order = sorted(open_, key=lambda k: (-(raw[k] - add[k]), -w[k], k))
            for k in order[:rem]:
                alloc[k] += 1
            rem -= min(rem, len(order))
        else:
            for k in open_:
                alloc[k] += add[k]
            rem -= g
    return alloc


def internal_gap(t0, t1):
    """Largest idle gap inside one set of records: start of each record (in start order)
    minus the latest end of all earlier ones. nan for fewer than two records."""
    if len(t0) < 2:
        return float("nan")
    o = np.lexsort((t1, t0))
    s, e = np.asarray(t0)[o], np.asarray(t1)[o]
    return float((s[1:] - np.maximum.accumulate(e)[:-1]).max())


def _side(xi, xp, yi, yp, ia, ib, pa, pb):
    return ((ia is None or xi == ia) and (pa is None or xp == pa) and
            (ib is None or yi == ib) and (pb is None or yp == pb))


def cic_expected(day, a_ip, a_port, b_ip, b_port, kproto, cs, ce):
    """Schedule label of one CICIDS2017 conversation, re-evaluated from the rule table.
    Returns (label under the start rule, label under the overlap rule, distance in seconds
    from cs to the nearest window edge or drop time of a rule whose endpoints match)."""
    labs = {}
    edge = float("inf")
    for rule in ("start", "overlap"):
        lab = I.BENIGN
        for (d, name, ia, ib, pa, pb, pr, wins) in I.CIC_SCHEDULE:
            if d != day:
                continue
            if not (_side(a_ip, a_port, b_ip, b_port, ia, ib, pa, pb) or
                    _side(b_ip, b_port, a_ip, a_port, ia, ib, pa, pb)):
                continue
            if pr is not None and kproto != pr:
                continue
            if wins is None:
                lab = name
                continue
            for ws, we in wins:
                if rule == "start":
                    inw = ws <= cs <= we
                    edge = min(edge, abs(cs - ws), abs(cs - we))
                else:
                    inw = cs <= we and ce >= ws
                if inw:
                    lab = name
        for (d, why, ip, _, after, _) in I.CIC_EXCLUDE:
            if d != day:
                continue
            ok = True
            if ip is not None:
                ok = ok and (a_ip == ip or b_ip == ip)
            if after is not None:
                ok = ok and ((cs > after) if ip is not None else (cs >= after))
                if rule == "start" and (ip is None or a_ip == ip or b_ip == ip):
                    edge = min(edge, abs(cs - after))
            if ok:
                lab = I.EXCLUDED
        labs[rule] = lab
    return labs["start"], labs["overlap"], (edge if np.isfinite(edge) else float("nan"))


def top_label(labels):
    """Most frequent label, ties alphabetical, benign when empty (the instrument's rule)."""
    if len(labels) == 0:
        return I.BENIGN
    vc = pd.Series(list(labels)).value_counts()
    return sorted(vc.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def own_conv_label(own):
    atk = [x for x in own if x != I.BENIGN]
    return top_label(atk)


def stream_filter(path, columns, col, values, batch=200_000):
    """Rows of a parquet file whose column col is in values, read in batches."""
    import pyarrow.parquet as pq
    vals = values if isinstance(values, set) else set(values)
    pf = pq.ParquetFile(str(path))
    names = set(pf.schema_arrow.names)
    cols = [c for c in columns if c in names]
    if col not in cols:
        raise SystemExit(f"{path} has no column {col}")
    out = []
    for b in pf.iter_batches(batch_size=batch, columns=cols):
        df = b.to_pandas()
        m = df[col].isin(vals)
        if m.any():
            out.append(df[m])
    if not out:
        return pd.DataFrame(columns=cols)
    return pd.concat(out, ignore_index=True)


def short_day(bench, day):
    return day[:3] if bench == "CICIDS2017" else day[5:].replace("-", "")


def case_id(bench, day, conv):
    return f"{'CIC' if bench == 'CICIDS2017' else 'UNSW'}-{short_day(bench, day)}-c{int(conv):07d}"


# ---------------------------------------------------------------------------
# pass 1: frame, strata, draw

def frame_day(bench, day, frozen, seed):
    """Compact frame of one day: conv, status, hard, h. Only the conversation table is read."""
    cfg = I.BENCHMARKS[bench]
    arms, defining = cfg["arms"], cfg["defining"]
    path = frozen / bench / day / "conversations.parquet"
    if not path.is_file():
        raise SystemExit(f"missing {path}; build it with 03_Code/build_instrument.py {bench} {day}")
    cols = ["conv", "key_str", "sched", "cs"] + [f"n_{a}" for a in arms]
    t = pd.read_parquet(path, columns=cols)
    n_all = t[[f"n_{a}" for a in arms]].to_numpy()
    n_def = t[[f"n_{a}" for a in defining]].to_numpy()
    kcount = t.groupby("key_str")["conv"].transform("size").to_numpy()
    hard = (n_all > 1).any(axis=1) | (n_def == 0).any(axis=1) | (kcount > 1)
    pre = f"{seed}|{bench}|{day}|"
    h = np.fromiter((h64(pre + k + "|" + f"{c:.6f}") for k, c in zip(t["key_str"], t["cs"])),
                    dtype=np.int64, count=len(t))
    f = pd.DataFrame({"conv": t["conv"].to_numpy(np.int64),
                      "status": pd.Categorical(t["sched"].astype(str)),
                      "hard": hard, "h": h})
    return f


def draw(frames, alloc):
    """Chosen rows per day with stratum, rank and hash."""
    chosen = {}
    for (bench, day), f in frames.items():
        f = f.sort_values(["status", "hard", "h", "conv"], kind="mergesort")
        parts = []
        for (s, hd), g in f.groupby(["status", "hard"], observed=True):
            n = alloc.get((bench, day, str(s), bool(hd)), 0)
            if n:
                x = g.head(n).copy()
                x["rank"] = np.arange(len(x))
                parts.append(x)
        chosen[(bench, day)] = pd.concat(parts, ignore_index=True) if parts else f.head(0)
    return chosen


# ---------------------------------------------------------------------------
# pass 2: re-derivation per conversation

def span_of(rec, defining):
    d = rec[rec["arm"].isin(defining)]
    base = d if len(d) else rec
    return float(base["t0"].min()), float(base["t1"].max()), len(d) > 0


def keys_of(rec):
    ea = rec["src"].astype(str) + ":" + rec["sport"].astype(str)
    eb = rec["dst"].astype(str) + ":" + rec["dport"].astype(str)
    kp = rec["proto"].where(rec["proto"].isin(I.KEY_PROTOS), -1).astype(np.int64)
    lo, hi = ea.where(ea <= eb, eb), eb.where(ea <= eb, ea)
    return lo + "|" + hi + "|" + kp.astype(str), ea


def check_pairs(rec, pairs_c, arms):
    """Independent checks of the stored pairs of one conversation.
    viol: a stored pair that leaves the conversation, joins the wrong arms, does not
    overlap, repeats a record, or has a stored overlap that differs from the records.
    mis11: arm pairs with one record each where the pair should exist (intervals
    overlap) and does not, or exists though the intervals do not overlap.
    nonmax: arm pairs with a free record on both sides that overlap each other (a greedy
    one to one assignment is maximal, so none should be left)."""
    t0 = rec.set_index("idx")["t0"]
    t1 = rec.set_index("idx")["t1"]
    byarm = {a: g for a, g in rec.groupby("arm")}
    viol = mis11 = nonmax = n11_exp = n11_found = 0
    for a, b in combinations(arms, 2):
        ra, rb = byarm.get(a), byarm.get(b)
        sp = pairs_c[(pairs_c["arm_a"] == a) & (pairs_c["arm_b"] == b)] if len(pairs_c) else pairs_c
        if ra is None or rb is None:
            if len(sp):
                viol += 1
            continue
        ia, ib = set(ra["idx"]), set(rb["idx"])
        if len(sp):
            bad = (~sp["ia"].isin(ia)) | (~sp["ib"].isin(ib))
            dup = sp["ia"].duplicated() | sp["ib"].duplicated()
            ok = ~bad
            ov = (np.minimum(t1.reindex(sp["ib"]).to_numpy(), t1.reindex(sp["ia"]).to_numpy()) -
                  np.maximum(t0.reindex(sp["ib"]).to_numpy(), t0.reindex(sp["ia"]).to_numpy()))
            noov = ~(ov > I.PAIR_TOL)
            offov = np.abs(ov - sp["ov"].to_numpy(dtype=float)) > 1e-6
            viol += int((bad | dup | (ok & (noov | offov))).sum() > 0)
        if len(ra) == 1 and len(rb) == 1:
            o = min(ra["t1"].iloc[0], rb["t1"].iloc[0]) - max(ra["t0"].iloc[0], rb["t0"].iloc[0])
            exp = o > I.PAIR_TOL
            n11_exp += int(exp)
            n11_found += int(len(sp) > 0)
            mis11 += int(exp != (len(sp) > 0))
        else:
            fa = ra[~ra["idx"].isin(set(sp["ia"]))] if len(sp) else ra
            fb = rb[~rb["idx"].isin(set(sp["ib"]))] if len(sp) else rb
            if len(fa) and len(fb) and len(ra) * len(rb) <= I.CAND_CAP and len(fa) * len(fb) <= PAIR_CAP:
                ov = (np.minimum(fa["t1"].to_numpy()[:, None], fb["t1"].to_numpy()[None, :]) -
                      np.maximum(fa["t0"].to_numpy()[:, None], fb["t0"].to_numpy()[None, :]))
                nonmax += int((ov > I.PAIR_TOL).any())
    return dict(viol=viol, mis11=mis11, nonmax=nonmax, n11_exp=n11_exp, n11_found=n11_found)


def nondef_check(nd, kcs, kce, kconv, conv, T, max_check):
    """Re-run the mapping of minute clock records to conversations of the same key.
    kcs, kce, kconv: spans (stored) of the conversations of this key that hold defining
    records, sorted by start. Returns counts of records whose best candidate is another
    conversation, with no reachable candidate, and with two or more reachable ones."""
    remap = unreach = multi = checked = 0
    order = np.argsort(kcs, kind="mergesort")
    kcs, kce, kconv = kcs[order], kce[order], kconv[order]
    for t0, t1, r in zip(nd["t0"].to_numpy()[:max_check], nd["t1"].to_numpy()[:max_check],
                         nd["arm"].map(RES).to_numpy(float)[:max_check]):
        checked += 1
        tl = t0 + r
        dur = t1 - tl
        j = int(np.searchsorted(kcs, tl, side="right")) - 1
        best, bs, nreach = None, np.inf, 0
        for k in range(I.MAP_K):
            jj = j - k
            if jj < 0:
                break
            if t0 <= kce[jj] + T:
                nreach += 1
                sc = abs(dur - (kce[jj] - kcs[jj]))
                if sc < bs - 1e-9:
                    bs, best = sc, kconv[jj]
        if best is None:
            unreach += 1
        elif best != conv:
            remap += 1
        multi += int(nreach > 1)
    return remap, unreach, multi, checked


def screen_conversation(bench, day, tr, rec, kgd, n_on_key, nb, pairs_c, gt_k, a):
    """All machine columns of one sampled conversation, and the evidence lines for the text file.
    tr: stored conversation row; rec: its stored record rows; kgd: conversations of the same key
    that hold defining records (stored conv, cs, ce); nb: recomputed spans of the neighbours."""
    cfg = I.BENCHMARKS[bench]
    arms, defining = cfg["arms"], cfg["defining"]
    T = a.gap
    row = {}
    rec = rec.sort_values(["t0", "arm", "idx"], kind="mergesort").reset_index(drop=True)
    cs, ce, has_def = span_of(rec, defining)
    base = rec[rec["arm"].isin(defining)] if has_def else rec
    flags = {}

    # span and counts
    row["num_span_s"] = ce - cs
    row["num_cs_delta_s"] = cs - float(tr["cs"])
    row["num_ce_delta_s"] = ce - float(tr["ce"])
    flags["scr_span_mismatch"] = abs(row["num_cs_delta_s"]) > EPS or abs(row["num_ce_delta_s"]) > EPS
    cnt = rec.groupby("arm").size()
    for x in arms:
        row[f"cnt_{x}"] = int(cnt.get(x, 0))
    flags["scr_count_mismatch"] = any(row[f"cnt_{x}"] != int(tr[f"n_{x}"]) for x in arms)

    # key
    ks, src_ep = keys_of(rec)
    flags["scr_key_mismatch"] = ks.nunique() != 1 or str(ks.iloc[0]) != str(tr["key_str"])
    key = str(ks.iloc[0])

    # direction and initiator
    ini = f"{tr['a_ip']}:{int(tr['a_port'])}"
    rev_re = (src_ep != ini).to_numpy()
    flags["scr_rev_mismatch"] = bool((rev_re != rec["rev"].to_numpy(dtype=bool)).any())
    res_b = base["arm"].map(RES).to_numpy(float)
    first = float(base["t0"].min())
    res_first = res_b[int(np.argmin(base["t0"].to_numpy()))]
    near_first = (base["t0"].to_numpy() - first) < np.maximum(res_b, res_first) + 1e-9
    first_eps = set(src_ep.loc[base.index[near_first]]) if len(base) else set()
    flags["scr_initiator_not_earliest"] = ini not in first_eps
    flags["scr_initiator_conflict"] = len(first_eps) > 1
    row["num_first_endpoints"] = len(first_eps)

    # conversation gap boundaries
    dd = rec[rec["arm"].isin(defining)]
    ig = internal_gap(dd["t0"].to_numpy(), dd["t1"].to_numpy()) if has_def else float("nan")
    gp = gn = float("nan")
    prev_ends = [e for (_, e) in nb.get("prev", [])]
    if has_def and prev_ends:
        gp = cs - max(prev_ends)
    if has_def and nb.get("next") is not None:
        gn = nb["next"][0] - max([ce] + prev_ends)
    row["num_internal_gap_s"], row["num_gap_prev_s"], row["num_gap_next_s"] = ig, gp, gn
    flags["scr_gap_violation"] = bool((np.isfinite(ig) and ig > T + EPS) or
                                      (np.isfinite(gp) and gp <= T) or
                                      (np.isfinite(gn) and gn <= T))
    near = [g for g in (ig, gp, gn) if np.isfinite(g)]
    lo, hi = a.near_low * T, a.near_high * T
    near_int = np.isfinite(ig) and ig >= lo
    near_nb = any(T < g <= hi for g in (gp, gn) if np.isfinite(g))
    flags["scr_gap_near"] = bool(near_int or near_nb)

    # per arm first start, last end, disjoint spans
    fs = {x: float(g["t0"].min()) for x, g in rec.groupby("arm") if x in defining}
    le = {x: float(g["t1"].max()) for x, g in rec.groupby("arm") if x in defining}
    sg = 0.0
    disjoint = False
    for x, y in combinations(sorted(fs), 2):
        sg = max(sg, fs[y] - (fs[x] + RES[x]), fs[x] - (fs[y] + RES[y]))
        if max(fs[x], fs[y]) - min(le[x], le[y]) > max(RES[x], RES[y]):
            disjoint = True
    row["num_start_gap_s"] = sg if len(fs) > 1 else float("nan")
    row["num_end_gap_s"] = (max(le.values()) - min(le.values())) if len(le) > 1 else float("nan")
    flags["scr_start_gap_large"] = bool(len(fs) > 1 and sg > a.start_gap)
    flags["scr_arm_span_disjoint"] = disjoint
    bs = [float(g["bytes"].sum()) for x, g in rec.groupby("arm") if x in defining]
    bs = [x for x in bs if x > 0]
    row["num_bytes_ratio_max_min"] = (max(bs) / min(bs)) if len(bs) > 1 else float("nan")

    # minute clock records
    nd = rec[~rec["arm"].isin(defining)]
    row["num_nondef_records"] = len(nd)
    remap = unreach = multi = checked = 0
    if len(nd) and has_def and len(kgd):
        remap, unreach, multi, checked = nondef_check(
            nd, kgd["cs"].to_numpy(float), kgd["ce"].to_numpy(float),
            kgd["conv"].to_numpy(np.int64), int(tr["conv"]), T, a.max_nondef_check)
    row["num_nondef_checked"], row["num_nondef_remap"] = checked, remap
    row["num_nondef_unreachable"], row["num_nondef_multi_candidate"] = unreach, multi
    flags["scr_nondef_remap"], flags["scr_nondef_unreachable"] = remap > 0, unreach > 0
    flags["scr_nondef_ambiguous"] = multi > 0

    # labels
    own = {x: own_conv_label(g["own"]) for x, g in rec.groupby("arm")}
    for x in arms:
        row[f"own_{x}"] = own.get(x, "")
    stored = str(tr["sched"])
    first_rec = rec.iloc[0]
    if bench == "CICIDS2017":
        kp = int(I.KEY_PROTOS.__contains__(int(first_rec["proto"])) and int(first_rec["proto"]) or -1)
        exp, exp_alt, edge = cic_expected(day, str(first_rec["src"]), int(first_rec["sport"]),
                                          str(first_rec["dst"]), int(first_rec["dport"]), kp, cs, ce)
        row["num_window_edge_s"] = edge
        flags["scr_window_edge"] = bool(np.isfinite(edge) and edge < a.window_edge)
        flags["scr_overlap_rule_differs"] = exp != exp_alt
        row["num_gt_n_categories"] = np.nan
        flags["scr_gt_multi_cat"] = flags["scr_gt_tol_dependent"] = False
        gt_lines = []
    else:
        edge = float("nan")
        row["num_window_edge_s"] = edge
        flags["scr_window_edge"] = flags["scr_overlap_rule_differs"] = False
        gt_lines = []
        if gt_k is not None and len(gt_k):
            m1 = gt_k[(gt_k["t0"] <= ce + 1.0) & (gt_k["t1"] >= cs - 1.0)]
            m0 = gt_k[(gt_k["t0"] <= ce) & (gt_k["t1"] >= cs)]
        else:
            m1 = m0 = pd.DataFrame({"label": [], "t0": [], "t1": [], "gt_row": []})
        exp = top_label(list(m1["label"]))
        exp_alt = exp  # UNSW has one label rule, so no alternative window rule
        row["num_gt_n_categories"] = int(m1["label"].nunique())
        row["num_gt_rows_matched"] = len(m1)
        flags["scr_gt_multi_cat"] = row["num_gt_n_categories"] > 1
        flags["scr_gt_tol_dependent"] = top_label(list(m0["label"])) != exp
        gt_lines = [f"   gt row {int(r.gt_row)} (file line {int(r.gt_row) + 2}) {r.label} "
                    f"[{r.t0:.0f}, {r.t1:.0f}]" for r in m1.head(8).itertuples()]
    row["ctx_sched_stored"], row["ctx_sched_recomputed"] = stored, exp
    flags["scr_sched_mismatch"] = exp != stored
    defl = {x: own[x] for x in defining if x in own}
    flags["scr_label_split"] = len(set(defl.values())) > 1
    flags["scr_label_unanimous_dissent"] = bool(
        len(defl) >= 2 and len(set(defl.values())) == 1 and stored != I.EXCLUDED and
        next(iter(defl.values())) != stored)
    row["num_arms_disagree_sched"] = int(sum(v != stored for v in own.values()))
    w = rec[rec["arm"] == "wtmc2021"]
    if len(w):
        watk = w["own"] != I.BENIGN
        att_only = bool((watk & w["own_att"].astype(bool)).any() and not (watk & ~w["own_att"].astype(bool)).any())
    else:
        att_only = False
    flags["scr_attempted_only"] = att_only
    flags["scr_attempted_mismatch"] = bool(att_only != bool(tr["wtmc_attempted_only"]))

    # splits
    bad = False
    for s in SEEDS:
        c = f"g{s}"
        if c in rec.columns and c in tr.index:
            v = rec[c].unique()
            bad = bad or len(v) != 1 or int(v[0]) != int(tr[c])
    flags["scr_split_inconsistent"] = bad

    # pairs
    pc = check_pairs(rec, pairs_c, arms)
    row["num_pairs_stored"] = len(pairs_c)
    row["num_pairs_11_expected"], row["num_pairs_11_found"] = pc["n11_exp"], pc["n11_found"]
    flags["scr_pair_violation"] = pc["viol"] > 0
    flags["scr_pair_11_mismatch"] = pc["mis11"] > 0
    flags["scr_pair_not_maximal"] = pc["nonmax"] > 0

    # context
    row["ctx_n_records"] = len(rec)
    row["ctx_nondef_only"] = int(not has_def)
    row["ctx_multi_record"] = int(any(row[f"cnt_{x}"] > 1 for x in arms))
    row["ctx_missing_defining"] = int(any(row[f"cnt_{x}"] == 0 for x in defining))
    row["ctx_conversations_on_key"] = int(n_on_key)
    row["ctx_non_tcp_udp"] = int(int(tr["proto"]) not in (6, 17))
    row["ctx_wtmc_attempted_only_stored"] = int(bool(tr["wtmc_attempted_only"]))
    row["ctx_gt_categories_stored"] = int(tr["gt_categories"])
    row["ctx_episode"] = int(tr["episode"])

    for k in TIER_A + TIER_B:
        row[k] = int(bool(flags.get(k, False)))
    tier = "A" if any(row[k] for k in TIER_A) else ("B" if any(row[k] for k in TIER_B) else "none")
    row["review_tier"] = tier
    row["_key"], row["_cs"], row["_ce"], row["_rev_re"] = key, cs, ce, rev_re
    row["_ini"], row["_gt_lines"], row["_exp_alt"] = ini, gt_lines, exp_alt
    return row


def audit_day(bench, day, chosen, frozen, gt, a):
    """Re-derive every sampled conversation of one day. Only sampled rows (and the
    neighbours on the same key) are read from the record and pair tables."""
    cfg = I.BENCHMARKS[bench]
    arms, defining = cfg["arms"], cfg["defining"]
    d = frozen / bench / day
    tpath, rpath, ppath = d / "conversations.parquet", d / "records.parquet", d / "pairs.parquet"
    conv_ids = set(int(c) for c in chosen["conv"])
    k0 = stream_filter(tpath, ["conv", "key_str"], "conv", conv_ids)
    keys = set(k0["key_str"])
    tcols = (["conv", "key_str", "proto", "a_ip", "a_port", "b_ip", "b_port", "cs", "ce", "sched",
              "gt_categories", "wtmc_attempted_only", "episode"] +
             [f"n_{x}" for x in arms] + [f"g{s}" for s in SEEDS])
    tk = stream_filter(tpath, tcols, "key_str", keys)
    tk["has_def"] = tk[[f"n_{x}" for x in defining]].sum(axis=1) > 0
    tsel = tk[tk["conv"].isin(conv_ids)].set_index("conv", drop=False)
    groups = {k: g for k, g in tk.groupby("key_str")}
    kgd_of = {k: g[g["has_def"]].sort_values(["cs", "conv"], kind="mergesort").reset_index(drop=True)
              for k, g in groups.items()}

    # neighbours: previous, next, and the earlier conversation that ends last
    need = set(conv_ids)
    nbr = {}
    for c in conv_ids:
        r = tsel.loc[c]
        kg = kgd_of[r["key_str"]]
        p = kg.index[kg["conv"] == c]
        if not r["has_def"] or len(p) == 0:
            nbr[c] = ([], None)
            continue
        p = int(p[0])
        prev = []
        if p > 0:
            ea = kg.iloc[:p]
            prev = sorted({int(kg.iloc[p - 1]["conv"]), int(ea.loc[ea["ce"].idxmax(), "conv"])})
        nxt = int(kg.iloc[p + 1]["conv"]) if p + 1 < len(kg) else None
        nbr[c] = (prev, nxt)
        need |= set(prev) | ({nxt} if nxt is not None else set())

    rcols = (["idx", "arm", "file", "row", "conv", "rev", "src", "sport", "dst", "dport", "proto",
              "t0", "t1", "bytes", "label", "own", "own_att", "sched"] + [f"g{s}" for s in SEEDS])
    rec = stream_filter(rpath, rcols, "conv", need)
    rec["arm"] = rec["arm"].astype(str)
    rec["file"] = rec["file"].astype(str)
    for c in ("src", "dst", "own", "label", "sched"):
        rec[c] = rec[c].astype(str)
    rec = rec.reset_index(drop=True)
    by_conv = {int(c): g for c, g in rec.groupby("conv")}
    sample_idx = set(rec.loc[rec["conv"].isin(conv_ids), "idx"])
    idx2conv = dict(zip(rec["idx"], rec["conv"]))
    pairs = stream_filter(ppath, ["arm_a", "arm_b", "ia", "ib", "ov"], "ia", sample_idx)
    pairs["arm_a"], pairs["arm_b"] = pairs["arm_a"].astype(str), pairs["arm_b"].astype(str)
    pairs["conv"] = pairs["ia"].map(idx2conv)
    pby = {int(c): g for c, g in pairs.groupby("conv")}
    empty_pairs = pairs.head(0)

    gt_by_key = {}
    if gt is not None:
        gk = gt[gt["key_str"].isin(keys)]
        gt_by_key = {k: g for k, g in gk.groupby("key_str")}

    rows, rec_out, text = [], [], []
    for cr in chosen.sort_values(["status", "hard", "rank"], kind="mergesort").itertuples():
        c = int(cr.conv)
        tr = tsel.loc[c]
        r = by_conv.get(c)
        if r is None or not len(r):
            raise SystemExit(f"{bench} {day} conv {c}: no record rows in records.parquet")
        prev, nxt = nbr[c]
        nb = {"prev": [], "next": None}
        nb_info = []
        for q in prev:
            g = by_conv.get(q)
            s0, e0, _ = span_of(g, defining) if g is not None else (None, None, None)
            if s0 is not None:
                nb["prev"].append((s0, e0))
                nb_info.append(f"prev conv {q} [{s0:.3f}, {e0:.3f}]")
        if nxt is not None and by_conv.get(nxt) is not None:
            s0, e0, _ = span_of(by_conv[nxt], defining)
            nb["next"] = (s0, e0)
            nb_info.append(f"next conv {nxt} [{s0:.3f}, {e0:.3f}]")
        kgd = kgd_of[tr["key_str"]]
        row = screen_conversation(
            bench, day, tr, r, kgd, len(groups[tr["key_str"]]), nb,
            pby.get(c, empty_pairs), gt_by_key.get(tr["key_str"]), a)
        cid = case_id(bench, day, c)
        status = str(cr.status)
        diff = "hard" if bool(cr.hard) else "simple"
        row.update(case_id=cid, bench=bench, day=day, conv=c, status=status, difficulty=diff,
                   stratum=f"{bench}|{day}|{status}|{diff}", draw_rank=int(cr.rank),
                   draw_hash=format(int(cr.h), "016x"),
                   key_hash=hashlib.sha1(row["_key"].encode()).hexdigest()[:10])
        # per record evidence (private)
        rr = r.sort_values(["t0", "arm", "idx"], kind="mergesort").reset_index(drop=True)
        ev = pd.DataFrame({
            "case_id": cid, "bench": bench, "day": day, "conv": c, "arm": rr["arm"],
            "file": rr["file"], "row": rr["row"], "idx": rr["idx"], "src": rr["src"],
            "sport": rr["sport"], "dst": rr["dst"], "dport": rr["dport"], "proto": rr["proto"],
            "t0": rr["t0"], "t1": rr["t1"],
            "dur_s": rr["t1"] - rr["t0"] - rr["arm"].map(RES).to_numpy(float),
            "in_defining": rr["arm"].isin(defining), "rev_stored": rr["rev"].astype(bool),
            "rev_recomputed": (keys_of(rr)[1] != row["_ini"]).to_numpy(),
            "bytes": rr["bytes"], "own_raw_label": rr["label"], "own_canonical": rr["own"]})
        ev["truncated_out"] = False
        if len(ev) > a.max_evidence_per_arm * len(arms):
            ev = ev.groupby("arm", group_keys=False).apply(
                lambda g: pd.concat([g.head(a.max_evidence_per_arm // 2),
                                     g.tail(a.max_evidence_per_arm // 2)]).drop_duplicates("idx"))
            ev["truncated_out"] = True
        rec_out.append(ev)
        # text evidence (private)
        fl = [k for k in TIER_A + TIER_B if row[k]]
        L = [f"== {cid}  {bench} {day}  conv {c}  stratum {row['stratum']}  tier {row['review_tier']}",
             f"   key {row['_key']}  initiator {row['_ini']}",
             f"   cs {row['_cs']:.6f} ce {row['_ce']:.6f}  stored cs {float(tr['cs']):.6f} ce {float(tr['ce']):.6f}",
             f"   schedule label: stored {row['ctx_sched_stored']}  recomputed {row['ctx_sched_recomputed']}"
             f"  (overlap rule {row['_exp_alt']})",
             "   counts " + ", ".join(f"{x}={row[f'cnt_{x}']}" for x in arms),
             "   own labels " + ", ".join(f"{x}={row[f'own_{x}']}" for x in arms if row[f"own_{x}"]),
             f"   gaps (T={a.gap}): internal {row['num_internal_gap_s']:.3f}  to previous "
             f"{row['num_gap_prev_s']:.3f}  to next {row['num_gap_next_s']:.3f}"]
        L += ["   " + x for x in nb_info] + row["_gt_lines"]
        L.append("   flags: " + (", ".join(fl) if fl else "none"))
        for x in ev.itertuples():
            L.append(f"   {x.arm:15s} {x.file} row {x.row:>9} idx {x.idx:>9} t0 {x.t0:.6f} t1 {x.t1:.6f} "
                     f"dur {x.dur_s:.6f} {x.src}:{x.sport}->{x.dst}:{x.dport} rev {int(x.rev_stored)} "
                     f"bytes {x.bytes:.0f} own {x.own_raw_label}")
        text += L + [""]
        row["_ini_ep"] = row["_ini"]
        row["_cs_str"] = f"{row['_cs']:.6f}"
        row["_ce_str"] = f"{row['_ce']:.6f}"
        rows.append(row)
    return rows, (pd.concat(rec_out, ignore_index=True) if rec_out else pd.DataFrame()), text


# ---------------------------------------------------------------------------
# outputs

def write_outputs(out, args, strata, cases, recs, text, design):
    out.mkdir(parents=True, exist_ok=True)
    priv = out / "private"
    priv.mkdir(exist_ok=True)
    gi = out / ".gitignore"
    if not gi.is_file():
        gi.write_text("private/\n")
    strata.to_csv(out / "strata.csv", index=False)
    (out / "sample_design.json").write_text(json.dumps(design, indent=2, default=str) + "\n")
    cases = cases.copy()
    private_cols = ["_key", "_cs", "_ce", "_rev_re", "_ini", "_gt_lines", "_exp_alt", "_ini_ep",
                    "_cs_str", "_ce_str"]
    sheet = pd.DataFrame({"case_id": cases["case_id"], "bench": cases["bench"], "day": cases["day"],
                          "conv": cases["conv"], "stratum": cases["stratum"],
                          "key": cases["_key"], "initiator": cases["_ini"],
                          "cs": cases["_cs_str"], "ce": cases["_ce_str"],
                          "review_tier": cases["review_tier"],
                          "review_selected": cases["review_selected"],
                          "review_basis": cases["review_basis"]})
    for h in HUMAN_FIELDS:
        sheet[h] = ""
    sheet.to_csv(priv / "adjudication_sheet.csv", index=False)
    recs.to_csv(priv / "audit_records.csv", index=False)
    (priv / "audit_case_evidence.txt").write_text("\n".join(text) + "\n")
    pub = cases.drop(columns=private_cols)
    lead = ["case_id", "bench", "day", "conv", "key_hash", "status", "difficulty", "stratum",
            "draw_rank", "draw_hash", "stratum_population", "stratum_sample", "design_weight",
            "review_tier", "review_selected", "review_basis", "review_prob", "analysis_weight"]
    ctx = sorted(c for c in pub.columns if c.startswith("ctx_"))
    cnt = [c for c in pub.columns if c.startswith("cnt_")]
    own = [c for c in pub.columns if c.startswith("own_")]
    num = sorted(c for c in pub.columns if c.startswith("num_"))
    scr = [c for c in TIER_A + TIER_B if c in pub.columns]
    pub[lead + ctx + cnt + own + num + scr].to_csv(out / "audit_cases.csv", index=False)

    # flag summary: counts in the sample and the design weighted share of the population
    rows = []
    for scope, g in [("all", cases)] + [(b, g) for b, g in cases.groupby("bench")]:
        w = g["design_weight"].to_numpy()
        for k in TIER_A + TIER_B:
            rows.append({"scope": scope, "flag": k, "tier": "A" if k in TIER_A else "B",
                         "cases_flagged": int(g[k].sum()), "cases": len(g),
                         "weighted_share_of_conversations": float((w * g[k].to_numpy()).sum() / w.sum())})
        for t in ("A", "B", "none"):
            m = (g["review_tier"] == t).to_numpy()
            rows.append({"scope": scope, "flag": f"tier_{t}", "tier": t, "cases_flagged": int(m.sum()),
                         "cases": len(g), "weighted_share_of_conversations": float((w * m).sum() / w.sum())})
    pd.DataFrame(rows).to_csv(out / "screen_summary.csv", index=False)


REVIEW_ERRORS = {"key, span, boundary, label or pairing": ["h_key_ok", "h_span_ok", "h_boundary_ok",
                                                          "h_label_ok", "h_pairing_ok"],
                 "initiator direction": ["h_direction_ok"]}


def cp_upper(k, n, level=0.95):
    """One-sided Clopper-Pearson upper bound for k errors in n reviewed cases."""
    from scipy.stats import beta
    return 1.0 if k >= n else float(beta.ppf(level, k + 1, n - k))


def second_agreement(path, first):
    """(cases with a second verdict, of which equal to the first review's h_overall), case and spaces ignored."""
    if not path.exists():
        return 0, 0
    s = pd.read_csv(path, dtype=str, keep_default_na=False)
    s = s[s["overall"].str.strip() != ""]
    unknown = set(s["case_id"]) - set(first["case_id"])
    assert not unknown, f"second review names cases the first review did not: {sorted(unknown)}"
    m = s.merge(first[["case_id", "h_overall"]], on="case_id")
    same = m["overall"].str.strip().str.lower() == m["h_overall"].str.strip().str.lower()
    return len(s), int(same.sum())


def summarise_review(out, sheet):
    """Error counts and weighted upper bounds from a filled review sheet. Each review tier (B, and the
    hash-drawn share of unflagged cases) is bounded on its own and weighted by its share of all
    conversations (design weights); the sum bounds the share of conversations with an error. A field
    counts as an error when it starts with "no"."""
    cases = pd.read_csv(out / "audit_cases.csv")
    rv = pd.read_csv(sheet, dtype=str)
    rv = rv[rv["h_overall"].fillna("").str.strip() != ""]
    tier = cases.set_index("case_id").loc[rv["case_id"], "review_tier"].to_numpy()
    wt = cases.groupby("review_tier")["design_weight"].sum() / cases["design_weight"].sum()
    rows = []
    for name, cols in REVIEW_ERRORS.items():
        err = rv[cols].fillna("").apply(lambda c: c.str.lower().str.startswith("no")).any(axis=1).to_numpy()
        row = {"error": name, "reviewed": len(rv), "errors": int(err.sum())}
        bound = 0.0
        for t in sorted(wt.index):
            sel = tier == t
            k, n = int(err[sel].sum()), int(sel.sum())
            row.update({f"tier_{t}_reviewed": n, f"tier_{t}_errors": k, f"tier_{t}_conv_share": round(float(wt[t]), 4)})
            bound += float(wt[t]) * cp_upper(k, n)
        row["upper95_weighted_error_share"] = round(bound, 4)
        # the fresh draw of 11 Dec is the blind human review; second_review_sheet.csv holds a checked AI draft
        row["second_reviewed"], row["second_agree"] = second_agreement(out / "second_review_sheet_fresh.csv", rv)
        rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(out / "review_summary.csv", index=False)
    print(d.T.to_string())
    return 0


SECOND_FIELDS = ["key_ok", "span_ok", "boundary_ok", "label_ok", "pairing_ok", "direction_ok", "overall",
                 "reviewer", "notes"]


def pick_second(out, sheet, seed, per_tier=10, exclude=None, name="second_review_sheet.csv"):
    """Blind sheet for the second (human) review, from the cases already reviewed: per_tier flagged (tier B)
    and per_tier unflagged, half from each benchmark. Every case the first review did not call correct is
    taken first; the rest by smallest SHA-256 of seed|second|case_id. The sheet is in hash order and holds
    no first-review field. Writes second_review_sheet.csv; refuses to overwrite a started one."""
    target = out / name  # case ids and verdicts only, no addresses: public
    if target.exists() and (pd.read_csv(target, dtype=str, keep_default_na=False)["overall"] != "").any():
        sys.exit(f"{target} already holds verdicts; not overwritten")
    rv = pd.read_csv(sheet, dtype=str, keep_default_na=False)
    rv = rv[rv["h_overall"].str.strip() != ""].copy()
    if exclude is not None:  # a fresh draw leaves out every case the reviewer has already seen
        rv = rv[~rv["case_id"].isin(pd.read_csv(exclude, dtype=str)["case_id"])].copy()
    rv["forced"] = rv["h_overall"].str.strip() != "correct"
    rv["h"] = [hashlib.sha256(f"{seed}|second|{c}".encode()).hexdigest() for c in rv["case_id"]]
    rv = rv.sort_values(["forced", "h"], ascending=[False, True])
    picked = pd.concat([g.head(per_tier // 2) for _, g in rv.groupby(["review_tier", "bench"])])
    picked = picked[picked["review_tier"].isin(["B", "none"])]
    assert len(picked) == 2 * per_tier, f"expected {2 * per_tier} cases, got {len(picked)}"
    assert rv.loc[rv["forced"], "case_id"].isin(picked["case_id"]).all(), "a first-review error was left out"
    blind = picked.sort_values("h")[["case_id", "bench", "day"]].assign(**{f: "" for f in SECOND_FIELDS})
    blind.to_csv(target, index=False)
    print(f"{len(blind)} cases -> {target}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=300, help="total cases")
    ap.add_argument("--seed", type=int, default=20261202, help="seed of the hash draw")
    ap.add_argument("--cic-share", type=float, default=0.5, help="share of cases drawn from CICIDS2017")
    ap.add_argument("--floor", type=int, default=2, help="minimum cases per stratum (or the whole stratum)")
    ap.add_argument("--gap", type=float, default=float(I.DEFAULT_T), help="conversation gap T in seconds")
    ap.add_argument("--near-low", type=float, default=0.5, help="internal gap >= this x T is a near boundary")
    ap.add_argument("--near-high", type=float, default=2.0, help="gap to a neighbour <= this x T is a near boundary")
    ap.add_argument("--window-edge", type=float, default=60.0, help="seconds to a schedule window edge")
    ap.add_argument("--start-gap", type=float, default=2.0, help="seconds between arm starts beyond the clock")
    ap.add_argument("--unflagged-review-frac", type=float, default=0.25,
                    help="share of unflagged cases per benchmark sent to human review")
    ap.add_argument("--max-nondef-check", type=int, default=2000)
    ap.add_argument("--max-evidence-per-arm", type=int, default=60)
    ap.add_argument("--frozen", default=str(FROZEN), help="frozen instrument root")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--skip-gt", action="store_true", help="do not re-check UNSW labels against the GT file")
    ap.add_argument("--draw-only", action="store_true", help="write strata and the case list, read no records")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--summarise-review", metavar="SHEET",
                    help="read a filled review sheet (private/...csv) and write review_summary.csv; draws nothing")
    ap.add_argument("--pick-second", metavar="SHEET",
                    help="choose the 20 reviewed cases for the second (human) review; draws nothing")
    ap.add_argument("--exclude-sheet", help="with --pick-second: leave out the cases of this sheet")
    ap.add_argument("--second-name", default="second_review_sheet.csv", help="with --pick-second: file name")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.pick_second:
        return pick_second(Path(a.out), Path(a.pick_second), a.seed, exclude=a.exclude_sheet, name=a.second_name)
    if a.summarise_review:
        return summarise_review(Path(a.out), Path(a.summarise_review))
    t_start = time.time()
    frozen, out = Path(a.frozen), Path(a.out)

    # frame and allocation
    frames = {}
    for bench, day in DAYS:
        frames[(bench, day)] = frame_day(bench, day, frozen, a.seed)
        print(f"frame {bench} {day}: {len(frames[(bench, day)])} conversations", flush=True)
    pop = {}
    for (bench, day), f in frames.items():
        for (s, hd), g in f.groupby(["status", "hard"], observed=True):
            pop[(bench, day, str(s), bool(hd))] = len(g)
    n_cic = int(round(a.n * a.cic_share))
    budget = {"CICIDS2017": n_cic, "UNSW-NB15": a.n - n_cic}
    alloc = {}
    for b, tot in budget.items():
        alloc.update(allocate({k: v for k, v in pop.items() if k[0] == b}, tot, a.floor))
    chosen = draw(frames, alloc)
    strata = pd.DataFrame([{"bench": k[0], "day": k[1], "status": k[2],
                            "difficulty": "hard" if k[3] else "simple",
                            "stratum": f"{k[0]}|{k[1]}|{k[2]}|{'hard' if k[3] else 'simple'}",
                            "population": pop[k], "sample": alloc[k],
                            "design_weight": pop[k] / alloc[k], "take_all": alloc[k] == pop[k]}
                           for k in sorted(pop)])
    design = {"script": "03_Code/feedback_alignment_audit.py", "n": a.n, "seed": a.seed,
              "budget_by_benchmark": budget, "floor": a.floor,
              "allocation": "floor, then proportional to sqrt(population), capped, largest remainder",
              "draw": "SHA-256 of seed|bench|day|key|cs (6 decimals), smallest hashes first, per stratum",
              "gap_T": a.gap, "frame_conversations": {f"{b}|{d}": len(f) for (b, d), f in frames.items()},
              "strata": len(strata), "strata_with_one_case": int((strata["sample"] == 1).sum()),
              "parameters": {k: getattr(a, k.replace("-", "_")) for k in
                             ("near-low", "near-high", "window-edge", "start-gap",
                              "unflagged-review-frac", "max-nondef-check")},
              "frozen_dir": str(frozen), "gt_check": not a.skip_gt,
              "note": "Not an error rate. Human fields are blank; no case is called correct."}
    if a.draw_only:
        out.mkdir(parents=True, exist_ok=True)
        strata.to_csv(out / "strata.csv", index=False)
        (out / "sample_design.json").write_text(json.dumps(design, indent=2, default=str) + "\n")
        cl = pd.concat([c.assign(bench=b, day=d) for (b, d), c in chosen.items()], ignore_index=True)
        cl["case_id"] = [case_id(b, d, c) for b, d, c in zip(cl["bench"], cl["day"], cl["conv"])]
        cl[["case_id", "bench", "day", "conv", "status", "hard", "rank"]].to_csv(
            out / "sample_ids.csv", index=False)
        print(f"drew {len(cl)} cases in {len(strata)} strata; wrote {out}")
        return 0

    gt = None
    if not a.skip_gt and any(b == "UNSW-NB15" for b, _ in DAYS):
        gt = I.load_unsw_gt()
        gt = gt.reset_index(drop=True)
        gt["gt_row"] = np.arange(len(gt))   # data row of NUSW-NB15_GT.csv, file line = row + 2
    rows, recs, text = [], [], []
    for (bench, day), ch in chosen.items():
        if not len(ch):
            continue
        r, rc, tx = audit_day(bench, day, ch, frozen, gt if bench == "UNSW-NB15" else None, a)
        rows += r
        recs.append(rc)
        text += tx
        print(f"audited {bench} {day}: {len(r)} cases, {time.time() - t_start:.0f} s", flush=True)
    cases = pd.DataFrame(rows)
    sp = strata.set_index("stratum")
    cases["stratum_population"] = cases["stratum"].map(sp["population"]).to_numpy()
    cases["stratum_sample"] = cases["stratum"].map(sp["sample"]).to_numpy()
    cases["design_weight"] = cases["stratum_population"] / cases["stratum_sample"]

    # which cases go to human review: every flagged case, and a fixed share of the unflagged
    cases["review_selected"] = cases["review_tier"] != "none"
    cases["review_basis"] = np.where(cases["review_selected"], "flagged_" + cases["review_tier"], "")
    cases["review_prob"] = 1.0
    for b, g in cases[cases["review_tier"] == "none"].groupby("bench"):
        k = int(math.ceil(a.unflagged_review_frac * len(g)))
        rank = g["case_id"].map(lambda s: h64(f"review|{a.seed}|{s}")).sort_values(kind="mergesort")
        pick = rank.index[:k]
        cases.loc[pick, "review_selected"] = True
        cases.loc[pick, "review_basis"] = "unflagged_random"
        cases.loc[g.index, "review_prob"] = k / len(g)
    cases["analysis_weight"] = cases["design_weight"] / cases["review_prob"]
    cases = cases.sort_values(["bench", "day", "stratum", "draw_rank"], kind="mergesort").reset_index(drop=True)
    recs = pd.concat(recs, ignore_index=True)
    design["cases"] = len(cases)
    design["review_selected"] = int(cases["review_selected"].sum())
    design["tiers"] = cases["review_tier"].value_counts().to_dict()
    design["seconds"] = round(time.time() - t_start, 1)
    write_outputs(out, a, strata, cases, recs, text, design)
    print(f"cases {len(cases)}; tiers {design['tiers']}; sent to human review {design['review_selected']}")
    print("Machine flags are screens, not errors. No case is marked correct; the h_* fields are blank.")
    print(f"wrote {out}")
    return 0


# ---------------------------------------------------------------------------

def selftest():
    pop = {("B", "d", "x", False): 1000, ("B", "d", "y", True): 5, ("B", "d", "z", True): 1,
           ("B", "d", "w", False): 90}
    al = allocate(pop, 40, 2)
    assert sum(al.values()) == 40, al
    assert al[("B", "d", "z", True)] == 1 and al[("B", "d", "y", True)] >= 2
    assert all(al[k] <= pop[k] for k in pop)
    assert al == allocate(pop, 40, 2)
    assert allocate({"a": 3, "b": 4}, 100, 2) == {"a": 3, "b": 4}
    assert h64("x") == h64("x") and h64("x") != h64("y")
    assert np.isnan(internal_gap([1.0], [2.0]))
    # second record starts 20 s after the latest end of the first two: gap 20; the nested one does not count
    assert abs(internal_gap([0, 1, 40], [10, 20, 50]) - 20.0) < 1e-9
    assert internal_gap([0, 5], [10, 12]) < 0
    lab, alt, edge = cic_expected("Tuesday", "172.16.0.1", 50000, "192.168.10.50", 21, 6,
                                  1499171000.0, 1499171100.0)
    assert lab == "ftp_patator" and alt == "ftp_patator" and edge > 0, (lab, alt, edge)
    lab, alt, edge = cic_expected("Tuesday", "10.0.0.1", 50000, "192.168.10.50", 21, 6,
                                  1499171000.0, 1499171100.0)
    assert lab == I.BENIGN
    lab, alt, edge = cic_expected("Tuesday", "172.16.0.1", 50000, "192.168.10.50", 21, 6,
                                  1499170000.0, 1499170700.0)
    assert lab == I.BENIGN and alt == "ftp_patator", (lab, alt)   # starts before the window, overlaps it
    lab, _, _ = cic_expected("Thursday", "10.0.0.1", 1, "10.0.0.2", 2, 6, 1499353300.0, 1499353400.0)
    assert lab == I.EXCLUDED
    assert cp_upper(0, 1) == 0.95 and abs(cp_upper(0, 109) - (1 - 0.05 ** (1 / 109))) < 1e-9 and cp_upper(3, 3) == 1.0
    assert top_label(["b", "a", "a"]) == "a" and top_label(["b", "a"]) == "a" and top_label([]) == I.BENIGN
    print("selftest passed (pure functions only; run the audit on the frozen tables for the real check)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
