"""
Revision week 2 (supervisor feedback of 30 November 2026): analyses on stored results that
need no retraining and no arm cache.

Subcommands, each writing to 04_Results/revision/:

  rq5     M9. Post hoc verdict rules for the RQ5 contrasts, beside the pre-registered ones:
          one practical-equivalence margin MARGIN for every rule, the ratio of the
          conversation-level gap to the published gap, a "retains at least half" criterion,
          mirrored contrasts merged, counts per paper. Also the distribution of the published
          gaps, which is the evidence for the equivalence margin 0.05 of Section 6.4.
          Writes rq5_posthoc.csv, rq5_posthoc_by_paper.csv, published_gaps.csv.
  ranges  M8. Absolute spread of per-class F1 across releases: mean F1 per arm (over models
          and seeds), its range, and the range per model, grouped split, own population,
          primary arms, both units. Writes f1_ranges.csv.
  bytes   M5. Byte conservation per conversation between every pair of arms, from the
          instrument's records.parquet. Writes byte_conservation.csv.
  ac1     Gwet's AC1 and per-class specific agreement of the arms' own conversation labels,
          beside the frozen alpha. Writes ac1.csv, specific_agreement.csv.
  seedboot  M8. Seed plus conversation bootstrap of H2 and the equivalence tests. Needs the
          Phase 5 arm cache (phase5_data.py --meta-only), so "all" does not run it.
          Writes seedboot_h2.csv, seedboot_h2_verdict.csv, seedboot_equivalence.csv.

Usage, from the workspace root:
    .venv/bin/python 03_Code/revision_w2.py rq5|ranges|bytes|ac1|seedboot|all
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from manifest import write_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "04_Results" / "revision"
P5 = ROOT / "04_Results" / "phase5"
P8 = ROOT / "04_Results" / "phase8"
MARGIN = 0.01          # the pre-registered margin of the no-difference claims, now used by every rule
RETAIN = 0.5           # a surviving gap must keep at least this fraction of the published gap
NO_DIFF = {("R3", "Q4")} | {("R5", c) for c in ("c_Tuesday_te_vs_nte", "c_Wednesday_te_vs_nte",
                                                 "c_Thursday_te_vs_nte", "c_Friday_te_vs_nte")}
# mirrored or shared conversation-level comparisons: member -> the directional row it merges into
MERGE = {("R3", "Q4"): ("R3", "Q3"), ("R5", "c_Thursday_te_vs_nte"): ("R5", "b_Thursday_nte_vs_te")}
CARRY = ("not estimable", "not supported (zero by construction)", "not computed")
PRIMARY = {"CICIDS2017": ["cic_original", "wtmc2021", "crisis2022_rpd", "lycos", "nfs2023_nte",
                          "nfs2023_te", "bccc2017"],
           "UNSW-NB15": ["unsw_dedup", "nf_unsw_v3", "cic_unsw"]}


def posthoc(pub, g, lo, hi, no_diff, m=MARGIN, retain=RETAIN):
    """Post hoc verdict of one contrast, symmetric in the margin m."""
    if no_diff:
        if lo > -m and hi < m:
            return "survives"
        if lo > m or hi < -m:
            return "contradicted"
        return "undecided"
    s = np.sign(pub)
    if lo > -m and hi < m:
        return "equivalent to zero"
    if s * (lo if s > 0 else hi) > m:            # whole interval beyond the margin, published side
        return "survives" if g / pub >= retain else "survives below half"
    if s * (hi if s > 0 else lo) < -m:            # whole interval beyond the margin, other side
        return "reverses"
    return "undecided"


def _selfcheck():
    assert posthoc(0.39, 0.03, 0.021, 0.040, False) == "survives below half"     # R2 Bot
    assert posthoc(0.05, -0.003, -0.004, -0.002, False) == "equivalent to zero"  # R4 binary
    assert posthoc(0.18, -0.04, -0.055, -0.027, False) == "reverses"             # R2 Web brute force
    assert posthoc(-0.2, -0.15, -0.2, -0.1, False) == "survives"                 # negative claim kept
    assert posthoc(0.1, 0.0, -0.02, 0.005, False) == "undecided"
    assert posthoc(0.0, -0.022, -0.0235, -0.0208, True) == "contradicted"
    assert posthoc(0.0, 0.0, -0.001, 0.0, True) == "survives"


def rq5(sfx=""):
    """sfx "_ht": the verdicts under full-prevalence weights (phase8_verdicts.py --ht)."""
    v = pd.read_csv(P8 / f"verdicts_sched{sfx}.csv")
    rows = []
    for _, r in v.iterrows():
        key = (r["claim"], r["contrast"])
        nd = key in NO_DIFF
        if r["verdict"] in CARRY:
            new = r["verdict"]
        else:
            new = posthoc(r["published_gap"], r["conv_gap"], r["conv_lo"], r["conv_hi"], nd)
        ratio = (r["conv_gap"] / r["published_gap"]
                 if not nd and pd.notna(r["conv_gap"]) and r["published_gap"] != 0 else np.nan)
        rows.append({"claim": r["claim"], "contrast": r["contrast"], "metric": r["metric"],
                     "no_difference_claim": nd, "published_gap": r["published_gap"],
                     "conv_gap": r["conv_gap"], "conv_lo": r["conv_lo"], "conv_hi": r["conv_hi"],
                     "ratio": ratio, "preregistered": r["verdict"], "posthoc": new,
                     "merged_into": "|".join(MERGE[key]) if key in MERGE else "",
                     "counted": key not in MERGE})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / f"rq5_posthoc{sfx}.csv", index=False)

    c = d[d["counted"]]
    order = ["survives", "survives below half", "equivalent to zero", "reverses", "contradicted",
             "undecided", "not estimable", "not supported (zero by construction)"]
    per = (c.groupby(["claim", "posthoc"]).size().unstack(fill_value=0)
           .reindex(columns=[o for o in order if o in set(c["posthoc"])], fill_value=0))
    per["comparisons"] = per.sum(axis=1)
    per["rows_as_published"] = d.groupby("claim").size()
    per.loc["all"] = per.sum()
    per.to_csv(OUT / f"rq5_posthoc_by_paper{sfx}.csv")

    # the published gaps of the directional claims: what size of gap authors report as a gain
    pg = d.loc[~d["no_difference_claim"], ["claim", "contrast", "metric", "published_gap"]].copy()
    pg["abs_gap"] = pg["published_gap"].abs()
    if not sfx:   # published gaps do not depend on the weights
        pg.sort_values("abs_gap").to_csv(OUT / "published_gaps.csv", index=False)
    print(per.to_string())
    print(pg["abs_gap"].describe().to_string())
    return [OUT / f"rq5_posthoc{sfx}.csv", OUT / f"rq5_posthoc_by_paper{sfx}.csv"] + \
        ([] if sfx else [OUT / "published_gaps.csv"])


def ranges():
    r = pd.read_csv(P5 / "results.csv")
    r = r[(r["split"] == "grouped") & (r["population"] == "own") & ~r["cls"].str.startswith("MACRO")]
    rows = []
    for bench, arms in PRIMARY.items():
        for unit in ("flow", "conversation"):
            q = r[(r["benchmark"] == bench) & (r["unit"] == unit) & r["arm"].isin(arms)]
            for cls, g in q.groupby("cls"):
                arm_mean = g.groupby("arm")["f1"].mean()
                cell = g.groupby(["model", "arm"])["f1"].mean().unstack()
                per_model = (cell.max(axis=1) - cell.min(axis=1))
                model_mean = g.groupby("model")["f1"].mean()
                rows.append({"benchmark": bench, "unit": unit, "cls": cls,
                             "arms_scored": int(arm_mean.notna().sum()),
                             "mean_f1": g["f1"].mean(),
                             "arm_min": arm_mean.min(), "arm_min_name": arm_mean.idxmin(),
                             "arm_max": arm_mean.max(), "arm_max_name": arm_mean.idxmax(),
                             "arm_range": arm_mean.max() - arm_mean.min(),
                             "model_range": model_mean.max() - model_mean.min(),
                             "arm_range_rf": per_model.get("rf", np.nan),
                             "arm_range_lgbm": per_model.get("lgbm", np.nan),
                             "arm_range_mlp": per_model.get("mlp", np.nan),
                             "min_support": int(g["support"].min())})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "f1_ranges.csv", index=False)
    print(d[d["unit"] == "flow"].round(3).to_string())
    return [OUT / "f1_ranges.csv"]


def conv_bytes(day_dir):
    """Bytes per (conversation, arm), summed over the arm's records, and the schedule class."""
    rec = pd.read_parquet(day_dir / "records.parquet", columns=["arm", "conv", "bytes"])
    rec = rec[rec["conv"] >= 0]
    b = rec.groupby(["conv", "arm"])["bytes"].sum().unstack()
    cv = pd.read_parquet(day_dir / "conversations.parquet", columns=["conv", "sched"])
    return b, cv.set_index("conv")["sched"].reindex(b.index)


def byte_conservation():
    """M5. For every pair of arms, on the conversations both hold: how often the summed bytes
    agree. Releases count bytes differently (payload, IP or transport length), so only pairs
    with the same definition can agree exactly; the table shows which pairs do."""
    inst = ROOT / "04_Results" / "instrument"
    acc = {}
    inputs = []
    for bench in ("CICIDS2017", "UNSW-NB15"):
        for day_dir in sorted((inst / bench).iterdir()):
            b, sched = conv_bytes(day_dir)
            inputs.extend([day_dir / "records.parquet", day_dir / "conversations.parquet"])
            arms = sorted(b.columns)
            if {"nfs2023_nte", "nfs2023_te"} <= set(arms):     # direction of the expiry rule's change
                x = b[["nfs2023_nte", "nfs2023_te"]].dropna()
                nrec = pd.read_parquet(day_dir / "conversations.parquet",
                                       columns=["conv", "n_nfs2023_nte", "n_nfs2023_te"]).set_index("conv")
                nrec = nrec.reindex(x.index)
                d = (x["nfs2023_te"] - x["nfs2023_nte"]).to_numpy()
                more = (nrec["n_nfs2023_te"] > nrec["n_nfs2023_nte"]).to_numpy()
                for k, v in (("te_less", d < 0), ("te_more", d > 0), ("te_less_and_more_records", (d < 0) & more)):
                    acc.setdefault((bench, "nfs2023_nte", "nfs2023_te", "direction:" + k), []).append(
                        v.astype(float))
            for i, a in enumerate(arms):
                for c in arms[i + 1:]:
                    x = b[[a, c]].dropna()
                    hi = x.max(axis=1).to_numpy()
                    rel = np.where(hi > 0, (x[a] - x[c]).abs().to_numpy() / np.where(hi > 0, hi, 1), 0.0)
                    grp = np.where(sched.reindex(x.index).to_numpy() == "benign", "benign", "attack")
                    for g in ("all", "attack", "benign"):
                        m = np.ones(len(rel), bool) if g == "all" else grp == g
                        acc.setdefault((bench, a, c, g), []).append(rel[m])
            print(f"bytes {bench} {day_dir.name}", flush=True)
    rows = []
    for (bench, a, c, g), parts in acc.items():
        rel = np.concatenate(parts)
        if not len(rel):
            continue
        if g.startswith("direction:"):          # a share of conversations, not a relative difference
            rows.append({"benchmark": bench, "arm_a": a, "arm_b": c, "group": g,
                         "conversations": len(rel), "share": float(rel.mean())})
            continue
        rows.append({"benchmark": bench, "arm_a": a, "arm_b": c, "group": g, "conversations": len(rel),
                     "exact": float((rel == 0).mean()), "within_1pct": float((rel <= 0.01).mean()),
                     "within_5pct": float((rel <= 0.05).mean()), "median_rel_diff": float(np.median(rel))})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "byte_conservation.csv", index=False)
    print(d[d["group"] == "all"].round(4).to_string())
    outputs = [OUT / "byte_conservation.csv"]
    write_manifest("revision_w2_bytes", inputs=inputs, outputs=outputs)
    return outputs


def ac1_stats(P, W):
    """Gwet's AC1 and the specific agreement of every category, for pattern count vectors
    P (patterns x K, at least two raters each) weighted by W (B x patterns). q is the number
    of categories that occur. Specific agreement of k: agreeing ordered pairs on k over all
    ordered pairs that involve a k rating (Uebersax 1982 for many raters)."""
    Pf = P.astype(float)
    r = Pf.sum(1)
    pa_u = (Pf * (Pf - 1)).sum(1) / (r * (r - 1))
    pi_u = Pf / r[:, None]
    n = W.sum(1)
    pa = W @ pa_u / n
    pi = (W @ pi_u) / n[:, None]
    q = int((P.sum(0) > 0).sum())
    pe = (pi * (1 - pi)).sum(1) / (q - 1)
    ac1 = (pa - pe) / (1 - pe)
    with np.errstate(invalid="ignore", divide="ignore"):
        spec = (W @ (Pf * (Pf - 1) / (r - 1)[:, None])) / (W @ Pf)
    return ac1, pa, spec


def _ac1_selfcheck():
    # two raters, 100 units: 90 agree benign, 5 agree attack, 5 disagree (Gwet 2008, two raters)
    P = np.array([[2, 0], [0, 2], [1, 1]])
    ac1, pa, spec = ac1_stats(P, np.array([[90.0, 5.0, 5.0]]))
    pi_a = (5 + 2.5) / 100
    pe = 2 * pi_a * (1 - pi_a)
    assert abs(pa[0] - 0.95) < 1e-12 and abs(ac1[0] - (0.95 - pe) / (1 - pe)) < 1e-12
    assert abs(spec[0, 1] - 10 / 15) < 1e-12        # 2 * 5 / (2 * 5 + 5)


def gwet(boot=1000):
    """Moderate issue (alpha and prevalence): AC1 and per-class specific agreement of the arms'
    own conversation labels, units present in at least two arms, days pooled, as Table 4."""
    import agreement as AG  # noqa: E402
    import instrument as I  # noqa: E402
    _ac1_selfcheck()
    rng = np.random.default_rng(0)
    alpha_file = ROOT / "04_Results" / "phase4" / "alpha.csv"
    ref = pd.read_csv(alpha_file)
    inputs = [alpha_file]
    rows, spec_rows = [], []
    for bench in ("CICIDS2017", "UNSW-NB15"):
        cfg = I.BENCHMARKS[bench]
        arms, days = cfg["arms"], cfg["days"]
        cats = {I.BENIGN, "attack"}
        for day in days:
            cats |= set(pd.unique(pd.read_parquet(AG.FROZEN / bench / day / "records.parquet",
                                                  columns=["own"])["own"]))
        cats = sorted(cats)
        K = len(cats)
        sets = [("all", lv) for lv in AG.LABEL_VARIANTS if bench == "CICIDS2017" or lv != "attempted_benign"]
        if bench == "UNSW-NB15":
            sets += [("unsw_dups_dropped", "multiclass"), ("unsw_dups_dropped", "binary")]
        parts = {s: [] for s in sets}
        for day in days:
            t0_, rec0, pairs0 = AG.load(bench, day)
            day_dir = AG.FROZEN / bench / day
            inputs.extend(day_dir / name for name in ("records.parquet", "conversations.parquet", "pairs.parquet"))
            for (var, v) in sets:
                t, rec = (AG.drop_unsw_dups(t0_, rec0, pairs0)[:2] if var == "unsw_dups_dropped"
                          else (t0_, rec0))
                t = t[t["sched"] != I.EXCLUDED].reset_index(drop=True)
                rec = rec[rec["sched"] != I.EXCLUDED]
                L = AG.code_matrix(t, arms, AG.own_conv_labels(rec, v), cats)
                parts[(var, v)].append(AG.patterns(L, K))
            print(f"ac1 {bench} {day}", flush=True)
        for (var, v), pl in parts.items():
            P, cnt = AG.merge_patterns(pl, K)
            a_chk = AG.alpha(P, cnt, K)["alpha"]
            want = ref[(ref["variant"] == var) & (ref["benchmark"] == bench) & (ref["day"] == "ALL")
                       & (ref["question"] == "labels") & (ref["label_variant"] == v)
                       & (ref["population"] == "present_in_2plus") & (ref["class"] == "ALL")]["alpha"]
            assert len(want) == 1 and abs(want.iloc[0] - a_chk) < 1e-5, (bench, v, a_chk, want)
            W = np.vstack([cnt[None, :].astype(float),
                           rng.multinomial(int(cnt.sum()), cnt / cnt.sum(), size=boot).astype(float)])
            ac1, pa, spec = ac1_stats(P, W)
            rows.append({"benchmark": bench, "variant": var, "label_variant": v, "units": int(cnt.sum()),
                         "observed_agreement": pa[0], "alpha": a_chk, "ac1": ac1[0],
                         "ac1_lo": np.percentile(ac1[1:], 2.5), "ac1_hi": np.percentile(ac1[1:], 97.5)})
            if (var, v) == ("all", "multiclass"):
                ratings = (cnt[:, None] * P).sum(0)
                for k, c in enumerate(cats):
                    if ratings[k] == 0:
                        continue
                    lo, hi = np.nanpercentile(spec[1:, k], [2.5, 97.5])
                    spec_rows.append({"benchmark": bench, "cls": c, "ratings": int(ratings[k]),
                                      "specific_agreement": spec[0, k], "lo": lo, "hi": hi})
    d, s = pd.DataFrame(rows), pd.DataFrame(spec_rows)
    d.to_csv(OUT / "ac1.csv", index=False)
    s.to_csv(OUT / "specific_agreement.csv", index=False)
    print(d.round(4).to_string())
    print(s.round(4).to_string())
    outputs = [OUT / "ac1.csv", OUT / "specific_agreement.csv"]
    write_manifest("revision_w2_ac1", inputs=inputs, outputs=outputs,
                   params={"resamples": boot, "seed": 0})
    return outputs


def seedboot(B=1000):
    """M8. Two-level bootstrap: each replicate resamples the five seeds with replacement on top
    of the Phase 11 conversation bootstrap (same draws, generator seed 0), so the intervals carry
    split and training variance as well as test sampling. H2 (flow unit, own population) and the
    equivalence tests of Section 6.4 (common population, both units) are redone on it.
    Needs NIDS_CACHE_ROOT with the Phase 5 arm tables (phase5_data.py --meta-only is enough)."""
    import itertools
    import phase11_analysis as A11  # noqa: E402
    import phase5_analysis as A5  # noqa: E402
    import phase5_grid as G  # noqa: E402
    rng = np.random.default_rng(1)
    S = len(A11.SEEDS)
    h2, eq = [], []
    for bench in ("CICIDS2017", "UNSW-NB15"):
        arms, models = G.PRIMARY_ARMS[bench], G.MODELS
        cells = A11.build(bench, arms, models, A11.P5_ROOT(bench))
        cls = cells.classes
        point, reps, _ = A11.replicate(cells, B)
        sidx = rng.integers(0, S, size=(B, S))

        def both(R):
            return {"conversations": R,
                    "seeds and conversations": np.take_along_axis(R, sidx[:, None, None, :, None], axis=3)}
        elig, _ = A11.eligible(cells, arms, models, A5.SMALL[bench])
        P = A11.stack(point["own"], arms, models, "flow")[0]
        for kind, R in both(A11.stack(reps["own"], arms, models, "flow")).items():
            h2 += A11.h2_rows(bench, kind, P, R, cls, elig)
        fixed = A11.fixed_classes(cells, arms, models)
        for unit in ("flow", "conversation"):
            Pm = A11.stack(point["common"], arms, models, unit)[0].mean(axis=2)
            for kind, Rc in both(A11.stack(reps["common"], arms, models, unit)).items():
                Rm = Rc.mean(axis=3)
                for (i, a), (j, b) in itertools.combinations(list(enumerate(arms)), 2):
                    for mi, m in enumerate(models):
                        for c in fixed:
                            k = cls.index(c)
                            lo, hi = A11.iv(Rm[:, i, mi, k] - Rm[:, j, mi, k], 5, 95)
                            eq.append({"benchmark": bench, "bootstrap": kind, "unit": unit, "model": m,
                                       "arm_a": a, "arm_b": b, "cls": c, "diff": Pm[i, mi, k] - Pm[j, mi, k],
                                       "lo90": lo, "hi90": hi,
                                       **{f"equiv_{mg}": bool(lo > -mg and hi < mg) for mg in A11.MARGINS}})
        A11.log(f"seedboot {bench} done")
    h = pd.DataFrame(h2)
    h.to_csv(OUT / "seedboot_h2.csv", index=False)
    v = A11.h2_verdict(h2)
    v.to_csv(OUT / "seedboot_h2_verdict.csv", index=False)
    e = pd.DataFrame(eq)
    e.to_csv(OUT / "seedboot_equivalence.csv", index=False)
    # the conversation-only rows must reproduce the frozen Phase 11 verdicts (same generator)
    ms = pd.read_csv(ROOT / "04_Results" / "phase11" / "analysis" / "ms_h2.csv")
    ms = ms[(ms["setting"] == "grouped flow own") & (ms["kind"] == "raw")].set_index(["benchmark"])
    for _, r in v[v["setting"] == "conversations"].iterrows():
        assert r["exporter_above"] == ms.loc[r["benchmark"], "exporter_above"], r
    print(v.to_string())
    print(e.groupby(["benchmark", "bootstrap", "unit"])[[f"equiv_{m}" for m in A11.MARGINS]].mean().round(3))
    return [OUT / "seedboot_h2.csv", OUT / "seedboot_h2_verdict.csv", OUT / "seedboot_equivalence.csv"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["rq5", "rq5_ht", "ranges", "bytes", "ac1", "seedboot", "all"])
    a = ap.parse_args()
    _selfcheck()
    OUT.mkdir(parents=True, exist_ok=True)
    outs = []
    if a.what in ("rq5", "all"):
        outs += rq5()
    if a.what == "rq5_ht":        # week 3, M9: needs phase8_verdicts.py --ht first
        outs += rq5("_ht")
    if a.what in ("ranges", "all"):
        outs += ranges()
    if a.what in ("bytes", "all"):
        outs += byte_conservation()
    if a.what in ("ac1", "all"):
        outs += gwet()
    if a.what == "seedboot":      # needs the arm cache, so not part of "all"
        outs += seedboot()
    if a.what not in ("bytes", "ac1"):
        verdicts = "verdicts_sched_ht.csv" if a.what == "rq5_ht" else "verdicts_sched.csv"
        write_manifest(f"revision_w2_{a.what}", inputs=[P8 / verdicts, P5 / "results.csv"],
                       outputs=outs, params={"margin": MARGIN, "retain": RETAIN})
