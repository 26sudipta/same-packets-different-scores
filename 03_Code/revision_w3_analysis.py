"""
Revision week 3 (supervisor feedback of 30 November 2026): H2 on the retraining runs of
revision_w3.py, by the Phase 11 machinery (phase11_analysis: cluster bootstrap over
conversations within schedule class, B = 1000, seed 0, H2 judged on the small classes with at
least 20 test conversations in every cell). Each subcommand scores the frozen Phase 5 grid and
the variant in one call, so both settings share the bootstrap draws.

  shortcut  CICIDS2017, all features against no TCP window, header length or segment size (M7)
  harm      CICIDS2017, all features against the 15 harmonized features (M7)
  convagg   CICIDS2017, per record against one row per conversation, harmonized features
            summed (M3); per conversation the "flow" unit is the conversation
  episode   UNSW-NB15, grouped split against the episode held-out split (campaign dependence)
  full      both benchmarks, seed 0 only, three models: subsample against full data. One seed
            has no seed term, so only the raw release and model shares are compared.
  retune    both benchmarks: the frozen grid against the grid retuned per seed (referee item 2
            of 7 December), H2, H4 and the Bot contrast, with the plan's decision rule.
            Writes 04_Results/revision/retune/analysis/retune_*.csv instead.

Writes 04_Results/revision/w3/analysis/<what>_h2.csv, <what>_h2_verdict.csv, <what>_macro.csv.

Usage, from the workspace root, NIDS_CACHE_ROOT set to the cache of run_w3.sh:
    .venv/bin/python 03_Code/revision_w3_analysis.py shortcut|harm|convagg|episode|full [--boot 1000]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase11_analysis as A11  # noqa: E402
import phase5_analysis as A  # noqa: E402
import phase5_grid as G  # noqa: E402
import revision_w3 as W  # noqa: E402
from manifest import write_manifest  # noqa: E402

OUT = W.W3 / "analysis"
P5 = A11.P5
P11FULL = W.ROOT / "04_Results" / "phase11" / "full"


def p5_root(bench):
    return lambda arm, model: P5 / "preds" / bench / arm


def compare(bench, arms, models, settings, B):
    """settings: (label, root_of, tag, split). H2 rows and macro-F1 over the fixed classes."""
    rows, mac = [], []
    for label, root_of, tag, split in settings:
        cells = A11.build(bench, arms, models, root_of, tag=tag, split=split)
        point, reps, _ = A11.replicate(cells, B, pops=("own",))
        elig, _ = A11.eligible(cells, arms, models, A.SMALL[bench])
        P = A11.stack(point["own"], arms, models, "flow")[0]
        R = A11.stack(reps["own"], arms, models, "flow")
        rows += A11.h2_rows(bench, label, P, R, cells.classes, elig)
        fi = [cells.classes.index(c) for c in A11.fixed_classes(cells, arms, models)]
        for unit in ("flow", "conversation"):
            Pu = A11.stack(point["own"], arms, models, unit)[0]
            for a in arms:
                for m in models:
                    mac.append({"benchmark": bench, "setting": label, "unit": unit, "arm": a,
                                "model": m, "macro_fixed": float(np.nanmean(
                                    Pu[arms.index(a), models.index(m)][..., fi]))})
        A11.log(f"{bench} {label}: {len(elig)} eligible classes")
    return rows, mac


def settings_for(what):
    """(bench, arms, models, settings) for one subcommand."""
    cic, unsw = W.CIC, W.UNSW
    if what == "shortcut":
        changed = {a for a in G.PRIMARY_ARMS[cic] if (W.W3 / "shortcut" / "preds" / cic / a).is_dir()}
        root = lambda a, m: (W.W3 / "shortcut" / "preds" / cic / a if a in changed  # noqa: E731
                             else P5 / "preds" / cic / a)
        return [(cic, G.PRIMARY_ARMS[cic], G.MODELS,
                 [("all features", p5_root(cic), "main", "grouped"),
                  ("without shortcut fields", root, "main", "grouped")])]
    if what in ("harm", "convagg"):
        tag = "main" if what == "harm" else "conv"
        label = "harmonized features" if what == "harm" else "per conversation, harmonized"
        return [(cic, G.PRIMARY_ARMS[cic], G.MODELS,
                 [("all features", p5_root(cic), "main", "grouped"),
                  (label, lambda a, m: W.W3 / what / "preds" / cic / a, tag, "grouped")])]
    if what == "episode":
        return [(unsw, G.PRIMARY_ARMS[unsw], G.MODELS,
                 [("grouped split", p5_root(unsw), "main", "grouped"),
                  ("episode held out", lambda a, m: W.W3 / "episode" / "preds" / unsw / a,
                   "main", "episode")])]
    if what == "full":
        def full_root(bench):
            return lambda a, m: (P11FULL if m == "rf" else W.W3 / "full") / "preds" / bench / a
        return [(b, G.PRIMARY_ARMS[b], G.MODELS,
                 [("subsample, seed 0", p5_root(b), "main", "grouped"),
                  ("full data, seed 0", full_root(b), "full", "grouped")]) for b in (cic, unsw)]
    raise KeyError(what)


RETUNE = W.ROOT / "04_Results" / "revision" / "retune"
P11 = W.ROOT / "04_Results" / "phase11" / "analysis"
W3A = W.W3 / "analysis"
WITHOUT_CIC = ", without CIC-UNSW-NB15"


def retune(B, retuned_root):
    """Referee item 2 (plan step A7): the frozen grid (the seed 0 choice reused for every seed)
    against the grid retuned on each seed's own training conversations (revision_retune.py).
    Both settings share the bootstrap draws. H2 on the own population, flow unit, also on the
    UNSW-NB15 releases the protocol named (classes eligible on all three, as phase5_analysis);
    H4 and the RQ3 table, which holds the Bot contrast, through rq4_block. The decision rule of
    the plan, fixed before any result: a change in an H2 verdict, the H4 verdict or the sign of
    the Bot contrast (flow F1, NFS-2023-nTE minus NFS-2023-TE) fires it."""
    real = retuned_root == RETUNE / "preds"
    out = RETUNE / ("analysis" if real else "analysis_selfcheck")
    rows, ws, tabs = [], [], []
    for bench in (W.CIC, W.UNSW):
        arms = G.PRIMARY_ARMS[bench]
        elig_seen = []
        for label, root in (("frozen", p5_root(bench)),
                            ("retuned", lambda a, m, b=bench: retuned_root / b / a)):
            cells = A11.build(bench, arms, G.MODELS, root)
            point, reps, _ = A11.replicate(cells, B, pops=("own",))
            elig, _ = A11.eligible(cells, arms, G.MODELS, A.SMALL[bench])
            elig_seen.append(elig)
            sets = [(label, arms)]
            if bench == W.UNSW:
                sets.append((label + WITHOUT_CIC, A.ARM_SETS[bench]["without_cic_unsw"]))
            for lab, ar in sets:
                P = A11.stack(point["own"], ar, G.MODELS, "flow")[0]
                R = A11.stack(reps["own"], ar, G.MODELS, "flow")
                rows += A11.h2_rows(bench, lab, P, R, cells.classes, elig)
            w, _, tab = A11.rq4_block(bench, cells, B, label, arms, G.MODELS, "main")
            ws.append(w)
            tabs.append(tab)
            A11.log(f"{bench} {label}: done")
        assert elig_seen[0] == elig_seen[1], "eligibility depends on test support only"
    h2, w, tab = pd.DataFrame(rows), pd.concat(ws), pd.concat(tabs)
    retune_check_frozen(h2, w, tab, B)
    verdict = A11.h2_verdict(rows)
    decision = retune_decision(verdict, w, tab)
    out.mkdir(parents=True, exist_ok=True)
    outs = [out / f for f in ("retune_h2.csv", "retune_h2_verdict.csv", "retune_h4.csv",
                              "retune_rq3.csv", "retune_decision.csv")]
    for df, p in zip((h2, verdict, w, tab, decision), outs):
        df.to_csv(p, index=False)
    print(verdict.to_string())
    print(w.drop(columns=["fixed_classes"]).to_string())
    print(decision.to_string())
    print("DECISION RULE FIRES" if decision["changed"].any() else "decision rule does not fire")
    write_manifest("revision_w3_retune", inputs=[], outputs=outs,
                   params={"boot": B, "retuned_root": str(retuned_root)})


def retune_check_frozen(h2, w, tab, B):
    """The frozen setting must reproduce the numbers already published from the same code."""
    w0 = pd.read_csv(P11 / "schedule_h4_check.csv").iloc[0]
    f = w[(w["variant"] == "frozen") & (w["benchmark"] == W.CIC)].iloc[0]
    cols = ["w_flow", "w_conversation", "diff"] + (["lo", "hi"] if B == 1000 else [])
    assert all(np.isclose(f[c], w0[c]) for c in cols) and (B != 1000 or f["verdict"] == w0["verdict"]), \
        "frozen CICIDS2017 H4 differs from schedule_h4_check"
    mu = pd.read_csv(P11 / "models_w.csv").set_index(["benchmark", "models"]).loc[(W.UNSW, "three models")]
    f = w[(w["variant"] == "frozen") & (w["benchmark"] == W.UNSW)].iloc[0]
    assert all(np.isclose(f[c], mu[c]) for c in ("w_flow", "w_conversation", "diff")), \
        "frozen UNSW-NB15 W differs from models_w"
    f0 = pd.read_csv(P11 / "schedule_f1_check.csv")
    m = tab[tab["variant"] == "frozen"].merge(f0, on=["benchmark", "unit", "arm", "cls"])
    assert len(m) == len(f0) and np.allclose(m["f1_mean_x"], m["f1_mean_y"], equal_nan=True), \
        "frozen RQ3 table differs from schedule_f1_check"
    if B == 1000:   # the H2 rows of the frozen grid, as the week 3 comparisons published them
        for bench, src, lab in ((W.CIC, "shortcut_h2.csv", "all features"),
                                (W.UNSW, "episode_h2.csv", "grouped split")):
            ref = pd.read_csv(W3A / src)
            ref = ref[ref["setting"] == lab].reset_index(drop=True)
            got = h2[(h2["benchmark"] == bench) & (h2["setting"] == "frozen")].reset_index(drop=True)
            assert np.allclose(got[["contrast", "lo", "hi"]], ref[["contrast", "lo", "hi"]]) and \
                list(got["verdict"]) == list(ref["verdict"]), f"frozen {bench} H2 differs from {src}"


def retune_decision(verdict, w, tab):
    """One row per item of the decision rule: frozen against retuned."""
    rows = []
    v = verdict.set_index(["benchmark", "setting"])
    for bench, suffix in ((W.CIC, ""), (W.UNSW, ""), (W.UNSW, WITHOUT_CIC)):
        a, b = v.loc[(bench, "frozen" + suffix)], v.loc[(bench, "retuned" + suffix)]
        rows.append({"item": f"H2 {bench}{suffix}",
                     "frozen": f"{a['h2']} ({a['exporter_above']} of {a['eligible']})",
                     "retuned": f"{b['h2']} ({b['exporter_above']} of {b['eligible']})",
                     "changed": a["h2"] != b["h2"]})
    for bench in (W.CIC, W.UNSW):
        x = w[w["benchmark"] == bench].set_index("variant")
        rows.append({"item": f"H4 {bench}",
                     "frozen": f"{x.loc['frozen', 'verdict']} ({x.loc['frozen', 'diff']:+.3f})",
                     "retuned": f"{x.loc['retuned', 'verdict']} ({x.loc['retuned', 'diff']:+.3f})",
                     "changed": x.loc["frozen", "verdict"] != x.loc["retuned", "verdict"]})
    t = tab[(tab["benchmark"] == W.CIC) & (tab["cls"] == "bot")].set_index(["variant", "unit", "arm"])["f1_mean"]
    for unit, rule in (("flow", True), ("conversation", False)):
        d = {s: t[(s, unit, "nfs2023_nte")] - t[(s, unit, "nfs2023_te")] for s in ("frozen", "retuned")}
        rows.append({"item": f"Bot nTE minus TE, {unit} F1" + ("" if rule else " (not in the rule)"),
                     "frozen": f"{d['frozen']:+.3f}", "retuned": f"{d['retuned']:+.3f}",
                     "changed": rule and np.sign(d["frozen"]) != np.sign(d["retuned"])})
    return pd.DataFrame(rows)


def run(what, B):
    if what == "full":
        A11.SEEDS = [0]      # only seed 0 was trained on the full data
    rows, mac = [], []
    for bench, arms, models, settings in settings_for(what):
        r, m = compare(bench, arms, models, settings, B)
        rows += r
        mac += m
    OUT.mkdir(parents=True, exist_ok=True)
    outs = [OUT / f"{what}_h2.csv", OUT / f"{what}_h2_verdict.csv", OUT / f"{what}_macro.csv"]
    pd.DataFrame(rows).to_csv(outs[0], index=False)
    v = A11.h2_verdict(rows)
    v.to_csv(outs[1], index=False)
    pd.DataFrame(mac).to_csv(outs[2], index=False)
    print(v.to_string())
    write_manifest(f"revision_w3_{what}", inputs=[], outputs=outs, params={"boot": B})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["shortcut", "harm", "convagg", "episode", "full", "retune"])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--retuned-root", type=Path, default=RETUNE / "preds",
                    help="retune only; the frozen preds root gives a zero-difference self-check")
    a = ap.parse_args()
    if a.what == "retune":
        retune(a.boot, a.retuned_root)
    else:
        run(a.what, a.boot)
