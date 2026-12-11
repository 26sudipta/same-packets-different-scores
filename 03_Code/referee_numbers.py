"""
Referee items of 7 December 2026 (00_Plan/Referee_Triage_7Dec2026.md): the numbers the text adds,
as macros named Ref..., and the supplement table of lost votes (tables/tab_votes.tex). Called by
make_numbers.py with its macro store and writer, as revision_numbers.py is, so every number still
reaches the paper through one script.

Inputs: 04_Results/revision/referee/vote_disagreement.csv and tuning_overlap.csv
(revision_referee.py), 04_Results/phase11/analysis/equivalence.csv,
04_Results/revision/rq5_posthoc.csv, 04_Results/revision/retune/diff.csv (revision_retune.py) and
04_Results/revision/retune/analysis/ (revision_w3_analysis.py retune).
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "04_Results"
CIC, UNSW = "CICIDS2017", "UNSW-NB15"
MARGIN = 0.05   # the equivalence margin the text discusses (review_numbers, RevEq...Five)
NOT_DECIDABLE = ("not estimable", "not supported (zero by construction)")
ORDER = ((CIC, ["cic_original", "wtmc2021", "crisis2022_rpd", "lycos", "nfs2023_nte", "nfs2023_te", "bccc2017"]),
         (UNSW, ["unsw_dedup", "nf_unsw_v3", "cic_unsw"]))


def referee(M, write, f3, s3, n, pct, word, arm_name, class_name):
    outs = [votes(M, write, n, pct, arm_name, class_name)]
    equivalence(M, n, s3)
    rq5_pair(M, word)
    outs.append(retune(M, write, s3, n, pct, arm_name, class_name))
    return outs


def votes(M, write, n, pct, arm_name, class_name):
    """Item 1: true attack conversations where some record predicts the true class (the event of
    Eq. 2) but the vote of the "any" rule picks another attack class."""
    src = "revision/referee/vote_disagreement.csv"
    d = pd.read_csv(RES / src)
    rel = d.groupby(["benchmark", "arm"])[["n", "lost"]].sum()
    rel["share"] = rel["lost"] / rel["n"]
    worst = rel["share"].idxmax()
    assert worst == (UNSW, "cic_unsw"), worst
    M("RefVoteUnswCicLost", n(rel.loc[worst, "lost"]), src + ", CIC-UNSW-NB15, summed over models and seeds")
    M("RefVoteUnswN", n(rel.loc[worst, "n"]), src + ", true attack conversations, summed over models and seeds")
    M("RefVoteUnswCicPct", pct(rel.loc[worst, "share"], 2), src + ", CIC-UNSW-NB15, percent")
    M("RefVoteBcccPct", pct(rel.loc[(CIC, "bccc2017"), "share"], 2), src + ", BCCC, percent")
    M("RefVoteOrigPct", pct(rel.loc[(CIC, "cic_original"), "share"], 2), src + ", CIC original, percent")
    rest = rel.drop([worst, (CIC, "bccc2017"), (CIC, "cic_original")])
    M("RefVoteRestN", n(rest["lost"].max()), src + ", most lost votes in any of the other seven releases")
    M("RefVoteRestPct", pct(rest["share"].max(), 2), src + ", largest share in any of the other seven releases")

    # Web XSS: lost only in BCCC and CIC original among the CICIDS2017 releases (text)
    x = d[d["cls"] == "web_xss"].groupby(["arm", "model"])[["n", "lost"]].sum()
    x["share"] = x["lost"] / x["n"]
    assert set(x[x["lost"] > 0].index.get_level_values("arm")) == {"bccc2017", "cic_original"}
    assert x["n"].nunique() == 1
    xb = x.loc["bccc2017"]
    M("RefVoteXssN", n(x["n"].iloc[0]), src + ", Web XSS test conversations per release and model, summed over seeds")
    M("RefVoteXssBcccMin", pct(xb.loc[["rf", "lgbm"], "share"].min()), src + ", BCCC, random forest and LightGBM, percent")
    M("RefVoteXssBcccMax", pct(xb.loc[["rf", "lgbm"], "share"].max()), src + ", BCCC, random forest and LightGBM, percent")
    assert xb.loc["mlp", "lost"] == 0, "text: the multilayer perceptron loses no Web XSS vote in BCCC"
    xo = x.loc["cic_original", "share"]
    M("RefVoteXssOrigMin", pct(xo.min()), src + ", CIC original, lowest model, percent")
    M("RefVoteXssOrigMax", pct(xo.max()), src + ", CIC original, highest model, percent")

    cls = d.groupby(["benchmark", "arm", "cls"])[["n", "lost"]].sum()
    rows = []
    assert set(rel.index) == {(b, a) for b, arms in ORDER for a in arms}
    for bench, arms in ORDER:
        if rows:
            rows.append(r"\midrule")
        for arm in arms:
            r = rel.loc[(bench, arm)]
            c = cls.loc[(bench, arm)]
            top = c["lost"].idxmax()
            rows.append(" & ".join([arm_name[arm], n(r["n"]), n(r["lost"]), pct(r["share"], 2),
                                    f"{class_name[top]}, {n(c.loc[top, 'lost'])} of {n(c.loc[top, 'n'])}"])
                        + r" \\")
    body = (r"""\begin{table}[t]
\caption{Attack conversations whose multiclass vote differs from the event of Eq.~\eqref{eq:convrecall}:
some record predicts the true class, but the vote of the ``any'' rule picks another attack class, so
the conversation counts as missed for its class. Common population, grouped split; counts summed over
three models and five seeds. Last column: the class with most such conversations, and how many of its
conversations are affected}\label{tab:votes}
\footnotesize
\begin{tabular}{@{}lrrrl@{}}
\toprule
Release & Conversations & Vote lost & Percent & Class most affected \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    return write("tab_votes.tex", body, "04_Results/" + src)


def equivalence(M, n, s3):
    """Item m2: per-class comparisons equivalent within the margin, wholly beyond it (the whole
    90 percent interval outside), or undecided."""
    src = "phase11/analysis/equivalence.csv"
    e = pd.read_csv(RES / src)
    e = e[e["cls"] != "MACRO_FIXED"]
    beyond = (e["lo90"] >= MARGIN) | (e["hi90"] <= -MARGIN)
    equiv = e[f"equiv_{MARGIN}"]
    assert not (beyond & equiv).any()
    for bench, tag in ((CIC, "Cic"), (UNSW, "Unsw")):
        for unit, ut in (("flow", "Flow"), ("conversation", "Conv")):
            q = (e["benchmark"] == bench) & (e["unit"] == unit)
            M(f"RefEq{tag}{ut}Equiv", n((q & equiv).sum()), src + ", per class, equivalent at 0.05")
            M(f"RefEq{tag}{ut}Beyond", n((q & beyond).sum()), src + ", per class, 90 percent interval beyond 0.05")
            M(f"RefEq{tag}{ut}Undecided", n((q & ~equiv & ~beyond).sum()), src + ", per class, neither")
            assert (q & beyond).sum() > (q & ~equiv & ~beyond).sum(), "text: most failures are differences beyond the margin"
    ex = e[(e["benchmark"] == CIC) & (e["unit"] == "conversation") & (e["model"] == "rf") &
           (e["cls"] == "ftp_patator") & (e["arm_a"] == "cic_original") & (e["arm_b"] == "wtmc2021")]
    assert len(ex) == 1 and ex["hi90"].iloc[0] <= -MARGIN, "text: the FTP-Patator example is beyond the margin"
    M("RefEqFtpLo", s3(ex["lo90"].iloc[0]), src + ", random forest, FTP-Patator, CIC original minus WTMC-2021, conversation unit")
    M("RefEqFtpHi", s3(ex["hi90"].iloc[0]), src + ", same row, upper end")


def rq5_pair(M, word):
    """Item 5: the pre-registered rules on the same comparisons the post hoc rules decide."""
    src = "revision/rq5_posthoc.csv"
    d = pd.read_csv(RES / src)
    dec = d[d["counted"] & ~d["posthoc"].isin(NOT_DECIDABLE)]
    M("RefFivePreSame", word(int((dec["preregistered"] == "survives").sum())),
      src + ", post hoc decidable comparisons that survive the pre-registered rules")


def retune(M, write, s3, n, pct, arm_name, class_name):
    """Item 2: seeds 1 to 4 retuned on their own training conversations, with the categorical
    columns coded from training rows (plan steps A4 to A7), against the frozen grid, which reuses
    the seed 0 choice. The text says that no H2 or H4 verdict and not the sign of the Bot contrast
    changed, so this fails if the decision rule fired."""
    ov = pd.read_csv(RES / "revision/referee/tuning_overlap.csv")
    share = pd.concat([ov[f"in_test_s{k}"] / ov["n_val"] for k in (1, 2, 3, 4)])
    assert len(ov) == 10 and share.max() - share.min() < 0.01, "text: about the same share in every arm and seed"
    M("RefTuneOverlapPct", pct(share.mean()), "revision/referee/tuning_overlap.csv, seed 0 validation "
      "conversations in the test set of seeds 1 to 4, mean over primary arms and seeds, percent")
    src = "revision/retune/diff.csv"
    d = pd.read_csv(RES / src)
    assert len(d) == 120 and set(d["seed"]) == {1, 2, 3, 4}
    M("RefRetuneCells", n(len(d)), src + ", arm, model and seed cells of seeds 1 to 4")
    M("RefRetuneChanged", n(d["changed"].sum()), src + ", cells whose own tuning chose another setting")

    a = RES / "revision/retune/analysis"
    dec = pd.read_csv(a / "retune_decision.csv")
    assert not dec["changed"].any(), "the decision rule fired: the text and this table must follow the retuned grid"
    v = pd.read_csv(a / "retune_h2_verdict.csv").set_index(["benchmark", "setting"])
    w = pd.read_csv(a / "retune_h4.csv").set_index(["benchmark", "variant"])
    t = pd.read_csv(a / "retune_rq3.csv")
    t = t[(t["benchmark"] == CIC) & (t["cls"] == "bot") & (t["unit"] == "flow")].set_index(["variant", "arm"])["f1_mean"]
    without = ", without " + arm_name["cic_unsw"]
    settings = ("frozen", "retuned")

    def h2(bench, suffix=""):
        return [f"{v.loc[(bench, s + suffix), 'h2']}, {n(v.loc[(bench, s + suffix), 'exporter_above'])} of "
                f"{n(v.loc[(bench, s + suffix), 'eligible'])}" for s in settings]

    def h4(bench):
        verdict = {"not supported (undecided)": "undecided"}
        return [f"{s3(w.loc[(bench, s), 'diff'])} [{s3(w.loc[(bench, s), 'lo'])}, {s3(w.loc[(bench, s), 'hi'])}], "
                f"{verdict.get(w.loc[(bench, s), 'verdict'], w.loc[(bench, s), 'verdict'])}" for s in settings]

    bot = [s3(t[(s, "nfs2023_nte")] - t[(s, "nfs2023_te")]) for s in settings]
    rows = [("H2, " + CIC, h2(CIC)), ("H2, " + UNSW, h2(UNSW)), ("H2, " + UNSW + without, h2(UNSW, without)),
            ("H4, " + CIC + r", difference in $W$", h4(CIC)), ("H4, " + UNSW + r", difference in $W$", h4(UNSW)),
            (f"{class_name['bot']}, flow F1, {arm_name['nfs2023_nte']} minus {arm_name['nfs2023_te']}", bot)]
    fh = w.loc[(CIC, "frozen"), "hi"]
    body = (r"""\begin{table}[t]
\caption{The grid of the paper (frozen: each arm and model uses the setting tuned on seed 0 for every
seed) against a grid tuned on each seed's own training conversations, with the categorical columns of
BCCC and the original UNSW-NB15 coded from training rows only (retuned). In seeds 1 to 4, """
            + n(d["changed"].sum()) + " of " + n(len(d)) + r""" arm, model and seed cells chose another
setting. Both grids share one set of bootstrap draws, so on CICIDS2017 the frozen H4 interval ends at """
            + s3(fh) + r""" here and at \RQfourDiffHi{} in Table~\ref{tab:rq4-h4}, which uses other draws. A percentile
interval of a difference in $W$ need not contain the point estimate}\label{tab:retune}
\footnotesize
\begin{tabularx}{\linewidth}{@{}LLL@{}}
\toprule
Item & Frozen & Retuned \\
\midrule
""" + "\n".join(f"{item} & {fr} & {rt} \\\\" for item, (fr, rt) in rows) + r"""
\bottomrule
\end{tabularx}
\end{table}
""")
    return write("tab_retune.tex", body, "04_Results/revision/retune/analysis/ and " + src)
