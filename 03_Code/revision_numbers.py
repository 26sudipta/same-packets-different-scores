"""
Revision of December 2026 (supervisor feedback of 30 November): the numbers the manuscript
quotes from revision_w2.py, as macros and one table. Called by make_numbers.py with its macro
store and writer, as review_numbers.py is, so every number still reaches the paper through one
script.

Inputs, 04_Results/revision/: rq5_posthoc.csv, rq5_posthoc_by_paper.csv, published_gaps.csv,
f1_ranges.csv, byte_conservation.csv, ac1.csv, specific_agreement.csv.
Outputs: macros named Wtwo..., and 05_Paper/tables/rq5_posthoc.tex.
"""
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REV = ROOT / "04_Results" / "revision"
CIC, UNSW = "CICIDS2017", "UNSW-NB15"
PAPER = {"R1": "R1 Rosay et al.", "R2": "R2 Engelen et al.", "R3": "R3 Lanvin et al.",
         "R4": "R4 Sarhan et al.", "R5": "R5 Pekar and Jozsa"}
COLS = [("survives", "Survives"), ("survives below half", "Below\\\\half"),
        ("equivalent to zero", "Equiv.\\\\zero"), ("reverses", "Reverses"),
        ("contradicted", "Contra-\\\\dicted"), ("undecided", "Unde-\\\\cided")]


def two(h):
    """A header cell on up to two lines."""
    return r"\begin{tabular}[b]{@{}c@{}}" + h + r"\end{tabular}"
NOT_DECIDABLE = ("not estimable", "not supported (zero by construction)")


def revision(M, write, f3, s3, n, pct, word):
    src = "revision/"
    outs = []

    # ------------------------------------------------------------ M9: RQ5 post hoc rules
    d = pd.read_csv(REV / "rq5_posthoc.csv")
    c = d[d["counted"]]
    dec = c[~c["posthoc"].isin(NOT_DECIDABLE)]
    M("WtwoMargin", "0.01", src + "rq5_posthoc.csv, revision_w2.MARGIN")
    M("WtwoComparisons", str(len(c)), src + "rq5_posthoc.csv, rows after merging mirrors")
    M("WtwoMerged", word(int((~d["counted"]).sum())), src + "rq5_posthoc.csv, merged rows")
    M("WtwoDecided", str(len(dec)), src + "rq5_posthoc.csv")
    for key, name in (("survives", "Survive"), ("survives below half", "BelowHalf"),
                      ("equivalent to zero", "Zero"), ("reverses", "Reverse"),
                      ("contradicted", "Contra"), ("undecided", "Undecided")):
        M(f"Wtwo{name}", word(int((dec["posthoc"] == key).sum())), src + "rq5_posthoc.csv")
    changed = d[d["counted"] & (d["posthoc"] != d["preregistered"])]
    M("WtwoChanged", word(len(changed)), src + "rq5_posthoc.csv, verdict differs from the pre-registered one")
    r = d.set_index(["claim", "contrast"])
    for (cl, con), tag in ((("R2", "bot"), "Bot"), (("R2", "web_xss"), "Xss"),
                           (("R5", "b_Thursday_nte_vs_cic"), "ThuNteCic"), (("R4", "worms_v2"), "Worms"),
                           (("R1", "lda"), "Lda")):
        M(f"WtwoRatio{tag}", pct(r.loc[(cl, con), "ratio"]), src + "rq5_posthoc.csv, conversation gap over published gap, percent")
    M("WtwoRoneMaxPub", f3(r.loc[[("R1", "rf"), ("R1", "dt")], "published_gap"].abs().max()),
      src + "rq5_posthoc.csv, larger published R1 gap of the random forest and the decision tree")
    tue = r.loc[[("R5", k) for k in r.loc["R5"].index if k.startswith("a_Tuesday")], "ratio"]
    M("WtwoRatioTueMin", pct(tue.min()), src + "rq5_posthoc.csv, R5 Tuesday rows")
    M("WtwoRatioTueMax", pct(tue.max()), src + "rq5_posthoc.csv, R5 Tuesday rows")
    rows = []
    for claim, g in c.groupby("claim"):
        cnt = g["posthoc"].value_counts()
        nd = int(g["posthoc"].isin(NOT_DECIDABLE).sum())
        pre = int((g["preregistered"] == "survives").sum())
        rows.append(" & ".join([PAPER[claim], str(len(g)), str(nd)] +
                               [str(int(cnt.get(k, 0))) for k, _ in COLS] + [str(pre)]) + r" \\")
    allc = dec["posthoc"].value_counts()
    rows.append(r"\midrule")
    rows.append(" & ".join(["All", str(len(c)), str(len(c) - len(dec))] +
                           [str(int(allc.get(k, 0))) for k, _ in COLS] +
                           [str(int((c["preregistered"] == "survives").sum()))]) + r" \\")
    body = (r"""\begin{table*}[t]
\caption{RQ5 verdicts per paper under rules added after the review (post hoc), beside the count of
the pre-registered rules. One practical-equivalence margin of \WtwoMargin{} in the claim's own
metric for every rule: a directional claim survives when the whole 95 percent interval of the
conversation-level gap lies beyond the margin on the published side and the gap keeps at least
half of the published gap; it survives below half when the interval clears the margin but the gap
is smaller than half; it is equivalent to zero when the interval lies inside the margin; it
reverses when the interval lies beyond the margin on the other side. A claim of no difference
survives inside the margin and is contradicted beyond it. Comparisons: contrasts after merging
two that score the same pair of releases on the same conversations (R3 Exp\_RD against Exp\_RP
with Exp\_RPD against Exp\_RP, and R5 Thursday NFS-2023-nTE against NFS-2023-TE with its mirror);
a merged pair takes the verdict of its directional claim. Not decidable: not estimable or zero by
construction. Pre-reg.\ survives: the same comparisons judged by the rules of
Section~\ref{sec:claims}.}\label{tab:rq5-posthoc}
\footnotesize
\setlength{\tabcolsep}{2pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrr@{}}
\toprule
Paper & """ + " & ".join(two(h) for h in ["Compar-\\\\isons", "Not\\\\decidable"] + [h for _, h in COLS]
                          + ["Pre-reg.\\\\survives"]) + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular*}
\end{table*}
""")
    outs.append(write("rq5_posthoc.tex", body, "04_Results/revision/rq5_posthoc.csv"))

    # ------------------------------------------------------------ M9: RQ5 at full-data prevalence (week 3)
    vh = ROOT / "04_Results" / "phase8" / "verdicts_sched_ht.csv"
    if vh.exists() and (REV / "rq5_posthoc_ht.csv").exists():
        hsrc = "phase8/verdicts_sched_ht.csv"
        v0 = pd.read_csv(ROOT / "04_Results" / "phase8" / "verdicts_sched.csv").set_index(["claim", "contrast"])
        v1 = pd.read_csv(vh).set_index(["claim", "contrast"])
        assert v0.index.equals(v1.index)
        M("WthreeHtPreSurvive", str(int((v1["verdict"] == "survives").sum())), hsrc + ", pre-registered rules")
        M("WthreeHtPreChanged", word(int((v0["verdict"] != v1["verdict"]).sum())), hsrc + ", against verdicts_sched.csv")
        M("WthreeHtQthreeGap", f"{v1.loc[('R3', 'Q3'), 'conv_gap']:.4f}", hsrc + ", R3 Q3 conversation gap, four decimals (0.000 at three)")
        M("WthreeHtQthreePub", f3(v1.loc[("R3", "Q3"), "published_gap"]), hsrc)
        M("WthreeHtThuNteTe", f3(v1.loc[("R5", "b_Thursday_nte_vs_te"), "conv_gap"]), hsrc)
        dh = pd.read_csv(REV / "rq5_posthoc_ht.csv")
        ch = dh[dh["counted"]]
        dech = ch[~ch["posthoc"].isin(NOT_DECIDABLE)]
        assert len(dech) == len(dec), "the same comparisons are decidable with and without weights"
        for key, name in (("survives", "Survive"), ("survives below half", "BelowHalf"),
                          ("equivalent to zero", "Zero"), ("reverses", "Reverse"), ("contradicted", "Contra")):
            M(f"WthreeHt{name}", word(int((dech["posthoc"] == key).sum())), src + "rq5_posthoc_ht.csv")
        both = d.merge(dh, on=["claim", "contrast"], suffixes=("", "_ht"))
        M("WthreeHtChanged", word(int((both["counted"] & (both["posthoc"] != both["posthoc_ht"])).sum())),
          src + "rq5_posthoc.csv against rq5_posthoc_ht.csv, counted comparisons")
        rh = dh.set_index(["claim", "contrast"])
        M("WthreeHtRatioThuNteCic", pct(rh.loc[("R5", "b_Thursday_nte_vs_cic"), "ratio"]),
          src + "rq5_posthoc_ht.csv, conversation gap over published gap, percent")

    # ------------------------------------------------------------ delta 0.05 from the published gaps
    pg = pd.read_csv(REV / "published_gaps.csv")
    a = pg["abs_gap"]
    M("WtwoGapsN", word(len(pg)) if len(pg) < 14 else str(len(pg)), src + "published_gaps.csv, directional claims")
    M("WtwoGapsMedian", f3(a.median()), src + "published_gaps.csv, median absolute published gap")
    M("WtwoGapsQone", f3(a.quantile(0.25)), src + "published_gaps.csv, lower quartile")
    small = a < 0.02
    M("WtwoGapsBelowTwo", word(int(small.sum())), src + "published_gaps.csv, absolute gap below 0.02")
    M("WtwoGapsRest", str(int((~small).sum())), src + "published_gaps.csv, absolute gap 0.02 or more")
    M("WtwoGapsRestMin", f3(a[~small].min()), src + "published_gaps.csv, smallest absolute gap of 0.02 or more")

    # ------------------------------------------------------------ M8: absolute F1 ranges
    fr = pd.read_csv(REV / "f1_ranges.csv")
    fr = fr[fr["unit"] == "flow"].set_index(["benchmark", "cls"])
    for k, tag in (("dos_slowhttptest", "Slowhttp"), ("dos_slowloris", "Slowloris"),
                   ("ssh_patator", "Ssh"), ("bot", "Bot"), ("web_xss", "Xss")):
        M(f"WtwoRange{tag}", f3(fr.loc[(CIC, k), "arm_range"]), src + "f1_ranges.csv, flow, release means")
    M("WtwoRangeGeneric", f3(fr.loc[(UNSW, "generic"), "arm_range"]), src + "f1_ranges.csv")
    M("WtwoXssMean", f3(fr.loc[(CIC, "web_xss"), "mean_f1"]), src + "f1_ranges.csv, mean over arms, models, seeds")
    M("WtwoWebBfMean", f3(fr.loc[(CIC, "web_bruteforce"), "mean_f1"]), src + "f1_ranges.csv")

    # ------------------------------------------------------------ M5: byte conservation
    b = pd.read_csv(REV / "byte_conservation.csv")

    def bc(bench, x, y, grp="all", col="exact"):
        q = b[(b["benchmark"] == bench) & (b["group"] == grp) &
              (((b["arm_a"] == x) & (b["arm_b"] == y)) | ((b["arm_a"] == y) & (b["arm_b"] == x)))]
        assert len(q) == 1, (bench, x, y, grp)
        return q.iloc[0][col]
    fam = [bc(CIC, x, y) for x, y in (("crisis2022_rpd", "wtmc2021"), ("bccc2017", "wtmc2021"),
                                      ("bccc2017", "crisis2022_rpd"))]
    M("WtwoByteFamilyMin", pct(min(fam), 2), src + "byte_conservation.csv, BCCC, CRiSIS-2022, WTMC-2021 pairs, exact")
    M("WtwoByteLycos", pct(bc(CIC, "lycos", "wtmc2021")), src + "byte_conservation.csv, exact")
    M("WtwoByteOrigAll", pct(bc(CIC, "cic_original", "wtmc2021")), src + "byte_conservation.csv, exact")
    M("WtwoByteOrigAttack", pct(bc(CIC, "cic_original", "wtmc2021", "attack")), src + "byte_conservation.csv, exact, attack")
    M("WtwoByteOrigBenign", pct(bc(CIC, "cic_original", "wtmc2021", "benign")), src + "byte_conservation.csv, exact, benign")
    M("WtwoByteTeExact", pct(bc(CIC, "nfs2023_nte", "nfs2023_te")), src + "byte_conservation.csv, exact")
    M("WtwoByteTeOne", pct(bc(CIC, "nfs2023_nte", "nfs2023_te", col="within_1pct")), src + "byte_conservation.csv, within 1 percent")
    less = bc(CIC, "nfs2023_nte", "nfs2023_te", "direction:te_less", "share")
    more = bc(CIC, "nfs2023_nte", "nfs2023_te", "direction:te_more", "share")
    split = bc(CIC, "nfs2023_nte", "nfs2023_te", "direction:te_less_and_more_records", "share")
    assert more == 0, "TE never holds more bytes than nTE"
    M("WtwoByteTeLess", pct(less, 1), src + "byte_conservation.csv, TE fewer bytes than nTE")
    M("WtwoByteTeLessSplit", pct(split / less), src + "byte_conservation.csv, of those, TE has more records")
    M("WtwoByteNfsCross", pct(bc(CIC, "nfs2023_nte", "wtmc2021", col="median_rel_diff")),
      src + "byte_conservation.csv, median relative difference, NFStream against CICFlowMeter family")
    M("WtwoByteUnswVthree", pct(bc(UNSW, "nf_unsw_v3", "unsw_original")), src + "byte_conservation.csv, exact")
    M("WtwoByteUnswVthreeAttackFive", pct(bc(UNSW, "nf_unsw_v3", "unsw_original", "attack", "within_5pct")),
      src + "byte_conservation.csv, attack, within 5 percent")

    # ------------------------------------------------------------ M5: packet conservation (week 3)
    pp = REV / "packet_conservation_full.csv"
    if pp.exists():
        pk = pd.read_csv(pp)

        def pc(bench, x, y, col="exact", grp="all"):
            """col for the pair (x, y); a_more / b_more are turned to 'x more' / 'y more'."""
            q = pk[(pk["benchmark"] == bench) & (pk["group"] == grp) &
                   (((pk["arm_a"] == x) & (pk["arm_b"] == y)) | ((pk["arm_a"] == y) & (pk["arm_b"] == x)))]
            assert len(q) == 1, (bench, x, y, grp)
            q = q.iloc[0]
            if col in ("x_more", "y_more"):
                first = (col == "x_more") == (q["arm_a"] == x)
                return q["a_more"] if first else q["b_more"]
            return q[col]
        psrc = src + "packet_conservation_full.csv"
        fam = [pc(CIC, x, y) for x, y in (("crisis2022_rpd", "wtmc2021"), ("bccc2017", "wtmc2021"),
                                          ("bccc2017", "crisis2022_rpd"))]
        M("WthreePktFamilyMin", pct(min(fam), 1), psrc + ", BCCC, CRiSIS-2022, WTMC-2021 pairs, exact")
        for arm, tag in (("cic_original", "Orig"), ("lycos", "Lycos"), ("nfs2023_nte", "Nte"),
                         ("nfs2023_te", "Te")):
            M(f"WthreePkt{tag}Exact", pct(pc(CIC, arm, "wtmc2021")), psrc + ", exact against WTMC-2021")
            M(f"WthreePkt{tag}Fewer", pct(pc(CIC, arm, "wtmc2021", "y_more")),
              psrc + ", share of conversations where WTMC-2021 holds more packets")
            M(f"WthreePkt{tag}More", pct(pc(CIC, arm, "wtmc2021", "x_more"), 1),
              psrc + ", share where this release holds more packets than WTMC-2021")
        # The More macros round to 0.0, which reads as "never"; the text quotes this count instead.
        more_n = [round(pc(CIC, arm, "wtmc2021", "x_more") * pc(CIC, arm, "wtmc2021", "conversations"))
                  for arm in ("lycos", "nfs2023_nte", "nfs2023_te")]
        M("WthreePktMoreMaxN", n(max(more_n)),
          psrc + ", most conversations in which LYCOS or an NFS-2023 release holds more packets than WTMC-2021")
        assert pc(CIC, "nfs2023_te", "nfs2023_nte", "x_more") == 0, "text: TE never holds more packets than nTE"
        M("WthreePktTeNteExact", pct(pc(CIC, "nfs2023_te", "nfs2023_nte")), psrc + ", exact")
        M("WthreePktTeNteFewer", pct(pc(CIC, "nfs2023_te", "nfs2023_nte", "y_more")), psrc + ", nTE holds more")
        M("WthreePktTeNteMore", pct(pc(CIC, "nfs2023_te", "nfs2023_nte", "x_more"), 2), psrc + ", TE holds more")
        M("WthreePktUnswVthree", pct(pc(UNSW, "nf_unsw_v3", "unsw_dedup")), psrc + ", exact")
        M("WthreePktUnswCic", pct(pc(UNSW, "cic_unsw", "unsw_dedup")), psrc + ", exact")
        M("WthreePktUnswCicFewer", pct(pc(UNSW, "cic_unsw", "unsw_dedup", "y_more")),
          psrc + ", original (deduplicated) holds more packets than CIC-UNSW-NB15")
        M("WthreePktUnswCicFive", pct(pc(UNSW, "cic_unsw", "unsw_dedup", "within_5pct")), psrc + ", within 5 percent")

    # ------------------------------------------------------------ M5: conversations from the pcap (m5_pcap.py)
    mp = REV / "m5_pcap" / "summary.csv"
    if mp.exists():
        sm = pd.read_csv(mp).set_index("item")["value"]
        cv = pd.read_csv(REV / "m5_pcap" / "coverage.csv")
        msrc = src + "m5_pcap/"
        ni = sm["instrument conversations"]
        M("MfivePcapPackets", n(sm["packets read"]), msrc + "summary.csv, packets in the Wednesday capture")
        M("MfivePcapConv", n(sm["packet conversations"]), msrc + "summary.csv, conversations built from packets")
        M("MfivePcapInstConv", n(ni), msrc + "summary.csv, instrument conversations, Wednesday")
        M("MfivePcapOneToOne", pct(sm["instrument conv. matching 1 packet conv."] / ni, 1),
          msrc + "summary.csv, share of instrument conversations matching exactly one packet conversation")
        M("MfivePcapMerged", pct(sm["instrument conv. matching 2+ packet conv. (merged)"] / ni, 1),
          msrc + "summary.csv, share spanning two or more packet conversations")
        M("MfivePcapNoMatchN", n(sm["instrument conv. matching 0 packet conv."]), msrc + "summary.csv")
        assert sm["packet conv. matching 0 instrument conv."] == 0, "text: no packet conversation is missed"
        assert sm["packet conv. matching 2+ instrument conv. (split)"] == 0, "text: none is split"
        assert sm["median start offset s (1:1)"] < 0, "text: the instrument start lies before the first packet"
        M("MfivePcapOffset", f"{-sm['median start offset s (1:1)']:.1f}",
          msrc + "summary.csv, median of first packet minus instrument start, seconds")
        tu = cv[(cv["scope"] == "TCP or UDP") & (cv["release"] != "any")]
        M("MfivePcapCoverMin", pct(tu["share"].min(), 2), msrc + "coverage.csv, lowest release coverage, TCP or UDP")
        M("MfivePcapCoverMinRelease", {"bccc2017": "BCCC-CIC-IDS2017"}.get(
            tu.loc[tu["share"].idxmin(), "release"], tu.loc[tu["share"].idxmin(), "release"]), msrc + "coverage.csv")

    # ------------------------------------------------------------ AC1 and specific agreement
    g = pd.read_csv(REV / "ac1.csv").set_index(["benchmark", "variant", "label_variant"])
    M("WtwoAcOneCic", f3(g.loc[(CIC, "all", "multiclass"), "ac1"]), src + "ac1.csv")
    M("WtwoAcOneUnsw", f3(g.loc[(UNSW, "all", "multiclass"), "ac1"]), src + "ac1.csv")
    s = pd.read_csv(REV / "specific_agreement.csv").set_index(["benchmark", "cls"])
    for bench, k, tag in ((CIC, "web_xss", "Xss"), (CIC, "web_bruteforce", "WebBf"),
                          (CIC, "dos_slowhttptest", "Slowhttp"), (CIC, "dos_slowloris", "Slowloris"),
                          (CIC, "benign", "CicBenign"), (UNSW, "backdoor", "Backdoor"),
                          (UNSW, "analysis", "Analysis"), (UNSW, "benign", "UnswBenign")):
        M(f"WtwoSpec{tag}", f3(s.loc[(bench, k), "specific_agreement"]), src + "specific_agreement.csv")
    atk = s[~s.index.get_level_values("cls").isin(["benign"]) & (s["ratings"] >= 100)]
    for bench, tag in ((CIC, "Cic"), (UNSW, "Unsw")):
        q = atk.loc[bench]
        M(f"WtwoSpecAbove{tag}", word(int((q["specific_agreement"] >= 0.95).sum())), src + "specific_agreement.csv, attack classes with 100 or more ratings, at least 0.95")
        M(f"WtwoSpecN{tag}", word(len(q)), src + "specific_agreement.csv, attack classes with 100 or more ratings")

    # ------------------------------------------------------------ M8: bootstrap over seeds and conversations
    v = pd.read_csv(REV / "seedboot_h2_verdict.csv").set_index(["benchmark", "setting"])
    e = pd.read_csv(REV / "seedboot_equivalence.csv")
    for bench, tag in ((CIC, "Cic"), (UNSW, "Unsw")):
        r = v.loc[(bench, "seeds and conversations")]
        M(f"WtwoSeedAbove{tag}", word(int(r["exporter_above"])), src + "seedboot_h2_verdict.csv")
        M(f"WtwoSeedElig{tag}", word(int(r["eligible"])), src + "seedboot_h2_verdict.csv")
        for unit, ut in (("flow", "Flow"), ("conversation", "Conv")):
            q = e[(e["benchmark"] == bench) & (e["unit"] == unit)]
            for kind, kt in (("seeds and conversations", "Seed"), ("conversations", "Conv")):
                M(f"Wtwo{kt}Eq{tag}{ut}Five", pct(q[q["bootstrap"] == kind]["equiv_0.05"].mean()),
                  src + "seedboot_equivalence.csv, per class, margin 0.05")
    reread(M, n, word)
    audit(M, n, word)
    outs.append(m6(M, write, f3, s3, n, word))
    outs.append(summary_table(M, write, word))
    return outs


def reread_dup_cases(path):
    """Case numbers of the CIC-UNSW-NB15 hand-check file whose UNSW-NB15 original holds two records
    with the same start, end and bytes (an exact duplicate line)."""
    dup, case, seen = set(), None, set()
    for line in path.read_text().splitlines():
        if line.startswith("== case"):
            case, seen = int(line.split()[2].rstrip(":")), set()
        elif " unsw_original " in line and line.strip().startswith("idx"):
            f = line.split()
            sig = (f[4], f[6], f[f.index("bytes") + 1])
            if sig in seen:
                dup.add(case)
            seen.add(sig)
    return dup


def reread(M, n, word):
    """Section 5.4: Sudipta's re-read of the 20 CIC-UNSW-NB15 hand-check cases (C2, 11 Dec 2026).
    The asserts hold the sentence that quotes these macros."""
    hc = ROOT / "04_Results" / "phase3" / "hand_check"
    r = pd.read_csv(hc / "cic_unsw_reread_sudipta.csv", dtype=str, keep_default_na=False)
    yes = {c: r[c].str.strip().str.lower() == "yes" for c in ("key_ok", "label_ok", "pairing_ok")}
    assert len(r) == 20 and (yes["key_ok"] & yes["label_ok"]).all(), "text: key and label agree in all"
    objected = set(r.loc[~yes["pairing_ok"], "case"].astype(int))
    assert objected <= reread_dup_cases(hc / "UNSW-NB15_2015-01-22_cic_unsw_cases.txt"), \
        "text: every pairing objection is a case with exact duplicate lines"
    src = "phase3/hand_check/cic_unsw_reread_sudipta.csv"
    M("HandRereadPairAgree", n(yes["pairing_ok"].sum()), src + ", pairing_ok yes")
    M("HandRereadPairOther", word(len(objected)), src + ", pairing_ok no, all on exact duplicates")


def audit(M, n, word):
    """Section 5.4: the 300-case alignment audit and Sudipta's fresh blind second review (C3, 11 Dec).
    The asserts hold the sentences that quote these macros."""
    d = REV / "alignment_audit"
    cases = pd.read_csv(d / "audit_cases.csv")
    s = pd.read_csv(d / "review_summary.csv").set_index("error")
    al, di = s.loc["key, span, boundary, label or pairing"], s.loc["initiator direction"]
    assert al["errors"] == 0 and di["errors"] == 2, "text: no alignment error, two direction errors"
    flagged = int((cases["review_tier"] == "B").sum())
    assert al["reviewed"] == flagged + al["tier_none_reviewed"], "text: all flagged cases plus a draw of the rest"
    first = pd.read_csv(d / "review_verdicts_2Dec2026.csv", dtype=str, keep_default_na=False)
    dir_err = first[first["h_overall"].str.strip() == "direction error"]
    assert (dir_err["case_id"].str.startswith("CIC-Fri") & dir_err["h_notes"].str.contains("PortScan")).all(), \
        "text: both direction errors are port scan probes on the CICIDS2017 Friday"
    second = pd.read_csv(d / "second_review_sheet_fresh.csv", dtype=str, keep_default_na=False)
    m = second.merge(first[["case_id", "h_overall"]], on="case_id")
    differ = m[m["overall"].str.strip().str.lower() != m["h_overall"].str.strip().str.lower()]
    assert list(differ["case_id"]) == ["CIC-Wed-c0041928"] and differ["overall"].iloc[0] == "span error", \
        "text: the one disagreement is the CIC original record that runs past its conversation"
    assert (al["second_reviewed"], al["second_agree"]) == (len(second), len(second) - len(differ))

    def up(x):  # an upper bound is rounded up, so it stays a bound (0.0535 printed 5.3 when rounded)
        return f"{math.ceil(round(1000 * x, 6)) / 10:.1f}"
    src = "revision/alignment_audit/"
    M("AuditCases", n(len(cases)), src + "audit_cases.csv")
    M("AuditStrata", n(cases["stratum"].nunique()), src + "audit_cases.csv, strata")
    M("AuditFlagged", n(flagged), src + "audit_cases.csv, review tier B")
    M("AuditReviewed", n(al["reviewed"]), src + "review_summary.csv")
    M("AuditDirErr", word(int(di["errors"])), src + "review_summary.csv, initiator direction")
    M("AuditUpper", up(al["upper95_weighted_error_share"]), src + "review_summary.csv, one-sided 95 percent, up")
    M("AuditDirUpper", up(di["upper95_weighted_error_share"]), src + "review_summary.csv, direction, up")
    M("AuditSecond", n(al["second_reviewed"]), src + "second_review_sheet_fresh.csv")
    M("AuditSecondAgree", n(al["second_agree"]), src + "second_review_sheet_fresh.csv, same overall verdict")


M6_ROWS = [("m6_a1", "A1", "a FIN or RST ends a flow"),
           ("m6_k1", "K1", "packets not deduplicated or reordered"),
           ("m6_k2", "K2", "idle timeout 120 s"),
           ("m6_k3", "K3", "active timeout 1800 s")]
M6_CLASSES = [("benign", "Benign"), ("dos_goldeneye", "GoldenEye"), ("dos_hulk", "Hulk"),
              ("dos_slowhttptest", "Slowhttp."), ("dos_slowloris", "Slowloris")]


def m6(M, write, f3, s3, n, word):
    """M6, the controlled re-extraction of Wednesday (m6_grid.py): macros Msix... and tab_m6.tex."""
    src = "revision/m6/"
    d = pd.read_csv(REV / "m6" / "knob_shares.csv")
    st = pd.read_csv(REV / "m6" / "map_stats.csv").set_index("arm")
    bc = pd.read_csv(REV / "m6" / "map_by_class.csv").set_index(["arm", "sched"])
    cc = pd.read_csv(ROOT / "04_Results" / "count_check.csv").set_index(["release", "day"])
    fr = pd.read_csv(REV / "f1_ranges.csv").set_index(["benchmark", "unit", "cls"])

    # the anchors: A0 and A1 hold the published Wednesday flows of nTE and TE
    for arm, rel in (("m6_a0", "nfs2023_nte"), ("m6_a1", "nfs2023_te")):
        assert st.loc[arm, "records"] == cc.loc[(rel, "Wed"), "expected_flows"], arm
    assert st.loc["m6_a0", "conv_same_count_as_nte"] == 1.0
    M("MsixAzeroFlows", n(st.loc["m6_a0", "records"]), src + "map_stats.csv, equals count_check.csv")
    M("MsixAoneFlows", n(st.loc["m6_a1", "records"]), src + "map_stats.csv, equals count_check.csv")
    cases = sum(p.read_text().count("\ncase ") for p in (REV / "m6" / "hand_check").glob("*.txt"))
    M("MsixHandCases", str(cases), src + "hand_check/*.txt, cases")
    M("MsixKtwoEmpty", n(st.loc["m6_k2", "conv_without_record"]), src + "map_stats.csv")
    M("MsixHulkAzero", n(bc.loc[("m6_a0", "dos_hulk"), "records"]), src + "map_by_class.csv")
    M("MsixHulkKtwo", n(bc.loc[("m6_k2", "dos_hulk"), "records"]), src + "map_by_class.csv")
    # referee item 3: how many of A0's conversations each run represents (scores only those)
    cv = bc["conversations"].unstack("sched")[[c for c, _ in M6_CLASSES]]
    cov = cv / cv.loc["m6_a0"]
    other = cov.drop("m6_a0").stack().drop(("m6_k2", "dos_hulk"))
    M("MsixHulkConvAzero", n(cv.loc["m6_a0", "dos_hulk"]), src + "map_by_class.csv, conversations")
    M("MsixHulkConvKtwo", n(cv.loc["m6_k2", "dos_hulk"]), src + "map_by_class.csv, conversations")
    M("MsixHulkCovKtwo", f"{100 * cov.loc['m6_k2', 'dos_hulk']:.1f}", src + "map_by_class.csv, K2 over A0, percent")
    M("MsixCovMinOther", f"{int(1000 * other.min()) / 10:.1f}",
      src + "map_by_class.csv, lowest coverage of any other run and class, percent, rounded down")

    # the null pair: the published nTE records and A0 give the same F1 in every cell
    null = d[d["knob"] == "null pair"]
    assert (null["delta_f1"].abs() < 1e-12).all() and (null["setting_share"].abs() < 1e-12).all()

    own = d[(d["population"] == "own") & (d["knob"] != "null pair")].set_index(["run", "unit", "cls"])
    fin = lambda u, c, col: own.loc[("m6_a1", u, c), col]  # noqa: E731
    M("MsixGoldBase", f3(fin("flow", "dos_goldeneye", "f1_base")), src + "knob_shares.csv, A0, flow")
    M("MsixGoldFin", f3(fin("flow", "dos_goldeneye", "f1_run")), src + "knob_shares.csv, A1, flow")
    M("MsixBenignBase", f3(fin("flow", "benign", "f1_base")), src + "knob_shares.csv, A0, flow")
    M("MsixBenignFin", f3(fin("flow", "benign", "f1_run")), src + "knob_shares.csv, A1, flow")
    M("MsixHulkConvBase", f3(fin("conversation", "dos_hulk", "f1_base")), src + "knob_shares.csv, A0")
    M("MsixHulkConvFin", f3(fin("conversation", "dos_hulk", "f1_run")), src + "knob_shares.csv, A1")
    M("MsixBaseMin", f3(min(fin("flow", c, "f1_base") for c, _ in M6_CLASSES)),
      src + "knob_shares.csv, A0, flow, lowest class")
    slow = [fin(u, c, "delta_f1") for u in ("flow", "conversation")
            for c in ("dos_slowhttptest", "dos_slowloris")]
    M("MsixFinSlowMax", f3(max(abs(x) for x in slow)), src + "knob_shares.csv, A1, slow DoS, both units")
    M("MsixGoldRelRange", f3(fr.loc[(CIC, "flow", "dos_goldeneye"), "arm_range"]),
      "revision/f1_ranges.csv, flow, release means")

    # the other three settings, every population and unit
    k = d[d["run"].isin(["m6_k1", "m6_k2", "m6_k3"])]
    top = k.loc[k["delta_f1"].abs().idxmax()]
    assert (top["run"], top["cls"], top["unit"]) == ("m6_k2", "dos_slowhttptest", "flow"), \
        "text names idle 120 s, DoS Slowhttptest, flow unit as the largest change"
    M("MsixOtherMax", f3(abs(top["delta_f1"])), src + "knob_shares.csv, K1 to K3, largest |change|")
    M("MsixOtherMaxConv", f3(k.loc[k["unit"] == "conversation", "delta_f1"].abs().max()),
      src + "knob_shares.csv, K1 to K3, conversation unit, largest |change|")
    assert f3(k.loc[k["population"] == "common", "delta_f1"].abs().max()) == f3(abs(top["delta_f1"])), \
        "abstract: the bound MsixOtherMax holds on the conversations both runs represent"
    h = own.loc[("m6_k2", "flow", "dos_hulk")]
    M("MsixHulkIdleShare", f3(h["setting_share"]), src + "knob_shares.csv, K2, flow, own")
    M("MsixHulkIdleDelta", f3(abs(h["delta_f1"])), src + "knob_shares.csv, K2, flow, own")
    kf = k[(k["unit"] == "flow") & (k["population"] == "own")]
    M("MsixOtherAbove", word(int((kf["verdict"] == "setting above model").sum())),
      src + "knob_shares.csv, K1 to K3, flow, own: setting share above model share")
    M("MsixOtherPairs", word(len(kf)), src + "knob_shares.csv, K1 to K3 times classes")
    M("MsixMinTest", n(d.loc[d["knob"] != "null pair", "min_test_conversations"].min()),
      src + "knob_shares.csv, fewest test conversations of a class in a cell")

    # table: A0's F1, then each run's change, own population, mean over models and seeds
    def row(label, vals):
        return label + " & " + " & ".join(vals) + r" \\" + "\n"
    head = " & ".join(c for _, c in M6_CLASSES)
    body = [row("A0, F1", [f3(own.loc[("m6_a1", u, c), "f1_base"])
                                      for u in ("flow", "conversation") for c, _ in M6_CLASSES]),
            r"\midrule" + "\n"]
    for run, tag, label in M6_ROWS:
        body.append(row(tag, [s3(own.loc[(run, u, c), "delta_f1"])
                                   for u in ("flow", "conversation") for c, _ in M6_CLASSES]))
    com = d[(d["population"] == "common") & (d["knob"] != "null pair")].set_index(["run", "unit", "cls"])
    body.append(row("K2, shared", [s3(com.loc[("m6_k2", u, c), "delta_f1"])
                                   for u in ("flow", "conversation") for c, _ in M6_CLASSES]))
    tex = (r"""\begin{table*}[t]
\caption{Controlled re-extraction of the \cicids{} Wednesday capture with NFStream. Each run changes
one setting of A0, the run that reproduces NFS-2023-nTE: """ + "; ".join(f"{tag}, {label}" for _, tag, label in M6_ROWS) + r""". First row: F1 of
A0; other rows: F1 of the run minus F1 of A0. Grouped split, mean over three models and five seeds. Rows A1 to K3 score
each run's own conversations. Every run represents at least \MsixCovMinOther{} percent of A0's conversations in each
class, except K2 for DoS Hulk, \MsixHulkCovKtwo{} percent; row K2, shared, scores only the conversations both K2 and A0
represent}\label{tab:m6}
\footnotesize
\setlength{\tabcolsep}{1.5pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrrr@{}}
\toprule
 & \multicolumn{5}{c}{Flow unit} & \multicolumn{5}{c}{Conversation unit} \\
\cmidrule(lr){2-6}\cmidrule(lr){7-11}
Run & """ + head + " & " + head + r""" \\
\midrule
""" + "".join(body) + r"""\bottomrule
\end{tabular*}
\end{table*}
""")
    return write("tab_m6.tex", tex, "04_Results/revision/m6/knob_shares.csv (m6_grid.py shares)")


def summary_table(M, write, word):
    """Supervisor feedback, suggested addition 1: one row per RQ with the finding, the evidence and
    the checks. Every number is the value of a macro the text already quotes (read from the macro
    store, counts as digits), so the table and the prose cannot disagree. Cells for week 3 results
    appear once their macros exist."""
    val = {r["macro"]: r["value"] for r in M.rows}
    digit = {word(k): str(k) for k in range(14)}

    def v(name):
        return digit.get(val[name], val[name])

    def of(a, b):
        return f"{v(a)} of {v(b)}"
    rq1_checks = (f"Gwet's AC1 beside alpha: {v('WtwoAcOneCic')} (\\cicids{{}}), {v('WtwoAcOneUnsw')} "
                  f"(UNSW-NB15). The three releases that count bytes alike match exactly on at least "
                  f"{v('WtwoByteFamilyMin')} percent of conversations")
    if "WthreePktFamilyMin" in val:
        rq1_checks += f", and on packets on at least {v('WthreePktFamilyMin')} percent"
    rq2_checks = (f"Holds with seeds resampled ({of('WtwoSeedAboveCic', 'WtwoSeedEligCic')}), without "
                  f"TCP window and header fields ({of('WthreeShortAboveCic', 'WthreeShortEligCic')}), "
                  f"on {v('WthreeHarmFeatures')} shared features ({of('WthreeHarmAboveCic', 'WthreeHarmEligCic')}) "
                  f"and, on UNSW-NB15, with attack episodes held out ({of('WthreeEpiAboveUnsw', 'WthreeEpiEligUnsw')})")
    if "WthreeFullAboveCic" in val:
        rq2_checks += (f"; on the full data, seed 0: {of('WthreeFullAboveCic', 'WthreeFullEligCic')} and "
                       f"{of('WthreeFullAboveUnsw', 'WthreeFullEligUnsw')}")
    rq2_checks += (f". Fails under payload-aware labels ({of('RevPayAbove', 'RevPayElig')}) and when each "
                   f"conversation is one training row ({of('WthreeConvAboveCic', 'WthreeConvEligCic')}; "
                   f"Table~\\ref{{tab:rev-robust}})")
    rows = [
        ("RQ1\\newline agreement",
         "Releases agree on which conversations occurred, not on how they cut them into flows",
         f"Jaccard index over conversations {v('RQoneConvJaccardMin')} to {v('RQoneConvJaccardMax')}, "
         f"over flows {v('RQoneFlowJaccardMin')} to {v('RQoneFlowJaccardMax')} on \\cicids{{}}; leakage "
         f"of the default split differs by a factor of more than {v('RQoneLeakFactor')} "
         f"(Tables~\\ref{{tab:rq1-agreement}} and \\ref{{tab:rq1-fpc}})",
         rq1_checks),
        ("RQ2\\newline population or detector",
         "The release explains more of the variance in per-class F1 than the model for most small "
         "classes (H2); scoring every release on the same conversations barely changes this",
         f"The release leads for {of('RQtwoExporterAboveCic', 'RQtwoEligibleCic')} eligible classes on \\cicids{{}} "
         f"and {of('RQtwoExporterAboveUnsw', 'RQtwoEligibleUnsw')} on UNSW-NB15, "
         f"{of('RQtwoUnswWithoutCicLeadN', 'RQtwoEligibleUnsw')} without CIC-UNSW-NB15, added after the protocol; "
         f"on the releases the protocol named H2 is {v('RQtwoOverallProtocol')} "
         f"(Table~\\ref{{S-tab:rq2-shares}}, Fig.~\\ref{{fig:h2}})",
         rq2_checks),
        ("RQ3\\newline mechanism",
         "One expiry rule lowers flow-level scores through a trailing record without attack payload "
         "that the schedule labels as attack",
         f"Bot flow F1 {v('RQthreeFlowBotNte')} in NFS-2023-nTE, {v('RQthreeFlowBotTe')} in "
         f"NFS-2023-TE (Table~\\ref{{tab:rq3}})",
         f"The drop disappears under payload-aware or the releases' own labels; per conversation the "
         f"affected classes return to within {v('RQthreeConvGapMaxOther')} F1 except DoS Hulk. Re-extracted "
         f"by us for one day, the rule repeats the drop, and capture preparation and the idle and active "
         f"timeouts change F1 by at most {v('MsixOtherMax')} (Table~\\ref{{tab:m6}}). One benchmark"),
        ("RQ4\\newline remedy",
         "Scoring each conversation once removes most of the release share but does not make F1 "
         "invariant; whether it makes model rankings more consistent is undecided",
         f"The release share falls for {of('RQfourShareFallsCic', 'RQfourShareOfCic')} \\cicids{{}} "
         f"classes; H4 undecided (Table~\\ref{{tab:rq4-h4}})",
         f"H4 changes under {of('RQfourSensChangedHfour', 'RQfourSensVariants')} sensitivity variants "
         f"(Table~\\ref{{tab:rq4-sens}}). The \\cicids{{}} residual has one traced cause; the UNSW-NB15 "
         f"residual, mostly CIC-UNSW-NB15, is not explained"),
        ("RQ5\\newline consequence",
         "Most decided published contrasts survive scoring on the same conversations, often much "
         "smaller; fewer than half keep half their published size",
         f"{of('RQfiveSurvive', 'RevFiveDecided')} survive and {v('RQfiveReverse')} reverse "
         f"(Table~\\ref{{tab:rq5}}, Fig.~\\ref{{fig:rq5}})",
         f"Under rules added after review, {of('WtwoSurvive', 'WtwoDecided')} survive, against "
         f"{v('RefFivePreSame')} of the same under the pre-registered rules "
         f"(Table~\\ref{{tab:rq5-posthoc}}); full-prevalence weights change {v('WthreeHtChanged')} "
         f"verdict; {v('RevFiveReverseProxy')} of the reversals rest on a proxy release"),
    ]
    body = ("\\begin{table*}[t]\n\\caption{Summary of the findings. Counts of classes are eligible small "
            "classes for which the release share lies above the model share; settings and intervals "
            "are in the tables cited}\\label{tab:summary}\n\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n"
            "\\begin{tabularx}{\\textwidth}{@{}>{\\raggedright\\arraybackslash}p{1.75cm}"
            ">{\\hsize=0.8\\hsize}L>{\\hsize=0.85\\hsize}L>{\\hsize=1.35\\hsize}L@{}}\n"
            "\\toprule\nQuestion & Finding & Evidence & Checks and limits \\\\\n\\midrule\n"
            + "\\addlinespace\n".join(" & ".join(r) + " \\\\\n" for r in rows)
            + "\\bottomrule\n\\end{tabularx}\n\\end{table*}\n")
    return write("tab_summary.tex", body, "the macros of numbers.tex (make_numbers.py, review_numbers.py, "
                 "revision_numbers.py)")
