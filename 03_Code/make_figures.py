"""
Step 9.5: every figure of the paper, from the frozen result files, in one run.

Run from the workspace root, after make_numbers.py:
    .venv/bin/python 03_Code/make_figures.py

Writes to 05_Paper/figures/ (one point per figure, plan step 9.5), PDF and an EPS twin in eps/,
in the style of figstyle.py (Springer artwork guidelines):
    fig1_flows_per_conversation.pdf  RQ1  how many records each release writes for one conversation
                                          (and the two supplementary versions; fig_flows_per_conv.py)
    fig_agreement.pdf                RQ1  conversation and flow Jaccard for every pair of releases
    fig_rq1_ratio.pdf                RQ1  count ratio across releases and Jaccard range, flows
                                          beside conversations, per benchmark and class group
    fig_fpc_heatmap.pdf              RQ1  mean records per conversation by class and release
    fig2_leakage.pdf                 RQ1  the leakage of the random flow split follows the records
                                          per conversation, as Eq. leak predicts
    fig3_exporter_vs_model.pdf       RQ2  exporter share minus model share per small class, at the
                                          flow unit (H2) and the conversation unit (RQ4)
    fig4_rq3_te_vs_nte.pdf           RQ3  the expiry rule lowers flow F1, not conversation F1
                                          (except DoS Hulk)
    fig5_rq3_leak_vs_inflation.pdf   RQ3  leakage rises with the rule, inflation does not
    fig6_rq5_claims.pdf              RQ5  each examinable published gap: as published, rebuilt per
                                          flow and per conversation on the same conversations
    fig_rq4_settings.pdf             RQ4  H4 and the five conclusions under every sensitivity setting
    fig_same_packets.pdf, fig_split.pdf, fig_conv_key.pdf, fig_instrument.pdf
                                          drawings without measured values (fig_schematics.py)
Tables are not drawn here: make_numbers.py writes them. Every value plotted is read from a
04_Results file named below; nothing is typed. The PDFs carry no timestamp, so a rerun on the
same inputs is byte identical.
"""
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as S  # noqa: E402  (sets the style: Springer artwork guidelines)
import fig_flows_per_conv as F1  # noqa: E402
import fig_schematics  # noqa: E402
import instrument as I  # noqa: E402
import make_numbers as N  # noqa: E402  (VARIANT_NAME, the setting names of the RQ4 tables)
from manifest import write_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "04_Results"
FIG = ROOT / "05_Paper" / "figures"
CLASS_NAME, ARM_NAME = F1.CLASS_NAME, F1.ARM_NAME
CIC, UNSW = "CICIDS2017", "UNSW-NB15"

BLUE, ORANGE = S.BLUE, S.ORANGE
INK, MUTED, GRID = S.INK, S.MUTED, S.GRID
# heatmap scale: Blues up to the shade where INK lettering still has 4.5:1 contrast (Springer
# accessibility rule); no white lettering, since mid blues fail it with either colour
HEAT = ListedColormap(plt.get_cmap("Blues")(np.linspace(0, 0.64, 256)))
WIDTH = S.TEXT  # full width of the JNSM page; fig2 and fig5 are narrow (S.COLUMN)


def style(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    getattr(ax, f"{grid_axis}axis").grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def save(fig, name):
    return S.save(fig, FIG / name)


def text_width_in(fig, texts, size, **kw):
    """Width of the widest of texts at size pt, in inches, as fig would draw it."""
    r = fig.canvas.get_renderer()
    drawn = [fig.text(0, 0, t, fontsize=size, **kw) for t in texts]
    w = max(t.get_window_extent(r).width for t in drawn) / fig.dpi
    for t in drawn:
        t.remove()
    return w


# ---------------------------------------------------------------------------
# RQ1: conversation and flow Jaccard index for every pair of releases

def pair_matrix(m, arms, col):
    """Symmetric matrix of col over the arm pairs of m (one row per unordered pair); diagonal NaN."""
    k = {a: i for i, a in enumerate(arms)}
    out = np.full((len(arms), len(arms)), np.nan)
    for _, r in m.iterrows():
        i, j = k[r["arm_a"]], k[r["arm_b"]]
        assert np.isnan(out[i, j]), f"pair {r['arm_a']}, {r['arm_b']} appears twice"
        out[i, j] = out[j, i] = r[col]
    assert np.isnan(out).sum() == len(arms), "a pair of arms is missing"
    return out


def fig_agreement():
    src = R / "phase4" / "agreement_matrix.csv"
    m = pd.read_csv(src)
    # the "All scored" rows of fig_rq1_ratio: releases as published, scored days pooled
    m = m[(m["variant"] == "all") & (m["day"] == "ALL") & (m["class"] == "ALL")]
    lo, cmap = 0.4, HEAT
    norm = plt.Normalize(lo, 1.0)
    ca, ua = F1.CIC_ARMS, F1.UNSW_ARMS
    # geometry, inches. Rows carry name and number, columns the number only; (b) is small, so
    # its names go in a key under it, beside the colour scale
    W, cell, top, num_h, gap, line = WIDTH, 0.33, 0.28, 0.2, 0.15, 0.15
    H = top + cell * len(ca) + num_h + 0.05
    fig = plt.figure(figsize=(W, H))
    ylab = [f"{ARM_NAME[a]}  {i + 1}" for i, a in enumerate(ca)]
    left = text_width_in(fig, ylab, S.SMALL) + 0.12
    xb = left + cell * len(ca) + gap                      # left edge of (b) with its row numbers
    num_w = text_width_in(fig, [str(len(ua))], S.SMALL) + 0.08
    key = [f"{i + 1}  {ARM_NAME[a]}" for i, a in enumerate(ua)]
    assert xb + max(num_w + cell * len(ua), text_width_in(fig, key, S.SMALL)) <= W - 0.03, \
        "fig_agreement does not fit its width"
    y0 = H - top
    ax_a = fig.add_axes((left / W, (y0 - cell * len(ca)) / H, cell * len(ca) / W, cell * len(ca) / H))
    ax_b = fig.add_axes(((xb + num_w) / W, (y0 - cell * len(ua)) / H, cell * len(ua) / W,
                         cell * len(ua) / H))
    panels = ((ax_a, CIC, ca, ylab), (ax_b, UNSW, ua, [str(i + 1) for i in range(len(ua))]))
    for k, (ax, b, arms, ylabels) in enumerate(panels):
        mb = m[m["benchmark"] == b]
        conv, flow = pair_matrix(mb, arms, "conv_jaccard"), pair_matrix(mb, arms, "flow_jaccard")
        upper = np.triu(np.ones_like(conv, dtype=bool), 1)
        z = np.where(upper, conv, flow)  # one matrix: conversations above, flows below
        assert np.nanmin(z) >= lo, "a Jaccard index falls below the colour scale"
        im = ax.imshow(z, cmap=cmap, norm=norm)
        for i in range(len(arms)):
            for j in range(len(arms)):
                if i == j:
                    continue
                v = z[i, j]
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=S.SMALL, color=INK)
        ax.set_xticks(range(len(arms)))
        ax.set_yticks(range(len(arms)))
        ax.set_xticklabels([str(i + 1) for i in range(len(arms))], fontsize=S.SMALL)
        ax.set_yticklabels(ylabels, fontsize=S.SMALL)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        # white cell borders, and the diagonal as a thin grey line between the two halves
        ax.set_xticks(np.arange(len(arms) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(arms) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=1.0)
        ax.tick_params(which="minor", length=0)
        ax.plot([-0.5, len(arms) - 0.5], [-0.5, len(arms) - 0.5], color=MUTED, lw=0.6)
        S.panel_label(ax, k, b)
    ky = y0 - cell * len(ua) - num_h - 0.08
    for i, text in enumerate(key):
        fig.text(xb / W, (ky - i * line) / H, text, ha="left", va="top", fontsize=S.SMALL, color=INK)
    cy = ky - len(ua) * line - 0.32
    assert cy >= 0.2, "no room for the colour scale under the key"
    cax = fig.add_axes((xb / W, cy / H, (W - xb - 0.12) / W, 0.08 / H))
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0.4, 0.6, 0.8, 1.0])
    cb.ax.set_title("Jaccard index", fontsize=S.SMALL, color=INK, pad=3, loc="left")
    cb.ax.tick_params(labelsize=S.SMALL, width=0.6, color=MUTED)
    cb.outline.set_linewidth(0.6)
    cb.outline.set_edgecolor(MUTED)
    return save(fig, "fig_agreement.pdf"), [src]


# ---------------------------------------------------------------------------
# RQ1: conversations agree, flows do not, per benchmark and class group (in place of a table)

RQ1_BLOCKS = ((CIC, F1.CIC_ARMS, "all", CIC),
              (UNSW, F1.UNSW_ARMS, "all", "UNSW-NB15, as released"),
              (UNSW, F1.UNSW_ARMS, "unsw_dups_dropped", "UNSW-NB15, deduplicated"))
RQ1_CLASSES = (("ALL", "All scored"), ("benign", "Benign"), ("ATTACK", "Attack"))


def rq1_ratio_rows(m, f):
    """Rows of the RQ1 figure: a header row per block of RQ1_BLOCKS, then one row per class
    group with the largest over the smallest count across the block's arms (flows and
    conversations, each arm's own population, scored days pooled) and the range of the two
    Jaccard indices over every pair of arms. m: phase4/agreement_matrix.csv, f: flows_per_conv.csv."""
    rows = []
    for bench, arms, var, name in RQ1_BLOCKS:
        rows.append({"label": name, "header": True})
        for cls, lab in RQ1_CLASSES:
            mm = m[(m["variant"] == var) & (m["benchmark"] == bench) & (m["day"] == "ALL")
                   & (m["class"] == cls)]
            assert len(mm) == len(arms) * (len(arms) - 1) // 2, \
                f"{name}, {lab}: {len(mm)} arm pairs in agreement_matrix.csv"
            ff = f[(f["variant"] == var) & (f["benchmark"] == bench) & (f["day"] == "ALL")
                   & (f["class"] == cls) & (f["population"] == "own")].set_index("arm")
            fl, cv = ff.loc[arms, "flows"], ff.loc[arms, "conversations"]
            rows.append({"label": lab, "header": False,
                         "flow_ratio": fl.max() / fl.min(), "conv_ratio": cv.max() / cv.min(),
                         "conv_j": (mm["conv_jaccard"].min(), mm["conv_jaccard"].max()),
                         "flow_j": (mm["flow_jaccard"].min(), mm["flow_jaccard"].max())})
    return rows


def fig_rq1_ratio():
    src_m, src_f = R / "phase4" / "agreement_matrix.csv", R / "phase4" / "flows_per_conv.csv"
    rows = rq1_ratio_rows(pd.read_csv(src_m), pd.read_csv(src_f))
    n = len(rows)
    fig, (ax, axj) = plt.subplots(1, 2, figsize=(WIDTH, 0.19 * n + 1.0), sharey=True,
                                  gridspec_kw={"width_ratios": [1.0, 1.0]})
    flow = dict(marker="o", ms=4, color=BLUE, mfc=BLUE, mec=BLUE, mew=0.8, ls="none", zorder=3)
    conv = dict(marker="s", ms=3.6, color=ORANGE, mfc="white", mec=ORANGE, mew=0.9, ls="none",
                zorder=4)
    for a in (ax, axj):
        style(a)
    for y, r in enumerate(rows):
        if r["header"]:
            continue
        ax.plot([r["conv_ratio"], r["flow_ratio"]], [y, y], color=GRID, lw=1.0, zorder=2)
        ax.plot(r["flow_ratio"], y, **flow)
        ax.plot(r["conv_ratio"], y, **conv)
        ax.text(r["flow_ratio"] * 1.07, y, f"{r['flow_ratio']:.2f}", ha="left", va="center",
                fontsize=S.SMALL, color=INK)
        for key, style_kw, dy in (("conv_j", conv, -0.17), ("flow_j", flow, 0.17)):
            lo, hi = r[key]
            axj.plot([lo, hi], [y + dy] * 2, color=style_kw["mec"], lw=1.0, zorder=2)
            axj.plot([lo, hi], [y + dy] * 2, **style_kw)
    hi_ratio = max(r["flow_ratio"] for r in rows if not r["header"])
    ax.set_xscale("log")
    ax.set_xlim(0.95, hi_ratio * 1.45)  # room for the printed value of the largest ratio
    ax.set_xticks([1, 1.5, 2, 3])
    ax.set_xticklabels(["1", "1.5", "2", "3"])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("Largest / smallest count")
    S.panel_label(ax, 0, "Count ratio")
    lo_j = min(min(r["flow_j"][0], r["conv_j"][0]) for r in rows if not r["header"])
    assert lo_j >= 0.0
    axj.set_xlim(0, 1.03)
    axj.set_xticks([0, 0.25, 0.5, 0.75, 1])
    axj.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    axj.set_xlabel("Jaccard index")
    S.panel_label(axj, 1, "Pairwise agreement")
    ax.set_yticks(range(n))
    ax.set_yticklabels(["" if r["header"] else r["label"] for r in rows], fontsize=S.SMALL)
    # block names run across their empty row, so the label column only fits the class names
    across = blended_transform_factory(fig.transFigure, ax.transData)
    for y, r in enumerate(rows):
        if r["header"]:
            ax.text(0.01, y, r["label"], transform=across, ha="left", va="center",
                    fontsize=S.SMALL, fontweight="bold", color=INK, zorder=5, clip_on=False,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax.tick_params(axis="y", length=0)
    axj.tick_params(axis="y", length=0)
    ax.set_ylim(n - 0.5, -0.5)
    handles = [plt.Line2D([], [], **flow), plt.Line2D([], [], **conv)]
    fig.legend(handles, ["Flows", "Conversations"], loc="lower center", ncol=2,
               fontsize=S.SIZE, handletextpad=0.3, columnspacing=1.5, borderaxespad=0.1)
    # margins from the widest row label, as in fig_rq4_settings
    w_in, h_in = fig.get_size_inches()
    fig.canvas.draw()
    label_in = max(lab.get_window_extent().width for lab in ax.get_yticklabels()) / fig.dpi
    fig.subplots_adjust(left=(label_in + 0.14) / w_in, right=0.98, top=1 - 0.28 / h_in,
                        bottom=0.72 / h_in, wspace=0.08)
    return save(fig, "fig_rq1_ratio.pdf"), [src_m, src_f]


# ---------------------------------------------------------------------------
# RQ1: mean records per conversation by class and release, CICIDS2017 (in place of a table)

FPC_CAP = 2.5         # top of the colour scale; larger means print in the darkest shade


def fpc_rows(f):
    """Rows of the heatmap from phase4/flows_per_conv.csv: CICIDS2017, all days pooled,
    conversations present in every arm. Benign, the attack classes by name, a blank separator,
    the macro mean over attack classes and that mean without Heartbleed (one conversation), the
    rule of the detection macro-F1. Returns (row labels, matrix with NaN in the separator)."""
    ff = f[(f["variant"] == "all") & (f["day"] == "ALL") & (f["population"] == "common")
           & (f["benchmark"] == CIC)]
    piv = ff.pivot(index="class", columns="arm", values="fpc")[F1.CIC_ARMS]
    assert ff.groupby("class")["conversations"].nunique().max() == 1, \
        "the common population differs between arms"
    conv = ff.groupby("class")["conversations"].first()
    attacks = sorted((c for c in piv.index if c in CLASS_NAME and c != "benign"),
                     key=lambda c: CLASS_NAME[c].lower())
    without_hb = piv.loc[[c for c in attacks if c != "heartbleed"]].mean()
    labels = [f"{CLASS_NAME[c]} ({int(conv[c]):,})" for c in ["benign"] + attacks]
    labels += ["", "Macro mean, attacks", "Macro mean, without Heartbleed"]
    rows = [piv.loc[c].to_numpy() for c in ["benign"] + attacks]
    rows += [np.full(len(F1.CIC_ARMS), np.nan), piv.loc["MACRO_ATTACK"].to_numpy(),
             without_hb.to_numpy()]
    return labels, np.vstack(rows)


def fig_fpc_heatmap():
    src = R / "phase4" / "flows_per_conv.csv"
    labels, z = fpc_rows(pd.read_csv(src))
    arms = F1.CIC_ARMS
    assert np.nanmin(z) >= 1.0, "a mean below one record per conversation"
    # geometry, inches: row labels as wide as the widest, the grid, the colour scale under it
    W, ch, top, scale_h, right = WIDTH, 0.19, 0.6, 0.45, 0.15
    H = top + ch * len(labels) + scale_h
    fig = plt.figure(figsize=(W, H))
    left = text_width_in(fig, labels, S.SMALL) + 0.12  # PDF text runs a little wider than Agg's
    cw = (W - left - right) / len(arms)
    assert cw >= 0.36, f"heatmap cells {cw:.2f} in wide, too narrow for a value at {S.SMALL} pt"
    ax = fig.add_axes((left / W, scale_h / H, cw * len(arms) / W, ch * len(labels) / H))
    cmap = HEAT.copy()
    cmap.set_bad("white")
    norm = plt.Normalize(1.0, FPC_CAP, clip=True)
    im = ax.imshow(np.ma.masked_invalid(z), cmap=cmap, norm=norm, aspect="auto")
    for i, j in zip(*np.where(~np.isnan(z))):
        ax.text(j, i, f"{z[i, j]:.2f}", ha="center", va="center", fontsize=S.SMALL, color=INK)
    ax.set_xticks(range(len(arms)))
    ax.xaxis.tick_top()
    ax.set_xticklabels([ARM_NAME[a] for a in arms], rotation=40, ha="left", rotation_mode="anchor",
                       fontsize=S.SMALL)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=S.SMALL)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(len(arms) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(labels) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    cax = fig.add_axes((left / W, 0.2 / H, cw * len(arms) / W, 0.09 / H))
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[1.0, 1.5, 2.0, FPC_CAP])
    cb.ax.set_xticklabels(["1.0", "1.5", "2.0", rf"$\geq${FPC_CAP}"])
    cax.text(-0.1 / (cw * len(arms)), 0.5, "Records per conversation", transform=cax.transAxes,
             ha="right", va="center", fontsize=S.SMALL, color=INK)
    cb.ax.tick_params(labelsize=S.SMALL, width=0.6, color=MUTED)
    cb.outline.set_linewidth(0.6)
    cb.outline.set_edgecolor(MUTED)
    return save(fig, "fig_fpc_heatmap.pdf"), [src]


# ---------------------------------------------------------------------------
# Figure 2 (RQ1): leakage of the random flow split against records per conversation

def leak_of_n(n, q):
    """Eq. leak: share of test conversations with a record in training, n records each."""
    return (1 - q ** n - (1 - q) ** n) / (1 - (1 - q) ** n)


def fig2():
    src_l, src_f = R / "phase3" / "all_leakage.csv", R / "phase4" / "flows_per_conv.csv"
    lk = pd.read_csv(src_l)
    lk = lk[(lk["split"] == "random_flow") & (lk["sched"] != "excluded")]
    obs = lk.groupby(["benchmark", "arm", "sched"])[["leaky_conversations", "test_conversations"]].sum()
    obs = (obs["leaky_conversations"] / obs["test_conversations"]).rename("leak")
    # the leakage was measured on the releases as published, so the records per conversation are
    # taken on the same records (variant "all", duplicate lines of UNSW-NB15 kept)
    f = pd.read_csv(src_f)
    f = f[(f["variant"] == "all") & (f["day"] == "ALL") & (f["population"] == "own")]
    f = f.rename(columns={"class": "sched"}).set_index(["benchmark", "arm", "sched"])["fpc"]
    d = pd.concat([obs, f], axis=1, join="inner").reset_index()
    assert len(d) == len(obs), "every measured leakage needs its records per conversation"
    q = I.TEST_FRACTION
    fig, ax = plt.subplots(figsize=(S.COLUMN, 2.7))
    style(ax, "y")
    n = np.arange(1, 61)
    ax.plot(n, leak_of_n(n, q), color=MUTED, lw=1.0, ls="--", zorder=1)
    ax.text(40, leak_of_n(40, q) - 0.06, f"$\\lambda(n)$ if every conversation\nhas n records, q = {q:.1f}",
            ha="center", va="top", fontsize=S.SMALL, color=MUTED)
    for bench, col, mk in ((CIC, BLUE, "o"), (UNSW, ORANGE, "s")):
        x = d[d["benchmark"] == bench]
        ax.scatter(x["fpc"], x["leak"], s=16, color=col, marker=mk, edgecolor="white",
                   linewidth=0.6, zorder=3, label=bench)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 3, 5, 10, 20, 50])
    ax.set_xticklabels(["1", "2", "3", "5", "10", "20", "50"])
    ax.set_xlim(0.9, 70)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Records per conversation, mean (log scale)")
    ax.set_ylabel("Leakage, random flow split")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.45), fontsize=S.SMALL, handletextpad=0.3)
    fig.tight_layout()
    return save(fig, "fig2_leakage.pdf"), [src_l, src_f]


# ---------------------------------------------------------------------------
# Figure 3 (RQ2, RQ4): exporter share minus model share per small class

def fig3():
    src = R / "phase5" / "h2_judgement.csv"
    h = pd.read_csv(src)
    h = h[(h["split"] == "grouped") & (h["population"] == "own") & h["eligible"]]
    benches = [CIC, UNSW]
    rows = {b: h[(h["benchmark"] == b) & (h["unit"] == "flow")].sort_values("arm_minus_model")["cls"].tolist()
            for b in benches}
    # geometry, inches, from the measured class names: each panel's labels sit to its left
    W, H, gap, right, top, bottom = WIDTH, 2.9, 0.12, 0.08, 0.62, 0.5
    fig = plt.figure(figsize=(W, H))
    lab = [text_width_in(fig, [CLASS_NAME[c] for c in rows[b]], S.SIZE) + 0.1 for b in benches]
    pw = (W - sum(lab) - 2 * gap - right) / 2
    assert pw >= 1.2, f"fig3 panels {pw:.2f} in wide"
    x0 = (lab[0] + gap, lab[0] + gap + pw + lab[1] + gap)
    axes = [fig.add_axes((x / W, bottom / H, pw / W, (H - top - bottom) / H)) for x in x0]
    for k, (ax, b) in enumerate(zip(axes, benches)):
        style(ax)
        ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
        for unit, col, mk, off, label in (("flow", BLUE, "o", 0.15, "Flow unit (H2, primary setting)"),
                                          ("conversation", ORANGE, "s", -0.15, "Conversation unit (RQ4)")):
            d = h[(h["benchmark"] == b) & (h["unit"] == unit)].set_index("cls").loc[rows[b]]
            y = np.arange(len(rows[b])) + off
            ax.errorbar(d["arm_minus_model"], y, xerr=[d["arm_minus_model"] - d["lo"],
                        d["hi"] - d["arm_minus_model"]], fmt=mk, ms=4, color=col, ecolor=col,
                        elinewidth=1.0, capsize=0, mec="white", mew=0.5, label=label, zorder=3)
        ax.set_yticks(range(len(rows[b])))
        ax.set_yticklabels([CLASS_NAME[c] for c in rows[b]], color=INK)
        top_row = len(rows[b]) - 0.4
        ax.set_ylim(-0.6, top_row + 0.95)
        ax.set_xlim(-1.05, 1.05)
        S.panel_label(ax, k, b)
        # two lines each, so the two notes do not meet at zero in a narrow panel
        ax.text(1.0, top_row + 0.1, "release\nleads", ha="right", va="bottom", fontsize=S.SMALL,
                color=MUTED, linespacing=1.0)
        ax.text(-1.0, top_row + 0.1, "model\nleads", ha="left", va="bottom", fontsize=S.SMALL,
                color=MUTED, linespacing=1.0)
    fig.text((x0[0] + x0[1] + pw) / 2 / W, 0.04 / H, "Release share minus model share",
             ha="center", va="bottom", fontsize=S.SIZE, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               handletextpad=0.3, columnspacing=1.2)
    return save(fig, "fig3_exporter_vs_model.pdf"), [src]


# ---------------------------------------------------------------------------
# Figure 4 (RQ3): F1 of NFS-2023-nTE and NFS-2023-TE at both units

def fig4():
    src = R / "phase6" / "table_6_1.csv"
    t = pd.read_csv(src).set_index("cls").drop("benign")
    order = (t["f1_flow_grouped_te"] - t["f1_flow_grouped_nte"]).sort_values().index.tolist()  # largest drop first
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.1), sharey=True)
    for k, (ax, unit, title) in enumerate(zip(axes, ("flow", "conversation"), ("Flow unit", "Conversation unit"))):
        style(ax)
        y = np.arange(len(order))
        a = t.loc[order, f"f1_{unit}_grouped_nte"].to_numpy()
        b = t.loc[order, f"f1_{unit}_grouped_te"].to_numpy()
        ax.hlines(y, np.minimum(a, b), np.maximum(a, b), color=GRID, lw=2.0, zorder=1)
        # nTE as a ring, so that it stays visible where the two arms coincide
        ax.scatter(a, y, s=40, facecolor="none", edgecolor=BLUE, linewidth=1.2, zorder=4,
                   label="NFS-2023-nTE")
        ax.scatter(b, y, s=14, color=ORANGE, zorder=3, label="NFS-2023-TE (FIN and RST expiry)")
        ax.set_xlim(0, 1.02)
        S.panel_label(ax, k, title)
        ax.set_yticks(y)
        ax.set_yticklabels([CLASS_NAME[c] for c in order], color=INK)
        ax.set_ylim(len(order) - 0.5, -0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               handletextpad=0.3, columnspacing=1.2)
    H = fig.get_size_inches()[1]
    fig.tight_layout(rect=(0, 0.18 / H, 1, 0.92), w_pad=2.0)
    a, b = axes[0].get_position(), axes[1].get_position()
    fig.text((a.x0 + b.x1) / 2, 0.02 / H, "F1, grouped split, common population", ha="center",
             va="bottom", fontsize=S.SIZE, color=INK)  # one label for both panels
    return save(fig, "fig4_rq3_te_vs_nte.pdf"), [src]


# ---------------------------------------------------------------------------
# Figure 5 (RQ3): change in leakage against change in inflation

def fig5():
    src = R / "phase6" / "deltas_6_2.csv"
    d = pd.read_csv(src)
    fig, ax = plt.subplots(figsize=(S.COLUMN, 2.9))
    style(ax, "y")
    ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
    ax.scatter(d["d_leak"], d["d_infl"], s=18, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
    # direct labels for the points that stand apart; the cluster near 0.7 is named in the caption
    # (the two points on the zero line near the origin get leader lines)
    lead = dict(arrowstyle="-", lw=0.5, color=MUTED, shrinkA=1, shrinkB=2)
    for c, dx, dy, ha, arrow in (("web_bruteforce", -4, 0, "right", None),
                                 ("bot", -4, 0, "right", None),
                                 ("dos_goldeneye", -4, 0, "right", None),
                                 ("dos_slowhttptest", 5, 0, "left", None),
                                 ("portscan", 2, 16, "left", lead),
                                 ("dos_slowloris", 40, 26, "left", lead)):
        r = d.set_index("cls").loc[c]
        ax.annotate(CLASS_NAME[c], (r["d_leak"], r["d_infl"]), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va="center", fontsize=S.SMALL, color=INK,
                    arrowprops=arrow)
    lim = max(abs(d["d_infl"]).max() * 1.4, 0.01)
    ax.set_ylim(-lim, lim)
    assert d["d_leak"].between(-0.03, 0.85).all(), "a point falls outside the fixed x range"
    ax.set_xlim(-0.03, 0.85)
    ax.set_xlabel("Change in leakage, TE minus nTE")
    ax.set_ylabel("Change in inflation (F1)")
    fig.tight_layout()
    return save(fig, "fig5_rq3_leak_vs_inflation.pdf"), [src]


# ---------------------------------------------------------------------------
# Figure 6 (RQ5): published, rebuilt and conversation-level gaps per examinable contrast

# one bold heading per claim; its rows then name only what differs inside the claim
CLAIM_HEAD = {"R1": "R1 LYCOS, MCC", "R2": "R2 WTMC-2021, F1", "R3": "R3 CRiSIS-2022, recall",
              "R4": "R4 NetFlow v2 (v3 proxy)", "R5": "R5 NFS-2023"}
DAY = {"Tuesday": "Tue", "Wednesday": "Wed", "Thursday": "Thu", "Friday": "Fri"}
SHORT = {"cic_original": "CIC", "wtmc2021": "WTMC", "nfs2023_nte": "nTE", "nfs2023_te": "TE",
         "crisis2022_rd": "RD", "crisis2022_rpd": "RPD", "crisis2022_rp": "RP"}


def contrast_label(r):
    """Label of one contrast under its claim's heading (CLAIM_HEAD)."""
    c = r["contrast"]
    if r["claim"] == "R1":
        return c.upper()
    if r["claim"] == "R2":
        return CLASS_NAME.get(c, c.capitalize())
    if r["claim"] == "R3":
        nodiff = " (no difference)" if r["published_gap"] == 0 else ""
        return f"{SHORT[r['b']]} vs {SHORT[r['a']]}{nodiff}"
    if r["claim"] == "R4":
        m = r["metric"]
        return "Binary F1" if m == "f1" else CLASS_NAME[m.split(":")[1]] + " recall"
    return f"{DAY[r['day']]}, {SHORT[r['b']]} vs {SHORT[r['a']]}"


def fig6():
    src = R / "phase8" / "verdicts_sched.csv"
    v = pd.read_csv(src)
    v = v[v["flow_rebuilt_gap"].notna()].reset_index(drop=True)
    assert v["claim"].is_monotonic_increasing, "contrasts of one claim are not together"
    # row of each contrast, a heading row before each claim
    heads, ypos = [], []
    for k, claim in enumerate(v["claim"]):
        if k == 0 or claim != v.loc[k - 1, "claim"]:
            heads.append((len(heads) + len(ypos), CLAIM_HEAD[claim]))
        ypos.append(len(heads) + len(ypos))
    v = v.assign(y=ypos)
    n = len(heads) + len(v)
    labels = [contrast_label(r) for _, r in v.iterrows()]
    verdicts = [("zero by construction" if "zero by construction" in t else t) for t in v["verdict"]]
    W, pitch, top, bottom = WIDTH, 0.165, 0.62, 0.45
    H = n * pitch + top + bottom
    fig = plt.figure(figsize=(W, H))
    left = text_width_in(fig, labels, S.SMALL) + 0.14
    right = text_width_in(fig, verdicts, S.SMALL) + 0.12
    assert W - left - right >= 1.8, "fig6 plot area too narrow"
    ax = fig.add_axes((left / W, bottom / H, (W - left - right) / W, n * pitch / H))
    style(ax)
    ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
    ax.scatter(v["published_gap"], v["y"], s=22, marker="D", facecolor="white", edgecolor=INK,
               linewidth=0.7, zorder=4, label="Published")
    for col, lo, hi, c, mk, off, label in (
            ("flow_rebuilt_gap", "flow_rebuilt_lo", "flow_rebuilt_hi", BLUE, "o", 0.16, "Rebuilt, per flow"),
            ("conv_gap", "conv_lo", "conv_hi", ORANGE, "s", -0.16, "Per conversation, shared conversations")):
        d = v[v[col].notna()]
        err = np.vstack([(d[col] - d[lo]).fillna(0), (d[hi] - d[col]).fillna(0)])
        ax.errorbar(d[col], d["y"] + off, xerr=err, fmt=mk, ms=3.8, color=c, ecolor=c,
                    elinewidth=1.0, capsize=0, mec="white", mew=0.5, zorder=3, label=label)
    ax.set_yticks(v["y"])
    ax.set_yticklabels(labels, color=INK, fontsize=S.SMALL)
    ax.set_ylim(n - 0.5, -0.5)
    x0, x1 = -0.55, 0.9
    shown = pd.concat([v["published_gap"], v["flow_rebuilt_lo"], v["flow_rebuilt_hi"],
                       v["conv_lo"], v["conv_hi"], v["flow_rebuilt_gap"], v["conv_gap"]]).dropna()
    assert shown.between(x0, x1).all(), "a gap or interval end falls outside the fixed x range"
    ax.set_xlim(x0, x1)
    for yi, verdict in zip(v["y"], verdicts):
        ax.text(1.02, yi, verdict, transform=ax.get_yaxis_transform(), va="center", ha="left",
                fontsize=S.SMALL, color=MUTED)
    across = blended_transform_factory(fig.transFigure, ax.transData)
    for yi, head in heads:
        ax.text(0.01, yi, head, transform=across, ha="left", va="center", fontsize=S.SMALL,
                fontweight="bold", color=INK, clip_on=False, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
        if yi:
            ax.axhline(yi - 0.5, color=GRID, lw=0.8, zorder=0)
    ax.set_xlabel("Gap, B minus A, in the claim's metric")
    fig.legend(*ax.get_legend_handles_labels(), ncol=2, loc="upper center",
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.3, columnspacing=1.2)
    return save(fig, "fig6_rq5_claims.pdf"), [src]


# ---------------------------------------------------------------------------
# RQ4: H4 and the five conclusions under every sensitivity setting (in place of two tables)

GRID_HEAD = ["H2 flow", "H2 conv.", "Verdicts", "Direction"]  # H4 is panel (a)
H2_WORD = {"holds": "yes", "does not hold": "no", "not estimable": "n/e"}
ORANGE_TINT = "#f9d2c2"  # ORANGE at 30 percent on white, mixed here: EPS has no transparency


def rq4_settings_rows(st):
    """Rows of the RQ4 settings figure from phase7/sensitivity_table.csv: a header row per
    benchmark, then its settings in the order of make_numbers.VARIANT_NAME. A setting row holds
    the H4 difference with its interval and five (text, changed) cells, the conclusions in the
    order the Method names them: H4, H2 flow, H2 conversation, class verdicts, share direction."""
    order = {v: i for i, v in enumerate(N.VARIANT_NAME)}
    unnamed = set(st["variant"]) - set(order)
    assert not unnamed, f"variants without a name in make_numbers.VARIANT_NAME: {sorted(unnamed)}"
    rows = []
    for bench in (CIC, UNSW):
        rows.append({"label": bench, "header": True})
        sb = st[st["benchmark"] == bench].sort_values("variant", key=lambda s: s.map(order))
        for _, r in sb.iterrows():
            rows.append({
                "label": N.VARIANT_NAME[r["variant"]], "header": False,
                "diff": r["H4_diff"], "lo": r["H4_lo"], "hi": r["H4_hi"],
                "cells": [
                    ({"not supported (undecided)": "undecided"}.get(r["K1_H4"], r["K1_H4"]),
                     bool(r["K1_changed"])),
                    (H2_WORD[r["K2_H2_flow"]], bool(r["K2_changed"])),
                    (H2_WORD[r["K3_H2_conversation"]], bool(r["K3_changed"])),
                    (f"{int(r['K4_changed'])}/{int(r['K4_of'])}", int(r["K4_changed"]) > 0),
                    (f"{int(r['K5_changed'])}/{int(r['K5_of'])}", int(r["K5_changed"]) > 0)]})
    return rows


def wrap_words(fig, text, max_in, size):
    """text broken at spaces, never inside $...$, into lines of at most max_in inches."""
    lines, cur = [], ""
    for w in re.findall(r"\$[^$]*\$\S*|\S+", text):
        t = f"{cur} {w}".strip()
        if cur and text_width_in(fig, [t], size) > max_in:
            lines, cur = lines + [cur], w
        else:
            cur = t
    return "\n".join(lines + [cur])


def fig_rq4_settings():
    src, src_h4 = R / "phase7" / "sensitivity_table.csv", R / "phase7" / "h4.csv"
    st = pd.read_csv(src)
    h4 = pd.read_csv(src_h4)
    h4 = h4[(h4["statistic"] == "w_seed_mean") & (h4["population"] == "common")]
    both = st.merge(h4, on=["variant", "benchmark"], validate="one_to_one")
    assert len(both) == len(st) and np.allclose(both["H4_diff"], both["diff"]), \
        "sensitivity_table.csv and h4.csv disagree on the H4 difference"
    rows = rq4_settings_rows(st)
    # geometry, inches. y runs down the page in inches, so rows can differ in height
    W, label_max, cw, gap, top, bottom = WIDTH, 1.45, 0.52, 0.12, 0.3, 0.5
    fig = plt.figure(figsize=(W, 1))
    for r in rows:
        r["text"] = r["label"] if r["header"] else wrap_words(fig, r["label"], label_max, S.SMALL)
        r["h"] = 0.2 if r["header"] else 0.05 + 0.13 * (r["text"].count("\n") + 1)
    y, at = [], 0.0
    for r in rows:
        y.append(at + r["h"] / 2)
        at += r["h"]
    H = at + top + bottom
    fig.set_size_inches(W, H)
    left = text_width_in(fig, [r["text"] for r in rows if not r["header"]], S.SMALL) + 0.14
    grid_w = cw * len(GRID_HEAD)
    pa = W - left - gap - grid_w - 0.02
    assert pa >= 0.9, f"panel (a) of fig_rq4_settings {pa:.2f} in wide"
    box = lambda x, w: (x / W, bottom / H, w / W, at / H)  # noqa: E731
    ax, axg = fig.add_axes(box(left, pa)), fig.add_axes(box(left + pa + gap, grid_w))
    style(ax)
    ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
    for yi, r in zip(y, rows):
        if r["header"]:
            continue
        excludes_zero = r["lo"] > 0 or r["hi"] < 0
        ax.errorbar(r["diff"], yi, xerr=[[r["diff"] - r["lo"]], [r["hi"] - r["diff"]]], fmt="o",
                    ms=3.8, color=BLUE, ecolor=BLUE, elinewidth=1.0, capsize=0, mec=BLUE, mew=0.8,
                    mfc=BLUE if excludes_zero else "white", zorder=3)
        word, changed = r["cells"][0]  # H4: written only where it is decided
        assert excludes_zero == (word != "undecided"), f"H4 verdict and interval disagree: {r}"
        if excludes_zero:
            ax.text(r["hi"] + 0.02, yi, word, ha="left", va="center", fontsize=S.SMALL, color=INK,
                    zorder=4, bbox=dict(facecolor=ORANGE_TINT if changed else "white",
                                        edgecolor="none", pad=1.0))
    ax.set_yticks([yi for yi, r in zip(y, rows) if not r["header"]])
    ax.set_yticklabels([r["text"] for r in rows if not r["header"]], fontsize=S.SMALL,
                       linespacing=1.0)
    ax.tick_params(axis="y", length=0)
    across = blended_transform_factory(fig.transFigure, ax.transData)
    for yi, r in zip(y, rows):
        if r["header"]:
            ax.text(0.01, yi, r["text"], transform=across, ha="left", va="center",
                    fontsize=S.SMALL, fontweight="bold", color=INK, clip_on=False, zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    for a in (ax, axg):
        a.set_ylim(at, 0)
    ax.set_xlabel("$W$, conversation minus flow", fontsize=S.SMALL)
    S.panel_label(ax, 0, "H4")
    axg.set_xlim(-0.5, len(GRID_HEAD) - 0.5)
    axg.axis("off")
    for yi, r in zip(y, rows):
        if r["header"]:
            for x, head in enumerate(GRID_HEAD):
                axg.text(x, yi, head, ha="center", va="center", fontsize=S.SMALL, color=MUTED)
            continue
        for x, (text, changed) in enumerate(r["cells"][1:]):
            if changed:
                axg.add_patch(plt.Rectangle((x - 0.48, yi - r["h"] / 2 + 0.015), 0.96,
                                            r["h"] - 0.03, facecolor=ORANGE_TINT, linewidth=0,
                                            zorder=1))
            axg.text(x, yi, text, ha="center", va="center", fontsize=S.SMALL, color=INK, zorder=2)
    S.panel_label(axg, 1, "Other conclusions")
    return save(fig, "fig_rq4_settings.pdf"), [src, src_h4]


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    F1.main()  # Figure 1 and its two supplementary versions (writes its own manifest)
    outs, ins = fig_schematics.main(), []
    for f in (fig_agreement, fig_rq1_ratio, fig_fpc_heatmap, fig2, fig3, fig4, fig5, fig6, fig_rq4_settings):
        path, src = f()
        print("wrote", path)
        outs.append(path)
        ins += src
    write_manifest("make_figures", inputs=sorted(set(ins)), outputs=outs,
                   out_dir=ROOT / "04_Results" / "freeze" / "manifests")


if __name__ == "__main__":
    main()
