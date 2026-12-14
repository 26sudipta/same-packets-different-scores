"""
The drawings of the paper that carry no measured value: what one exporter rule does to one
conversation and why the split depends on the release (Section 3), the parts of the instrument and
the conversation key (Section 5).

Run from the workspace root (make_figures.py calls it):
    .venv/bin/python 03_Code/fig_schematics.py

Writes 05_Paper/figures/fig_same_packets.pdf, fig_split.pdf, fig_conv_key.pdf and
fig_instrument.pdf (and EPS twins). The last is drawn in TikZ (03_Code/tikz/fig_instrument.tex,
needs pdflatex and pdftops). The packet sequence of the first is illustrative: the record
boundaries follow the mechanism of Section 6.3 (the first TE record ends on the FIN, the second is
the last ACK of the close), not one measured conversation. The records of the conversation key
drawing are illustrative too and follow the rule of Section 5.2. Counts of releases are read from
the arm lists, nothing else is a number.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as S  # noqa: E402  (sets the style)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import fig_flows_per_conv as F1  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "05_Paper" / "figures"
TIKZ = Path(__file__).resolve().parent / "tikz"
DARK = "#1c5cab"   # flagged records


W_MM = S.TEXT / S.MM   # full width of the JNSM text block: drawn at this width, included at 100 percent


def canvas(width_mm, height_mm):
    fig = plt.figure(figsize=(width_mm * S.MM, height_mm * S.MM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width_mm)
    ax.set_ylim(0, height_mm)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


# ---------------------------------------------------------------------------
# Same packets, different records

PACKETS = [(0.0, 1, "SYN"), (0.3, -1, ""), (0.6, 1, ""), (1.4, 1, ""), (2.0, -1, ""), (2.9, 1, ""),
           (3.6, -1, ""), (4.5, 1, ""), (5.3, -1, ""), (6.2, 1, "FIN"), (6.6, -1, "FIN"),
           (9.6, 1, "last ACK")]  # (time 0..10, +1 from initiator / -1 from responder, name)


def same_packets():
    """Dashed guides drop from the packets that close a record to the records, so the cut is
    visible; the right block counts what each unit scores, one square per record (flow) and one
    bar per conversation, filled when the detector flags it."""
    W, H = W_MM, 50
    fig, ax = canvas(W, H)
    x0, x1 = 27, 75                        # time axis of the conversation, mm
    t = lambda s: x0 + (x1 - x0) * s / 10  # noqa: E731  (time 0..10 to mm)
    pk_y, nte_y, te_y, bar = 40, 23, 10, 6
    row = dict(ha="right", va="center", fontsize=S.SIZE, color=S.INK)
    ax.text(x0 - 3, nte_y, "NFS-2023-nTE", **row)
    ax.text(x0 - 3, te_y, "NFS-2023-TE", **row)
    side = dict(ha="right", va="center", fontsize=S.SMALL, color=S.MUTED)
    ax.text(x0 - 3, pk_y + 2.6, "initiator packets", **side)
    ax.text(x0 - 3, pk_y - 2.6, "responder packets", **side)
    ax.plot([t(-0.2), t(10.2)], [pk_y] * 2, color=S.MUTED, lw=0.6)
    for s, d, name in PACKETS:
        ax.plot([t(s)] * 2, [pk_y, pk_y + 4.5 * d], color=S.INK, lw=0.9)
        if name:
            ax.text(t(s), pk_y + 5.5 * d, name, ha="center", va="bottom" if d > 0 else "top",
                    fontsize=S.SMALL, color=S.INK)
    # where a record ends: the responder FIN (TE, record 1) and the last ACK (nTE; TE record 2)
    guide = dict(color=S.MUTED, lw=0.6, ls=(0, (2, 1.5)), zorder=0)
    ax.plot([t(6.6)] * 2, [pk_y - 9, te_y], **guide)
    ax.plot([t(9.6)] * 2, [pk_y, te_y], **guide)

    def record(a, b, y, flagged):
        lo, hi = (t(a), t(b)) if b > a else (t(a) - 1.5, t(a) + 1.5)  # one packet: 3 mm box
        ax.add_patch(Rectangle((lo, y - bar / 2), hi - lo, bar, lw=0.8, edgecolor=DARK, zorder=2,
                               facecolor=DARK if flagged else "white",
                               hatch=None if flagged else "////"))
        return lo, hi

    def inside(lo, hi, y, text):
        lab = ax.text((lo + hi) / 2, y, text, ha="center", va="center", fontsize=S.SMALL,
                      color="white", zorder=3)
        width_mm = lab.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi / S.MM
        assert width_mm + 4 <= hi - lo, f"'{text}' does not fit inside its record"

    inside(*record(0.0, 9.6, nte_y, True), nte_y, "one record, flagged")
    inside(*record(0.0, 6.6, te_y, True), te_y, "record 1, flagged")  # ends on the FIN: the guide
    lo, hi = record(9.6, 9.6, te_y, False)
    ax.text((lo + hi) / 2, te_y - bar / 2 - 1.2, "record 2, missed", ha="center", va="top",
            fontsize=S.SMALL, color=S.INK)

    # what each unit counts for this conversation
    fx, cx = 81, 101                       # left edge of the flow and conversation columns
    head = dict(ha="center", va="bottom", fontsize=S.SIZE, color=S.INK, linespacing=1.1)
    ax.text(fx + 8.5, nte_y + 6.5, "Flow\nrecall", **head)
    ax.text(cx + 8.5, nte_y + 6.5, "Conversation\nrecall (any)", **head)
    ax.plot([fx - 1, W], [nte_y + 5.5] * 2, color=S.MUTED, lw=0.6)

    def unit(x, y, w, flagged):
        ax.add_patch(Rectangle((x, y - 1.5), w, 3, lw=0.8, edgecolor=DARK,
                               facecolor=DARK if flagged else "white",
                               hatch=None if flagged else "////"))

    cell = dict(ha="left", va="center", fontsize=S.SIZE, color=S.INK)
    for y, flags in ((nte_y, [True]), (te_y, [True, False])):
        for i, f in enumerate(flags):
            unit(fx + 4 * i, y, 3, f)
        ax.text(fx + 9.5, y, f"{sum(flags)} of {len(flags)}", **cell)
        unit(cx, y, 6, any(flags))
        ax.text(cx + 8.5, y, f"{int(any(flags))} of 1", **cell)
    return S.save(fig, FIG / "fig_same_packets.pdf")


# ---------------------------------------------------------------------------
# Why the split depends on the release (Section 3.3)



def split_leak():
    """One release writes conversation c as two records and c' as one. (a) A random split of
    records sends the two records of c to opposite sides: the test record has a sibling in
    training. (b) A split by conversation keeps c whole. Filled record: c; open record: c'.
    c' takes the prime character, not a maths superscript: Springer asks for 8 pt lettering."""
    W, H = W_MM, 40
    fig, ax = canvas(W, H)
    rw, rh = 22, 4.2                        # record box, mm
    train, test = (19, 31), (4, 16)         # bands, y from and to
    lab = dict(ha="right", va="center", fontsize=S.SIZE, color=S.INK)

    def bands(x0, x1):
        for (y0, y1), name in ((train, "Train"), (test, "Test")):
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, lw=0.6, edgecolor=S.MUTED,
                                   facecolor="none"))
            ax.text(x0 - 1.5, (y0 + y1) / 2, name, **lab)

    def record(xc, yc, text, filled):
        ax.add_patch(Rectangle((xc - rw / 2, yc - rh / 2), rw, rh, lw=0.8, edgecolor=DARK,
                               facecolor=DARK if filled else "white", zorder=2))
        t = ax.text(xc, yc, text, ha="center", va="center", fontsize=S.SMALL, zorder=3,
                    color="white" if filled else S.INK)
        width_mm = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi / S.MM
        assert width_mm + 2 <= rw, f"'{text}' does not fit inside its record"

    mid = lambda band: sum(band) / 2  # noqa: E731
    title = dict(ha="left", va="center", fontsize=S.SIZE, color=S.INK)
    # (a) random split of records
    ax.text(0, 37, "(a) Random split of records", **title)
    bands(12, 61)
    record(24, mid(train), "$c$, record 1", True)
    record(24, mid(test), "$c$, record 2", True)
    record(48.5, mid(test), "$c$\u2032, one record", False)
    ax.plot([24, 24], [mid(train) - rh / 2, mid(test) + rh / 2], color=S.ORANGE, lw=1.2,
            ls=(0, (2, 1.2)), zorder=1)
    ax.text(25.5, (train[0] + test[1]) / 2, "leak", ha="left", va="center", fontsize=S.SMALL,
            color=S.INK)  # orange lettering is 3.2:1 on white, below Springer's 4.5:1
    # (b) split by conversation
    ax.text(63, 37, "(b) Split by conversation", **title)
    bands(74, W - 0.5)
    record(86.5, mid(test) + rh / 2 + 0.4, "$c$, record 1", True)
    record(86.5, mid(test) - rh / 2 - 0.4, "$c$, record 2", True)
    record(W - 12.5, mid(train), "$c$\u2032, one record", False)
    return S.save(fig, FIG / "fig_split.pdf")


# ---------------------------------------------------------------------------
# The conversation key (Section 5.2)

BLUE_TINT = "#b8d2f1"   # BLUE mixed with white: EPS has no transparency
CONV_FILL = "#efefef"
# one block, three releases: (start, end, clock tail), time from 0 to 100 along the axis;
# illustrative
KEY_RECORDS = {
    "Release A": [(2, 12, 0), (37, 49, 0), (80, 92, 0)],
    "Release B": [(4, 57, 0), (82, 98, 0)],
    "Release C": [(8, 18, 3), (42, 51, 3), (81, 87, 3)],
}
KEY_SPLIT = 72          # records starting after this time belong to conversation 2


def conv_key():
    """Records of three releases in one block, on one time axis. Release A alone would end a
    conversation at its long silence; release B's record spans it, so the pooled key keeps one
    conversation. The silence after every release's records opens conversation 2."""
    W, H = W_MM, 46
    fig, ax = canvas(W, H)
    mm = (W - 27) / 100                     # time unit to mm; the axis starts at 25 mm
    recs = {k: [(25 + a * mm, 25 + b * mm, c * mm) for a, b, c in v] for k, v in KEY_RECORDS.items()}
    split = 25 + KEY_SPLIT * mm
    rows = dict(zip(recs, (34, 27, 20)))
    bar = 4
    spans = [[min(a for r in recs.values() for a, b, c in r if (a > split) == two),
              max(b + c for r in recs.values() for a, b, c in r if (a > split) == two)]
             for two in (False, True)]
    assert spans[0][1] < split < spans[1][0], "the two conversations overlap"
    for k, (x0, x1) in enumerate(spans):
        ax.add_patch(Rectangle((x0 - 1, 15), x1 - x0 + 2, 23, lw=0, facecolor=CONV_FILL, zorder=0))
        ax.text((x0 + x1) / 2, 6.5, f"conversation {k + 1}", ha="center", va="center",
                fontsize=S.SIZE, color=S.INK)
    for name, y in rows.items():
        ax.text(23, y, name, ha="right", va="center", fontsize=S.SIZE, color=S.INK)
        for a, b, tail in recs[name]:
            ax.add_patch(Rectangle((a, y - bar / 2), b - a, bar, lw=0.8, edgecolor=DARK,
                                   facecolor=S.BLUE, zorder=2))
            if tail:
                ax.add_patch(Rectangle((b, y - bar / 2), tail, bar, lw=0.8, edgecolor=DARK,
                                       facecolor=BLUE_TINT, zorder=2))
    # what each silence does
    note = dict(ha="center", va="bottom", fontsize=S.SMALL, color=S.INK)
    a_gap = (recs["Release A"][0][1], recs["Release A"][1][0])
    ax.plot(a_gap, [rows["Release A"]] * 2, color=S.MUTED, lw=0.6, ls=(0, (2, 1.5)))
    ax.text(sum(a_gap) / 2, 38.8, "silence $>T$ in A alone, spanned by B", **note)
    ax.annotate("", xy=(spans[0][1], 41.3), xytext=(spans[1][0], 41.3),
                arrowprops=dict(arrowstyle="<->", color=S.ORANGE, lw=1.0, shrinkA=0, shrinkB=0))
    ax.text(sum((spans[0][1], spans[1][0])) / 2, 42.3, "silence $>T$: new conversation", **note)
    c = recs["Release C"][0]
    tx, ty = c[1] + c[2] / 2, 16.2          # leader from the tail down, then right to the label
    ax.plot([tx, tx, tx + 1.2], [rows["Release C"] - bar / 2, ty, ty], color=S.MUTED, lw=0.6)
    ax.text(tx + 1.6, ty, "clock resolution", ha="left", va="center", fontsize=S.SMALL,
            color=S.MUTED)
    # time axis
    ax.annotate("", xy=(W - 1, 11), xytext=(25, 11),
                arrowprops=dict(arrowstyle="-|>", color=S.MUTED, lw=0.6, shrinkA=0, shrinkB=0))
    ax.text(W - 3, 12, "time", ha="right", va="bottom", fontsize=S.SMALL, color=S.MUTED)
    return S.save(fig, FIG / "fig_conv_key.pdf")


# ---------------------------------------------------------------------------
# The instrument

def instrument():
    """Fig. 2 from its TikZ source. The release counts come from the arm lists and are passed to
    pdflatex, so the .tex holds no count; dates and the trailer ID are fixed so reruns match."""
    out, eps = FIG / "fig_instrument.pdf", FIG / "eps" / "fig_instrument.eps"
    job = (r"\pdfinfoomitdate=1 \pdftrailerid{}"
           rf"\def\NCic{{{len(F1.CIC_ARMS)}}}\def\NUnsw{{{len(F1.UNSW_ARMS)}}}"
           r"\input{fig_instrument.tex}")
    env = {**os.environ, "SOURCE_DATE_EPOCH": "0", "FORCE_SOURCE_DATE": "1"}
    with tempfile.TemporaryDirectory() as tmp:
        run = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                              "-output-directory", tmp, "-jobname", "fig_instrument", job],
                             cwd=TIKZ, env=env, capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(f"pdflatex failed on tikz/fig_instrument.tex:\n{run.stdout[-3000:]}")
        shutil.copyfile(Path(tmp) / "fig_instrument.pdf", out)
    eps.parent.mkdir(exist_ok=True)
    subprocess.run(["pdftops", "-eps", str(out), str(eps)], check=True)
    return out


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    return [same_packets(), split_leak(), conv_key(), instrument()]


if __name__ == "__main__":
    for p in main():
        print("wrote", p)
