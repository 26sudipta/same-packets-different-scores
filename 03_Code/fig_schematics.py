"""
The two drawings of the paper that carry no measured value: what one exporter rule does to one
conversation (Section 3) and the parts of the instrument (Section 5).

Run from the workspace root (make_figures.py calls it):
    .venv/bin/python 03_Code/fig_schematics.py

Writes 05_Paper/figures/fig_same_packets.pdf and fig_instrument.pdf (and EPS twins). The second is
drawn in TikZ (03_Code/tikz/fig_instrument.tex, needs pdflatex and pdftops). The packet
sequence of the first is illustrative: the record boundaries follow the mechanism of Section 6.3
(the first TE record ends on the FIN, the second is the last ACK of the close), not one measured
conversation. Counts of releases are read from the arm lists, nothing else is a number.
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
    W, H = 174, 50
    fig, ax = canvas(W, H)
    x0, x1 = 34, 114                       # time axis of the conversation, mm
    t = lambda s: x0 + (x1 - x0) * s / 10  # noqa: E731  (time 0..10 to mm)
    pk_y, nte_y, te_y, bar = 40, 23, 10, 6
    row = dict(ha="right", va="center", fontsize=S.SIZE, color=S.INK)
    ax.text(x0 - 4, nte_y, "NFS-2023-nTE", **row)
    ax.text(x0 - 4, te_y, "NFS-2023-TE", **row)
    side = dict(ha="right", va="center", fontsize=S.SMALL, color=S.MUTED)
    ax.text(x0 - 4, pk_y + 2.6, "initiator packets", **side)
    ax.text(x0 - 4, pk_y - 2.6, "responder packets", **side)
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
    inside(*record(0.0, 6.6, te_y, True), te_y, "record 1 ends on the FIN, flagged")
    lo, hi = record(9.6, 9.6, te_y, False)
    ax.text((lo + hi) / 2, te_y - bar / 2 - 1.2, "record 2, missed", ha="center", va="top",
            fontsize=S.SMALL, color=S.INK)

    # what each unit counts for this conversation
    fx, cx = 128, 152                      # left edge of the flow and conversation columns
    head = dict(ha="center", va="bottom", fontsize=S.SIZE, color=S.INK, linespacing=1.1)
    ax.text(fx + 9, nte_y + 6.5, "Flow\nrecall", **head)
    ax.text(cx + 11, nte_y + 6.5, "Conversation\nrecall (any)", **head)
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
    return [same_packets(), instrument()]


if __name__ == "__main__":
    for p in main():
        print("wrote", p)
