"""
Progress bars for the week 3 run (run_w3.sh), read from its logs only; it never touches the run.

    .venv/bin/python 03_Code/w3_progress.py            # redraw every 15 s, Ctrl+C to stop
    .venv/bin/python 03_Code/w3_progress.py --once     # print once

Two bars: steps of run_w3.sh finished, and the current step. Inside a training step the unit is
one model cell (full_unsw: 3 arms x LightGBM and MLP plus the random forest reproducibility cell;
full_cic: 7 arms, same). Inside a build step it is one arm table. Other steps show no inner bar.
The estimate for the current step is the mean time of its finished cells times the cells left;
cells take 1 to 23 minutes, so treat it as rough.
"""
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
W3 = ROOT / "04_Results" / "revision" / "w3"
RUN = ROOT / "03_Code" / "run_w3.sh"
CELLS = {"full_unsw": 3 * 2 + 1, "full_cic": 7 * 2 + 1}     # arms x (lgbm, mlp) + repro rf cell
CELL = re.compile(r"_grouped_s0: train .* (\d+) s, peak")
BUILT = re.compile(r"[\d,]+ records, \d+ features")
TO_BUILD = re.compile(r"arms to build: \[(.*)\]")
WIDTH = 30


def bar(frac):
    n = round(WIDTH * min(max(frac, 0.0), 1.0))
    return "[" + "#" * n + "." * (WIDTH - n) + f"] {100 * frac:5.1f} %"


def steps():
    return [ln.split()[1] for ln in RUN.read_text().splitlines() if ln.startswith("step ")]


def inner(step, text):
    """(done, total, seconds per unit or None) for the current step, or None."""
    if step in CELLS:
        secs = [int(s) for s in CELL.findall(text)]
        return len(secs), CELLS[step], (sum(secs) / len(secs) if secs else None)
    m = TO_BUILD.search(text)
    if m:
        total = len([a for a in m.group(1).split(",") if a.strip()])
        return len(BUILT.findall(text)), max(total, 1), None
    return None


def state():
    names = steps()
    done = [n for n in names if (W3 / "steps" / f"{n}.done").is_file()]
    log = (W3 / "run.log").read_text().splitlines()
    current = next((n for n in names if n not in done), None)
    failed = bool(log) and "FAILED" in log[-1]
    return names, done, current, failed, log


def render():
    names, done, current, failed, log = state()
    out = [f"week 3 run   {time.strftime('%H:%M:%S')}",
           f"steps     {bar(len(done) / len(names))}  {len(done)} of {len(names)}"]
    if current is None:
        out.append("all steps done")
    else:
        status = "FAILED" if failed else "running"
        out.append(f"current   {current} ({status})")
        p = W3 / "logs" / f"{current}.log"
        text = p.read_text(errors="replace") if p.is_file() else ""
        r = inner(current, text)
        if r:
            d, t, per = r
            eta = f", about {per * (t - d) / 60:.0f} min left" if per and d < t else ""
            out.append(f"  inside  {bar(d / t)}  {d} of {t}{eta}")
        last = [ln for ln in text.splitlines() if ln.strip()][-1:] if text else []
        out += [f"  log     {ln[:100]}" for ln in last]
    out.append("run.log:")
    out += ["  " + ln for ln in log[-4:]]
    return "\n".join(out)


def _selfcheck():
    assert bar(0.5).startswith("[" + "#" * 15 + "." * 15 + "]")
    t = "UNSW-NB15 a rf_grouped_s0: train 1 test 1 79 s, peak 3 MB\nX b lgbm_grouped_s0: train 1 test 1 121 s, peak 3 MB\n"
    assert inner("full_unsw", t) == (2, 7, 100.0)
    assert inner("full_build_cic", "arms to build: ['a', 'b']\na: 5 records, 3 features (2 s)\n") == (1, 2, None)
    assert inner("packets", "") is None


if __name__ == "__main__":
    _selfcheck()
    if "--once" in sys.argv:
        print(render())
        sys.exit(0)
    try:
        while True:
            print("\033[2J\033[H" + render(), flush=True)
            time.sleep(15)
    except KeyboardInterrupt:
        pass
