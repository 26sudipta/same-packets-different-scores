"""
M6, the controlled re-extraction: one CICIDS2017 day through NFStream 6.5.4, one setting
changed per run, everything else as Pekar and Jozsa ran it for NFS-2023. Design and reasons:
00_Plan/W5_Plan_1Dec2026.md, branch A.

The streamer settings, the three plugins and the one-packet FIN/RST filter are copied from
FlowFrontiers/CyberML-DataQuality commit 473574a, 4-NFS-2023/3-NFS-2023-TE-1-analyse-dataset.ipynb
cell 2 (the nTE notebook is the same with FlowExpirationManager commented out). Labels come
from their labeller.py, imported from the checkout, so A0 and A1 can reproduce their releases.

Runs (RUNS below):
    A0  dedup + reordered packets, idle 60, active 120, FIN/RST expiry off   anchor: NFS-2023-nTE
    A1  as A0 with FIN/RST expiry on                                        anchor: NFS-2023-TE
    K1  as A0 on the original packets (no editcap, no reordercap)
    K2  as A0 with idle 120 (NFStream default; with active 120 also CICFlowMeter's regime)
    K3  as A0 with active 1800 (NFStream default)

Usage, in the separate venv (03_Code/requirements-m6.txt):
    .venv-m6/bin/python 03_Code/m6_extract.py selftest
    .venv-m6/bin/python 03_Code/m6_extract.py prep [--day Wednesday]
    .venv-m6/bin/python 03_Code/m6_extract.py run A0 [--day Wednesday]

prep needs editcap and reordercap (apt package wireshark-common). Input: the official CIC
file for the day in Datasets/M6_pcap/original/ (name starts with the day, as CIC ships it).
Output: Datasets/M6_<run>/<Day>.csv and <Day>.manifest.json (settings, input SHA-256, counts,
time, and for A0 and A1 the comparison with the published counts).
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import nfstream
import pandas as pd
from nfstream import NFPlugin, NFStreamer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import releases as R  # noqa: E402

PCAP = R.DATA / "M6_pcap"
PEKAR = R.DATA / "_downloads" / "CyberML-DataQuality" / "4-NFS-2023"
BPF = "ip and (ip proto \\tcp or \\udp)"  # copied as written in their notebook

BASE = dict(packets="reordered", idle=60, active=120, fin_rst=False)
RUNS = {
    "A0": dict(BASE),
    "A1": dict(BASE, fin_rst=True),
    "K1": dict(BASE, packets="original"),
    "K2": dict(BASE, idle=120),
    "K3": dict(BASE, active=1800),
}
# (generated, kept after the filter) per day, from their generate-flows.log files.
ANCHOR = {
    "A0": {"Monday": (380671, 376826), "Tuesday": (327630, 325677),
           "Wednesday": (504474, 503140), "Thursday": (359325, 358302),
           "Friday": (547816, 547186)},
    "A1": {"Monday": (687767, 559775), "Tuesday": (563175, 467254),
           "Wednesday": (1085590, 865413), "Thursday": (553767, 485224),
           "Friday": (865071, 775694)},
}


class PayloadManager(NFPlugin):
    """Copied from Pekar and Jozsa: payload bytes per direction, read by their labeller."""

    def on_init(self, packet, flow):
        flow.udps.src2dst_payload = packet.payload_size if packet.direction == 0 else 0
        flow.udps.dst2src_payload = packet.payload_size if packet.direction == 1 else 0

    def on_update(self, packet, flow):
        flow.udps.src2dst_payload += packet.payload_size if packet.direction == 0 else 0
        flow.udps.dst2src_payload += packet.payload_size if packet.direction == 1 else 0


class FlowExpirationManager(NFPlugin):
    """Copied from Pekar and Jozsa: any FIN or RST packet ends the flow (the TE release)."""

    def on_init(self, packet, flow):
        if packet.rst or packet.fin:
            flow.expiration_id = -1

    def on_update(self, packet, flow):
        if packet.rst or packet.fin:
            flow.expiration_id = -1


class FlowLabelManager(NFPlugin):
    """Copied from Pekar and Jozsa: label on expiry, then drop the payload counters."""

    def __init__(self, day):
        self.day = day
        # Their utime() calls time.mktime (local time) on CIC clock times + 5 h, which equals UTC
        # only at UTC+2 (CEST, July 2017). Pin that zone, or every attack window misses.
        os.environ["TZ"] = "Europe/Prague"
        time.tzset()
        sys.path.insert(0, str(PEKAR))
        from labeller import cicids2017  # their labeller.py at commit 473574a
        self.label = cicids2017

    def on_expire(self, flow):
        flow.udps.label = self.label(self.day, flow, label_reverse=True, signal_reverse=False)
        for k in ("src2dst_payload", "dst2src_payload"):
            if hasattr(flow.udps, k):
                delattr(flow.udps, k)


def extract(source, cfg, day=None):
    """NFStream with their settings and the run's changes; day=None skips labelling."""
    udps = [FlowExpirationManager()] if cfg["fin_rst"] else []
    udps.append(PayloadManager())
    if day:
        udps.append(FlowLabelManager(day))
    streamer = NFStreamer(source=str(source), decode_tunnels=False, bpf_filter=BPF,
                          promiscuous_mode=True, snapshot_length=1536,
                          idle_timeout=cfg["idle"], active_timeout=cfg["active"],
                          accounting_mode=0, udps=udps, n_dissections=0,
                          statistical_analysis=True, splt_analysis=0, n_meters=1,
                          performance_report=0)
    return streamer.to_pandas(columns_to_anonymize=[])


def drop_one_packet_fin_rst(df):
    """Their filter: one-packet flows whose packet carries FIN or RST are dropped."""
    one = df["bidirectional_packets"] == 1
    flag = (df["bidirectional_rst_packets"] == 1) | (df["bidirectional_fin_packets"] == 1)
    return df[~(one & flag)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def pcap_path(day, packets):
    if packets == "reordered":
        return PCAP / "deduplicated_reordered" / f"rd{day}.pcap"
    found = sorted((PCAP / "original").glob(f"{day}*.pcap"))
    if len(found) != 1:
        sys.exit(f"expected one {day}*.pcap in {PCAP / 'original'}, found {len(found)}")
    return found[0]


def prep(day):
    """Their pcap preparation (1-Fixing-PCAPs.ipynb cell 4): editcap -D 10000, reordercap."""
    for tool in ("editcap", "reordercap"):
        if not shutil.which(tool):
            sys.exit(f"{tool} not found: sudo apt install wireshark-common")
    src = pcap_path(day, "original")
    ded = PCAP / "deduplicated_only" / f"d{day}.pcap"
    out = pcap_path(day, "reordered")
    for d in (ded.parent, out.parent):
        d.mkdir(parents=True, exist_ok=True)
    log = PCAP / f"prepare-{day}.log"
    with open(log, "w") as f:
        subprocess.run(["editcap", "-D", "10000", str(src), str(ded)], stdout=f, stderr=f, check=True)
        subprocess.run(["reordercap", str(ded), str(out)], stdout=f, stderr=f, check=True)
    ded.unlink()  # only the reordered file is read; frees about 13 GB
    print(f"wrote {out}; editcap and reordercap output in {log}")


def run(name, day):
    cfg = RUNS[name]
    src = pcap_path(day, cfg["packets"])
    if not src.exists():
        sys.exit(f"missing {src}: run prep first")
    out = R.DATA / f"M6_{name}"
    out.mkdir(exist_ok=True)
    start = time.time()
    df = extract(src, cfg, day)
    generated = len(df)
    df = drop_one_packet_fin_rst(df).rename(columns={"udps.label": "label"})
    seconds = round(time.time() - start, 1)
    df.to_csv(out / f"{day}.csv", index=False)
    man = dict(run=name, day=day, settings=cfg, bpf=BPF, nfstream=nfstream.__version__,
               input=str(src), input_sha256=sha256(src), generated=generated, kept=len(df),
               seconds=seconds, source="FlowFrontiers/CyberML-DataQuality 473574a")
    if name in ANCHOR:
        want = ANCHOR[name][day]
        man["published"] = dict(generated=want[0], kept=want[1])
        man["matches_published"] = (generated, len(df)) == want
    (out / f"{day}.manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps(man, indent=2))


def same_rows(a, b):
    """Same rows in any order: NFStream need not emit flows in the same order twice."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    key = list(a.columns)
    a = a.sort_values(key, kind="stable").reset_index(drop=True)
    b = b.sort_values(key, kind="stable").reset_index(drop=True)
    return a.equals(b)


def compare(name, day, against):
    """Freeze check: the re-extracted CSV holds the same flows as the one the grid used."""
    new, old = R.DATA / f"M6_{name}" / f"{day}.csv", against / f"M6_{name}" / f"{day}.csv"
    a, b = pd.read_csv(new, low_memory=False), pd.read_csv(old, low_memory=False)
    ok = same_rows(a, b)
    print(f"{name} {day}: {len(a):,} rows now, {len(b):,} in {old}: {'same' if ok else 'DIFFERENT'}")
    return 0 if ok else 1


def _tcp_packet(t, sport, flags, payload=b""):
    """Ethernet + IPv4 + TCP frame with a pcap record header; checksums left at zero."""
    tcp = struct.pack("!HHIIBBHHH", sport, 80, 0, 0, 5 << 4, flags, 65535, 0, 0) + payload
    ip = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 20 + len(tcp), 0, 0, 64, 6, 0,
                     bytes([10, 0, 0, 1]), bytes([10, 0, 0, 2]))
    frame = b"\x00" * 12 + b"\x08\x00" + ip + tcp
    return struct.pack("<IIII", int(t), 0, len(frame), len(frame)) + frame


def selftest():
    """Each knob must split exactly the flow built to test it, and nothing else."""
    ACK, FIN = 0x10, 0x11
    fin = [(0, ACK), (1, ACK), (2, FIN), (3, ACK), (4, ACK)]       # port 1001: FIN mid-flow
    idle = [(100, ACK), (101, ACK), (190, ACK), (191, ACK)]        # port 1002: 89 s silence
    active = [(300 + 30 * i, ACK) for i in range(7)]               # port 1003: 180 s, 30 s gaps
    pkts = [(t, 1001, f) for t, f in fin] + [(t, 1002, f) for t, f in idle] + \
        [(t, 1003, f) for t, f in active]
    with tempfile.NamedTemporaryFile(suffix=".pcap", delete=False) as f:
        f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        for t, port, flags in pkts:
            f.write(_tcp_packet(t, port, flags, b"x" * 10))
    expect = {"A0": {1001: 1, 1002: 2, 1003: 2}, "A1": {1001: 2, 1002: 2, 1003: 2},
              "K2": {1001: 1, 1002: 1, 1003: 2}, "K3": {1001: 1, 1002: 2, 1003: 1}}
    for name, want in expect.items():
        got = extract(f.name, RUNS[name])["src_port"].value_counts().to_dict()
        assert got == want, f"{name}: flows per port {got}, expected {want}"
    one = pd.DataFrame({"bidirectional_packets": [1, 1, 2], "bidirectional_rst_packets": [1, 0, 1],
                        "bidirectional_fin_packets": [0, 0, 1]})
    assert len(drop_one_packet_fin_rst(one)) == 2
    Path(f.name).unlink()
    print("selftest passed: FIN/RST expiry, idle 60 vs 120, active 120 vs 1800, filter")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["selftest", "prep", "run", "compare"])
    ap.add_argument("run", nargs="?", choices=sorted(RUNS))
    ap.add_argument("--day", default="Wednesday",
                    choices=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])
    ap.add_argument("--against", type=Path, help="compare: folder holding the earlier M6_<run>")
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "prep":
        prep(a.day)
    elif a.run is None:
        ap.error(f"{a.cmd} needs a run name")
    elif a.cmd == "compare":
        if a.against is None:
            ap.error("compare needs --against")
        sys.exit(compare(a.run, a.day, a.against))
    else:
        run(a.run, a.day)


if __name__ == "__main__":
    main()
