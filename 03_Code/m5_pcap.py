"""
M5 (supervisor feedback of 30 November 2026): conversations re-derived from the packets.

RQ1's conversation key is pooled from the releases themselves, so agreement on which
conversations occurred is partly built in. This check takes the releases out: it builds
conversations from the raw packet capture of one CICIDS2017 day (Wednesday, the capture M6
already downloaded and checked by MD5) with the instrument's own rule (unordered endpoint
key, protocol, no gap longer than T), and compares them with the frozen instrument
conversations of that day.

  read     .venv-m6/bin/python 03_Code/m5_pcap.py read
           one pass over the pcap with dpkt; per IPv4 packet: key id, time, IP length.
           Writes Datasets/_cache_m5/<day>_packets.npz (holds IP addresses, not published).
  compare  .venv/bin/python 03_Code/m5_pcap.py compare
           gap split at instrument.DEFAULT_T, interval match on the same key, writes
           04_Results/revision/m5_pcap/{summary,coverage}.csv
  selftest either environment; checks the gap split and the interval match on toy data.

What it does not do: packet or byte totals per release (the per-arm packet cache is not on
this machine), labels (a pcap carries none), and days other than Wednesday.
"""
import argparse
import socket
import sys
from array import array
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
OUT = ROOT / "04_Results" / "revision" / "m5_pcap"
DAY = "Wednesday"
TOL = 2.0  # seconds of slack on interval overlap: 1 s release clocks plus margin
KEY_PROTOS = (1, 6, 17)  # same as instrument.KEY_PROTOS; asserted in compare


def data_root():
    import releases as R
    return R.DATA, R.CACHE_ROOT


# ---------------------------------------------------------------------------
# read (dpkt, .venv-m6)

def key_string(src, sport, dst, dport, proto):
    """instrument.add_keys: lo|hi|kproto over 'ip:port' strings, string order."""
    kp = proto if proto in KEY_PROTOS else -1
    if proto not in (6, 17):
        sport = dport = 0
    ea, eb = f"{src}:{sport}", f"{dst}:{dport}"
    return (f"{ea}|{eb}|{kp}" if ea <= eb else f"{eb}|{ea}|{kp}"), ea <= eb


def read(day):
    import dpkt
    data, cache = data_root()
    pcaps = sorted((data / "M6_pcap" / "original").glob(f"{day}*.pcap"))
    if len(pcaps) != 1:
        sys.exit(f"expected one {day}*.pcap, found {len(pcaps)}")
    kid_of, keys = {}, []
    kid, ts, iplen, fwd = array("q"), array("d"), array("l"), array("b")
    skip = {"non_ipv4": 0, "fragment_not_first": 0, "unparsable": 0}
    n = 0
    with open(pcaps[0], "rb") as f:
        magic = f.read(4)
        f.seek(0)
        # CIC ships pcapng under a .pcap name
        reader = dpkt.pcapng.Reader(f) if magic == b"\x0a\x0d\x0d\x0a" else dpkt.pcap.Reader(f)
        for t, buf in reader:
            n += 1
            try:
                ip = dpkt.ethernet.Ethernet(buf).data
            except (dpkt.UnpackError, IndexError):
                skip["unparsable"] += 1
                continue
            if not isinstance(ip, dpkt.ip.IP):
                skip["non_ipv4"] += 1
                continue
            if ip.off & dpkt.ip.IP_OFFMASK:
                skip["fragment_not_first"] += 1
                continue
            l4 = ip.data
            sp = getattr(l4, "sport", 0) if ip.p in (6, 17) and not isinstance(l4, bytes) else 0
            dp = getattr(l4, "dport", 0) if ip.p in (6, 17) and not isinstance(l4, bytes) else 0
            raw = (ip.src, ip.dst, sp, dp, ip.p)
            hit = kid_of.get(raw)
            if hit is None:
                ks, d = key_string(socket.inet_ntoa(ip.src), sp, socket.inet_ntoa(ip.dst), dp, ip.p)
                hit = kid_of[raw] = (len(keys), d)
                keys.append(ks)
            kid.append(hit[0]); fwd.append(hit[1]); ts.append(t); iplen.append(ip.len)
            if n % 2_000_000 == 0:
                print(f"{n:,} packets", flush=True)
    # several raw tuples (both directions) share one key string: renumber by string
    uniq, inv = np.unique(np.array(keys, dtype=object), return_inverse=True)
    out = cache / "_cache_m5" / f"{day}_packets.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, kid=inv[np.frombuffer(kid, dtype=np.int64)], ts=np.frombuffer(ts),
             iplen=np.frombuffer(iplen, dtype=np.int64 if iplen.itemsize == 8 else np.int32),
             fwd=np.frombuffer(fwd, dtype=np.int8), keys=uniq.astype(str),
             skip=np.array([n, *skip.values()]), skip_names=np.array(["packets", *skip]))
    print(f"read {n:,} packets, kept {len(ts):,}, {len(uniq):,} keys; skipped {skip}; wrote {out}")


# ---------------------------------------------------------------------------
# compare (pandas, .venv)

def gap_split(kid, ts, T):
    """Packet conversations: same key, no gap over T. Returns order and conv id in order."""
    order = np.lexsort((ts, kid))
    k, s = kid[order], ts[order]
    new = np.r_[True, (k[1:] != k[:-1]) | (s[1:] - s[:-1] > T)]
    return order, np.cumsum(new) - 1


def match(p_kid, p_s, p_e, i_kid, i_s, i_e, tol):
    """Pairs (i, p) of instrument and packet conversations on the same key whose intervals
    overlap within tol. Packet conversations of one key are disjoint and sorted, so the
    overlapping ones form a contiguous run found by two binary searches."""
    o = np.lexsort((p_s, p_kid))
    pk, ps, pe = p_kid[o], p_s[o], p_e[o]
    base = max(np.max(p_e), np.max(i_e)) - min(np.min(p_s), np.min(i_s)) + 10 * tol + 1
    t0 = min(np.min(p_s), np.min(i_s)) - 5 * tol
    ce = pk * base + (pe - t0)
    cs = pk * base + (ps - t0)
    lo = np.searchsorted(ce, i_kid * base + (i_s - tol - t0), side="left")
    hi = np.searchsorted(cs, i_kid * base + (i_e + tol - t0), side="right")
    cnt = np.maximum(hi - lo, 0)
    ii = np.repeat(np.arange(len(i_s)), cnt)
    pp = o[np.concatenate([np.arange(a, b) for a, b in zip(lo[cnt > 0], hi[cnt > 0])])] \
        if cnt.any() else np.array([], dtype=np.int64)
    return ii, pp


def compare(day):
    import pandas as pd
    import instrument as I
    assert tuple(I.KEY_PROTOS) == KEY_PROTOS
    _, cache = data_root()
    z = np.load(cache / "_cache_m5" / f"{day}_packets.npz", allow_pickle=False)
    T = float(I.DEFAULT_T)
    order, cid = gap_split(z["kid"], z["ts"], T)
    pc = pd.DataFrame({"kid": z["kid"][order], "t": z["ts"][order], "b": z["iplen"][order],
                       "cid": cid}).groupby("cid").agg(
        kid=("kid", "first"), ps=("t", "min"), pe=("t", "max"), npk=("t", "size"), nb=("b", "sum"))
    keys = z["keys"]
    pc["key_str"] = keys[pc["kid"].to_numpy()]
    pc["proto"] = pc["key_str"].str.rsplit("|", n=1).str[1].astype(int)

    frozen = ROOT / "04_Results" / "instrument" / "CICIDS2017" / day / "conversations.parquet"
    ic = pd.read_parquet(frozen)
    arms = [c[2:] for c in ic.columns if c.startswith("n_") and c != "n_arms"]
    allk = pd.Index(np.unique(np.r_[pc["key_str"].to_numpy(), ic["key_str"].astype(str).to_numpy()]))
    p_kid = allk.get_indexer(pc["key_str"]).astype(np.int64)
    i_kid = allk.get_indexer(ic["key_str"].astype(str)).astype(np.int64)
    ii, pp = match(p_kid, pc["ps"].to_numpy(), pc["pe"].to_numpy(),
                   i_kid, ic["cs"].to_numpy(), ic["ce"].to_numpy(), TOL)

    # clock check on one-to-one matches: start offset should be near zero, not hours
    n_i = np.bincount(ii, minlength=len(ic))
    n_p = np.bincount(pp, minlength=len(pc))
    one = (n_i[ii] == 1) & (n_p[pp] == 1)
    off = ic["cs"].to_numpy()[ii[one]] - pc["ps"].to_numpy()[pp[one]]
    med = float(np.median(off)) if len(off) else float("nan")
    if not abs(med) < 60:
        sys.exit(f"median start offset {med:.1f} s: clocks disagree, stop")

    tcpudp = pc["proto"].isin([6, 17]).to_numpy()
    bucket = np.where(pc["npk"] == 1, "1 packet", np.where(pc["npk"] <= 3, "2 to 3", "4 or more"))
    rows = [("packets read", int(z["skip"][0])), *[(f"skipped {n}", int(v)) for n, v in
                                                   zip(z["skip_names"][1:], z["skip"][1:])],
            ("gap T s", T), ("overlap tolerance s", TOL), ("median start offset s (1:1)", med),
            ("packet conversations", len(pc)), ("packet conversations TCP or UDP", int(tcpudp.sum())),
            ("instrument conversations", len(ic)),
            ("instrument conv. matching 0 packet conv.", int((n_i == 0).sum())),
            ("instrument conv. matching 1 packet conv.", int((n_i == 1).sum())),
            ("instrument conv. matching 2+ packet conv. (merged)", int((n_i >= 2).sum())),
            ("packet conv. matching 0 instrument conv.", int((n_p == 0).sum())),
            ("packet conv. matching 1 instrument conv.", int((n_p == 1).sum())),
            ("packet conv. matching 2+ instrument conv. (split)", int((n_p >= 2).sum())),
            ("one-to-one pairs", int(one.sum()))]
    summary = pd.DataFrame(rows, columns=["item", "value"])

    # coverage of each release: packet conversations it holds at least one record of
    cov_rows = []
    for a in arms + ["any"]:
        has = (ic[f"n_{a}"].to_numpy() > 0) if a != "any" else np.ones(len(ic), bool)
        hit = np.zeros(len(pc), bool)
        hit[pp[has[ii]]] = True
        for scope, m in [("all", np.ones(len(pc), bool)), ("TCP or UDP", tcpudp),
                         *[(f"TCP or UDP, {b}", tcpudp & (bucket == b))
                           for b in ("1 packet", "2 to 3", "4 or more")]]:
            cov_rows.append({"release": a, "scope": scope, "packet_conversations": int(m.sum()),
                             "covered": int((hit & m).sum()),
                             "share": float((hit & m).sum() / m.sum()) if m.any() else float("nan")})
    cov = pd.DataFrame(cov_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT / "summary.csv", index=False)
    cov.to_csv(OUT / "coverage.csv", index=False)
    print(summary.to_string(index=False))
    print(cov[cov["scope"].isin(["TCP or UDP", "TCP or UDP, 4 or more"])].round(4).to_string(index=False))


# ---------------------------------------------------------------------------

def selftest():
    kid = np.array([0, 0, 0, 1, 1, 0])
    ts = np.array([0.0, 10.0, 40.0, 5.0, 6.0, 41.0])
    order, cid = gap_split(kid, ts, 15.0)
    assert cid.tolist() == [0, 0, 1, 1, 2, 2], cid  # key 0: {0,10}, {40,41}; key 1: {5,6}
    assert key_string("10.0.0.2", 80, "10.0.0.1", 5000, 6) == ("10.0.0.1:5000|10.0.0.2:80|6", False)
    assert key_string("1.1.1.1", 9, "2.2.2.2", 9, 1)[0] == "1.1.1.1:0|2.2.2.2:0|1"
    # packet convs: key 0 [0,10] and [40,41]; key 1 [5,6]
    p_kid, p_s, p_e = np.array([0, 0, 1]), np.array([0.0, 40.0, 5.0]), np.array([10.0, 41.0, 6.0])
    # instrument convs: spans both key 0 convs (merge), matches key 1, matches nothing on key 2
    i_kid, i_s, i_e = np.array([0, 1, 2]), np.array([1.0, 5.5, 0.0]), np.array([40.5, 7.0, 9.0])
    ii, pp = match(p_kid, p_s, p_e, i_kid, i_s, i_e, 2.0)
    assert sorted(zip(ii.tolist(), pp.tolist())) == [(0, 0), (0, 1), (1, 2)], (ii, pp)
    print("selftest passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["read", "compare", "selftest"])
    ap.add_argument("--day", default=DAY, choices=[DAY])
    a = ap.parse_args()
    {"read": lambda: read(a.day), "compare": lambda: compare(a.day), "selftest": selftest}[a.what]()
