# flowalign fixture

Synthetic flow records for `03_Code/flowalign.py`. Nothing here comes from a real capture. The
addresses are from the documentation ranges 192.0.2.0/24 and 198.51.100.0/24 (RFC 5737), and the
rows were written by hand, so the folder can be redistributed with the code.

Three files, each in the published format of its release (read by the release's loader in
`releases.py`), with three different clocks: `lycos_synth.csv` (UTC microseconds),
`nfs2023_nte_synth.csv` (UTC milliseconds), `wtmc2021_synth.csv` (CEST, whole seconds, 12 hour
clock). All describe the same five conversations of 4 July 2017, 12:00 UTC onwards:

| Conversation | What it exercises | lycos | nfs2023_nte | wtmc2021 |
|---|---|---|---|---|
| 0 TCP 192.0.2.10:40001 to 198.51.100.5:80 | the plain case, three clocks | 1 | 1 | 1 |
| 1 same key, 390 s later | one key, two conversations (gap above T = 15 s); absent from wtmc2021 | 1 | 1 | 0 |
| 2 UDP 192.0.2.11:53000 to 198.51.100.53:53 | nfs2023_nte reports it from the responder (reversed) | 1 | 1 | 1 |
| 3 TCP 192.0.2.12:41000 to 198.51.100.6:443, 120 s | split by the exporters' 60 s active timeout: 1:n and n:m | 1 | 2 | 2 |
| 4 ICMP 192.0.2.13 to 198.51.100.7 | ports forced to 0; absent from nfs2023_nte | 1 | 0 | 1 |

`expected/` holds what `flowalign.py align` must write for these three files with T = 15:
`conversations.csv`, `pairs.csv`, `pair_summary.csv`. The expected files were derived by hand from
the rules in `instrument.py` (key, gap rule, clock resolutions, pairing ranks), not copied from a
run. A mismatch is therefore either a mistake in the hand derivation or a change in the
instrument; `flowalign.py selftest` prints the differing lines.

`SHA256SUMS` lists the inputs and the expected files (this README is left out so that it can be
edited). Write it once with `flowalign.py manifest 03_Code/flowalign_fixture`, after the first
passing selftest, and check it with `flowalign.py verify`.

Commands, from the workspace root (`.venv/bin/python` as in the other scripts):

```
.venv/bin/python 03_Code/flowalign.py selftest
.venv/bin/python 03_Code/flowalign.py verify 03_Code/flowalign_fixture/SHA256SUMS
.venv/bin/python 03_Code/flowalign.py align \
    --arm lycos=03_Code/flowalign_fixture/lycos_synth.csv \
    --arm nfs2023_nte=03_Code/flowalign_fixture/nfs2023_nte_synth.csv \
    --arm wtmc2021=03_Code/flowalign_fixture/wtmc2021_synth.csv \
    --out /tmp/flowalign_demo
```

`align` also writes `records.csv` (every record with its conversation and reversed flag) and
`run.json` (settings, input hashes, package versions).
