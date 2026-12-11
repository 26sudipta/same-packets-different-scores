# Week 3 hand check (gate 3)

## Conversation aggregation, CICIDS2017 cic_original (multi-record conversations)

conversation 400022923 (ddos, 2 records): records

```
    f:dur  f:fwd_pkts  f:bwd_pkts  f:fwd_bytes  f:bwd_bytes  f:syn  f:fin  f:iat_mean
 369135.0         3.0         6.0         26.0      11601.0    0.0    0.0   46141.875
3535218.0         4.0         0.0         24.0          0.0    0.0    0.0 1178406.000
```
aggregate: dur 3.90435e+06, fwd_pkts 7, bwd_pkts 6, fwd_bytes 50, bwd_bytes 11601, syn 0, fin 0, iat_mean 354941 (re-derived: equal)

conversation 400033188 (ddos, 2 records): records

```
    f:dur  f:fwd_pkts  f:bwd_pkts  f:fwd_bytes  f:bwd_bytes  f:syn  f:fin    f:iat_mean
1411122.0         3.0         5.0         26.0      11607.0    0.0    0.0 201588.859375
4686249.0         1.0         7.0          6.0         42.0    0.0    0.0 669464.125000
```
aggregate: dur 6.09737e+06, fwd_pkts 4, bwd_pkts 12, fwd_bytes 32, bwd_bytes 11649, syn 0, fin 0, iat_mean 435526 (re-derived: equal)

conversation 400255396 (ddos, 2 records): records

```
     f:dur  f:fwd_pkts  f:bwd_pkts  f:fwd_bytes  f:bwd_bytes  f:syn  f:fin  f:iat_mean
  106482.0         3.0         6.0         26.0      11607.0    0.0    0.0    13310.25
81170616.0         9.0         4.0         62.0      11601.0    0.0    0.0  6764218.00
```
aggregate: dur 8.12771e+07, fwd_pkts 12, bwd_pkts 10, fwd_bytes 88, bwd_bytes 23208, syn 0, fin 0, iat_mean 4.06385e+06 (re-derived: equal)

conversation 300020347 (web_bruteforce, 2 records): records

```
    f:dur  f:fwd_pkts  f:bwd_pkts  f:fwd_bytes  f:bwd_bytes  f:syn  f:fin  f:iat_mean
8710256.0         4.0         4.0        383.0        370.0    0.0    0.0  1244322.25
     75.0         1.0         1.0          0.0          0.0    0.0    0.0       75.00
```
aggregate: dur 8.71033e+06, fwd_pkts 5, bwd_pkts 5, fwd_bytes 383, bwd_bytes 370, syn 0, fin 0, iat_mean 1.08879e+06 (re-derived: equal)

conversation 400228093 (ddos, 2 records): records

```
     f:dur  f:fwd_pkts  f:bwd_pkts  f:fwd_bytes  f:bwd_bytes  f:syn  f:fin  f:iat_mean
  578915.0         3.0         6.0         26.0      11607.0    0.0    0.0   72364.375
78484880.0         8.0         4.0         56.0      11607.0    0.0    0.0 7134989.000
```
aggregate: dur 7.90638e+07, fwd_pkts 11, bwd_pkts 10, fwd_bytes 82, bwd_bytes 23214, syn 0, fin 0, iat_mean 4.16125e+06 (re-derived: equal)

conversation 2585 (benign, 3 records): records

```
   f:dur  f:fwd_pkts  f:bwd_pkts  f:fwd_bytes  f:bwd_bytes  f:syn  f:fin  f:iat_mean
     3.0         2.0         0.0         12.0          0.0    0.0    0.0         3.0
429820.0        21.0        20.0       1234.0      20652.0    0.0    0.0     10745.5
 15176.0         2.0         1.0         12.0          0.0    0.0    0.0      7588.0
```
aggregate: dur 444999, fwd_pkts 25, bwd_pkts 21, fwd_bytes 1258, bwd_bytes 20652, syn 0, fin 0, iat_mean 10348.8 (re-derived: equal)

conversation 337361 (benign, 2 records): records

```
    f:dur  f:fwd_pkts  f:bwd_pkts  f:fwd_bytes  f:bwd_bytes  f:syn  f:fin  f:iat_mean
6055579.0         3.0         1.0         12.0          0.0    0.0    0.0 2018526.375
     59.0         1.0         1.0        187.0          6.0    0.0    0.0      59.000
```
aggregate: dur 6.05564e+06, fwd_pkts 4, bwd_pkts 2, fwd_bytes 199, bwd_bytes 6, syn 0, fin 0, iat_mean 1.51391e+06 (re-derived: equal)

conversation 100005949 (benign, 3 records): records

```
    f:dur  f:fwd_pkts  f:bwd_pkts  f:fwd_bytes  f:bwd_bytes  f:syn  f:fin  f:iat_mean
5482259.0         7.0         4.0        635.0        168.0    0.0    0.0  548225.875
   5860.0         3.0         0.0         31.0          0.0    0.0    0.0    2930.000
      1.0         2.0         0.0          0.0          0.0    0.0    1.0       1.000
```
aggregate: dur 5.48812e+06, fwd_pkts 12, bwd_pkts 4, fwd_bytes 666, bwd_bytes 168, syn 0, fin 1, iat_mean 422163 (re-derived: equal)

conversation 400344252 (benign, 2 records): records

```
      f:dur  f:fwd_pkts  f:bwd_pkts  f:fwd_bytes  f:bwd_bytes  f:syn  f:fin  f:iat_mean
116494208.0        44.0        49.0       4623.0      58678.0    0.0    0.0 1266241.375
       36.0         3.0         1.0         43.0          6.0    0.0    0.0      12.000
```
aggregate: dur 1.16494e+08, fwd_pkts 47, bwd_pkts 50, fwd_bytes 4666, bwd_bytes 58684, syn 0, fin 0, iat_mean 1.22626e+06 (re-derived: equal)

conversation 400285977 (benign, 2 records): records

```
   f:dur  f:fwd_pkts  f:bwd_pkts  f:fwd_bytes  f:bwd_bytes  f:syn  f:fin  f:iat_mean
488118.0         3.0         4.0        442.0        872.0    0.0    0.0     81353.0
 20694.0         2.0         0.0         12.0          0.0    0.0    0.0     20694.0
```
aggregate: dur 508812, fwd_pkts 5, bwd_pkts 4, fwd_bytes 454, bwd_bytes 872, syn 0, fin 0, iat_mean 72687.4 (re-derived: equal)

## Episode held-out split, UNSW-NB15 seed 0

- 2015-01-22 episode 1062: reconnaissance, 8 conversations, hosts 175.45.176.3 and 149.171.126.17, 1421927533 to 1421928503 s, train as a whole
- 2015-02-18 episode 2846: fuzzers, 44 conversations, hosts 175.45.176.0 and 149.171.126.15, 1424239206 to 1424239260 s, train as a whole
- 2015-02-18 episode 5957: reconnaissance, 5 conversations, hosts 175.45.176.0 and 149.171.126.17, 1424241741 to 1424242343 s, test as a whole
- 2015-02-18 episode 1156: dos, 1 conversations, hosts 175.45.176.3 and 149.171.126.14, 1424253052 to 1424253052 s, train as a whole
- 2015-02-18 episode 946: dos, 2 conversations, hosts 175.45.176.3 and 149.171.126.13, 1424220420 to 1424220447 s, train as a whole
- 2015-02-18 episode 5095: reconnaissance, 5 conversations, hosts 175.45.176.3 and 149.171.126.11, 1424228611 to 1424229050 s, train as a whole
- 2015-02-18 episode 1375: dos, 4 conversations, hosts 175.45.176.0 and 149.171.126.16, 1424258277 to 1424258702 s, train as a whole
- 2015-02-18 episode 7516: worms, 1 conversations, hosts 175.45.176.0 and 149.171.126.13, 1424237096 to 1424237096 s, train as a whole
- 2015-02-18 episode 2646: fuzzers, 49 conversations, hosts 175.45.176.1 and 149.171.126.11, 1424234597 to 1424234716 s, train as a whole
- 2015-02-18 episode 1720: dos, 3 conversations, hosts 175.45.176.1 and 149.171.126.18, 1424223932 to 1424224038 s, train as a whole

## Conversation aggregation, more arms (added 1 Dec, second session)

Re-derived from the release's own column names, not through per_conversation().

- nfs2023_te conversation 122829 (benign, 2 records): fwd_pkts 6, bwd_pkts 5, fwd_bytes 1468, bwd_bytes 860, syn 2, dur 11040, iat_max 10136, iat_min 0 (equal)
- nfs2023_te conversation 338110 (benign, 2 records): fwd_pkts 28, bwd_pkts 21, fwd_bytes 2871, bwd_bytes 1756, syn 2, dur 100657, iat_max 10008, iat_min 0 (equal)
- nfs2023_te conversation 400144313 (ddos, 2 records): fwd_pkts 8, bwd_pkts 7, fwd_bytes 500, bwd_bytes 11997, syn 2, dur 8978, iat_max 7219, iat_min 0 (equal)
- lycos conversation 163061 (benign, 2 records): fwd_pkts 2, bwd_pkts 2, fwd_bytes 104, bwd_bytes 246, syn 0, dur 32425, iat_max 31717, iat_min 708 (equal)
- lycos conversation 207850 (benign, 2 records): fwd_pkts 2, bwd_pkts 2, fwd_bytes 156, bwd_bytes 285, syn 0, dur 150643, iat_max 119615, iat_min 31028 (equal)
- lycos conversation 400177982 (ddos, 2 records): fwd_pkts 6, bwd_pkts 9, fwd_bytes 40, bwd_bytes 23190, syn 4, dur 1.27166e+06, iat_max 894342, iat_min 5 (equal)
- bccc2017 conversation 58595 (benign, 2 records): fwd_pkts 11, bwd_pkts 7, fwd_bytes 968, bwd_bytes 3890, syn 2, dur 0.195691, iat_max 0.0420711, iat_min 2.86102e-06 (equal)
- bccc2017 conversation 308530 (benign, 2 records): fwd_pkts 22, bwd_pkts 28, fwd_bytes 176, bwd_bytes 438, syn 4, dur 0.144811, iat_max 0.0763531, iat_min 0 (equal)
- bccc2017 conversation 300101048 (benign, 2 records): fwd_pkts 23, bwd_pkts 21, fwd_bytes 2724, bwd_bytes 4585, syn 2, dur 116.014, iat_max 1.49935e+09, iat_min 2.86102e-06 (equal)
- wtmc2021 conversation 162065 (benign, 2 records): fwd_pkts 2, bwd_pkts 2, fwd_bytes 103, bwd_bytes 356, syn 0, dur 522086, iat_max 461162, iat_min 60924 (equal)
- wtmc2021 conversation 208765 (benign, 2 records): fwd_pkts 3, bwd_pkts 3, fwd_bytes 149, bwd_bytes 480, syn 0, dur 1.29104e+07, iat_max 1.26898e+07, iat_min 24214 (equal)
- wtmc2021 conversation 400157759 (ddos, 2 records): fwd_pkts 15, bwd_pkts 12, fwd_bytes 40, bwd_bytes 23190, syn 4, dur 5.13686e+06, iat_max 3.98387e+06, iat_min 3 (equal)

12 of 12 equal.

