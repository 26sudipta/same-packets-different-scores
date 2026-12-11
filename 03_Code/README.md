# Code

## What is here

| Path | What it is |
|---|---|
| `reconstruction_agreement.py` | New. Measures agreement between the three CICIDS2017 reconstructions. Produced every number in the gap analysis. Runs in about thirty seconds a day |
| `releases.py` | New, Phase 2. Registry of all nine flow releases and one loader per release: five tuple, UTC start time, own label. Every later script should read data through `load_keys()` |
| `inventory.py` | New, step 2.9. Writes `04_Results/release_inventory.csv` and `release_label_counts.csv` |
| `compare_counts.py` | New, step 2.10. Checks counts against published figures, writes `04_Results/count_check.csv` |
| `clock_check.py` | New, step 2.11. Lines up attack windows across arms, writes `04_Results/release_clock.csv` and `release_clock_summary.csv` |
| `conference_src/` | The conference paper's pipeline, twenty one scripts. Kept for reuse. Do not edit in place; copy what you need |
| `conference_runbooks/` | The RUN_E1 to RUN_SHAP markdown files, plus `requirements.txt`. These explain how each experiment was invoked |

## Dataset paths

The datasets are not in this folder. They are large and live in a separate mounted folder.

```
<Research folder>/Datasets/
├── CICIDS2017_Original_LabelledFlows/     8 files, has the five tuple and timestamps
├── CICIDS2017_Original_ML_CSVs/           8 files, NO five tuple, features only
├── CICIDS2017_Corrected_WTMC2021/         5 files, one per weekday
└── LYCOS-IDS2017_GitHubMirror/
    ├── pcap_lycos/                        5 files, ships UNLABELLED (label = NeedLabel)
    ├── labelling.py                       assigns labels from the attack schedule
    ├── create_datasets.py                 builds train/crossval/test parquet
    └── cicids2017/csv_files/              zipped copies of the CIC originals
```

Set `DATA` at the top of `reconstruction_agreement.py` to your Datasets path before running.

Phase 2 (26 October 2026) added six folders: `BCCC_CIC_IDS2017`, `CRiSIS2022_RPD`, `NFS2023_nTE`,
`NFS2023_TE`, `UNSW_NB15_Original` and `NF_UNSW_NB15_v3`, and labelled LYCOS into
`LYCOS-IDS2017_GitHubMirror/lycos-ids2017/`. `releases.py` holds every path, and
`Datasets/README.md` holds sources, sizes and quirks.

Run order for Phase 2 outputs, from the workspace root:

```
.venv/bin/python 03_Code/inventory.py
.venv/bin/python 03_Code/compare_counts.py
.venv/bin/python 03_Code/clock_check.py
```

Phase 3 (26 October 2026), the measurement instrument:

| Path | What it is |
|---|---|
| `instrument.py` | Definitions: conversation key and gap rule, ground truth (LYCOS schedule, UNSW GT file), N-way pairing, grouped and random splits |
| `build_instrument.py` | Builds and freezes one benchmark day: `04_Results/instrument/<bench>/<day>/` (parquet, gitignored) and the CSV summaries in `04_Results/phase3/<table>/` |
| `conv_scoring.py` | Flow and conversation level macro-F1 through one code path (rules any, majority, bytes) |
| `metrics_macro_f1.py` | Copy of `conference_src/macro_f1.py` |
| `gap_sweep.py` | Conversation counts per class for T in 5, 15, 30, 60, 120, 300 s |
| `hand_check.py` | Prints the hand check cases and writes the test fixtures |
| `unsw_clock_offset.py` | NF-v3 start minus original `Stime`, the evidence for the rounding rule |
| `phase3_summary.py` | Joins the per day CSVs into `04_Results/phase3/all_*.csv` and `phase3_overview.csv` |
| `tests/test_instrument.py` | Unit tests, including the hand check decisions |

Everything regenerates with one script, from the workspace root (about 25 minutes with the load
cache in `Datasets/_cache_phase3/`, longer without it):

```
bash 03_Code/run_phase3.sh
```

## M5 checks of the alignment (supervisor feedback, 2 December 2026)

| Path | What it is |
|---|---|
| `m5_pcap.py` | Conversations built from the Wednesday pcap with the instrument's rule, matched to the frozen conversations. `read` runs in `.venv-m6` (dpkt) and writes `Datasets/_cache_m5/` (IP addresses, not published); `compare` writes `04_Results/revision/m5_pcap/`; `selftest` |
| `feedback_alignment_audit.py` | Draws 300 stratified conversations, re-derives each from the stored records, flags them for review and writes a blank review sheet. Output `04_Results/revision/alignment_audit/`; `private/` holds IP addresses and is ignored by git |
| `revision_referee.py` | Two checks from the 7 December 2026 referee report, read from stored predictions and split flags (nothing trained): lost multiclass votes per arm, model, seed and class, and the overlap of the seed 0 tuning set with each seed's test set. Needs `NIDS_CACHE_ROOT=<Datasets>/_cache_w2`. Output `04_Results/revision/referee/` |

## Instrument as a command line tool

| Path | What it is |
|---|---|
| `flowalign.py` | Wraps `instrument.py` and `releases.py` unchanged: `align` (conversations, record pairs and 1:1, n:1, 1:n, n:m, a_only, b_only counts for the release files you give it), `selftest`, `manifest` and `verify` (SHA-256 lists), `fetch` (one published CRiSIS-2022 label file, checked by the repository's blob id and, where listed, the SHA-256 of `04_Results/freeze/input_hashes.csv`) |
| `flowalign_fixture/` | Synthetic three release fixture, expected output and its README with the commands |
| `check_flowalign.py` | Runs `align` on every UNSW-NB15 release file and compares it with the frozen instrument: same records, each in the same conversation with the same direction flag, and the same record pairs. Writes `04_Results/revision/flowalign_check.csv`; a step of `run_all.sh`. On 2 Dec 2026: 2,025,711 conversations, 8,445,709 records and 5,857,499 pairs, no difference |
| `tests/test_flowalign.py` | The fixture, and `verify --data` on OK, missing, changed, `.git` and symlinked entries |

```
.venv/bin/python 03_Code/flowalign.py selftest
.venv/bin/python 03_Code/flowalign.py verify --data DATASETS
.venv/bin/python 03_Code/flowalign.py fetch --list
.venv/bin/python 03_Code/flowalign.py fetch crisis2022/Exp_RPD/Monday --dest DIR --dry-run
```

No label or ground truth is applied; that needs the benchmark side files and stays in
`build_instrument.py`.

### Getting the data

The releases may not be redistributed (`00_Plan/Phase10_Dataset_Licences.md`), so they are
downloaded from their producers, laid out under one folder (`NIDS_DATA`, folder names in
`releases.py`) and checked with `flowalign.py verify --data`. That compares every file with the
SHA-256 the freeze recorded (`04_Results/freeze/input_hashes.csv`), skipping the `.git` internals
of the authors' repositories, which differ between clones. Only CRiSIS-2022 is fetched by script
(`fetch`); the others need a form, a login or a click on the producer's page.

| Release | Producer's page (read 29 Oct 2026) |
|---|---|
| CICIDS2017, original flows | unb.ca/cic/datasets/ids-2017.html |
| WTMC-2021 | intrusion-detection.distrinet-research.be/WTMC2021/ |
| CRiSIS-2022 | gitlab.inria.fr/mlanvin/crisis2022 (`flowalign.py fetch`) |
| LYCOS-IDS2017 | lycos-ids.univ-lemans.fr |
| NFS-2023-nTE and TE | github.com/FlowFrontiers/CyberML-DataQuality, commit 473574a |
| BCCC-CIC-IDS2017 | yorku.ca/research/bccc/, page "intrusion-detection-dataset-bccc-cic-ids2017" |
| UNSW-NB15 | research.unsw.edu.au/projects/unsw-nb15-dataset |
| NF-UNSW-NB15-v3 | UQ eSpace record UQ:6e0eda1 |
| CIC-UNSW-NB15 | unb.ca/cic/datasets/cic-unsw-nb15.html |

On the laptop's Datasets folder on 2 Dec 2026, 370 of 423 hashed inputs match and none differs.
The 53 missing files are read by no script: documentation (PDFs, feature lists, README files,
bag manifests), the LYCOS `pcap_lycos/` CSVs and `.xls` sheets, our own download logs and zips,
and the UNSW event list. A user without them sees them reported as MISSING.

## What the previous pipeline gives you

The conference scripts are worth reading before writing anything new, because most of what the journal
paper needs already exists in some form.

- `preprocessing.py`, `splits.py`, `train_eval.py`: the small shared utilities.
- `run_e1_baseline.py` through `run_e4_group.py`: the four experiments. `run_e4_group.py` holds the
  group by five tuple split logic, which is the direct ancestor of the conversation key this paper
  needs.
- `eval_metrics*.py`, `eval_perclass.py`, `macro_f1.py`: metric computation. Read `macro_f1.py`
  carefully, its header comment still refers to Eq. (2) when the paper renumbered it to Eq. (1).
- `bootstrap_ci_e4.py`: cluster bootstrap over conversation groups, B = 1000.
- `wilcoxon_perclass.py`: the by class signed rank test.
- `run_shap_e4.py`, `shap_analysis.py`: the SHAP work.
- `make_fig_*.py`: figure generation.
- `reconcile_table1.py`: the script that re-derived every table number from the CSVs. The journal paper
  needs its own version of this and it is what makes rule 4 enforceable.

## Known issues carried over

- Three pandas API bugs in the LYCOS scripts were found and fixed during the conference project: a
  missing unzip step, `DataFrame.append` removed in pandas 2.0, and positional `Series[int]` indexing
  removed in pandas 3.0. If you re-clone LYCOS fresh, expect to fix them again.
- `conference_src/__pycache__` was not copied.
- The `venv`, the cached `.pkl` and `.npz` intermediates and the raw data were not copied. They total
  about 13 GB and are all regenerable.

## Conventions for new code

- Results go to CSV. Never print a number you intend to put in the paper.
- Fix seeds. Log versions. Write the invocation into a runbook file as you go.
- One script regenerates every number in the manuscript. Build that script early, not at the end.

## Phase 5 (RQ2, invariance)

- `run_phase5.sh data|tune|grid|analysis`: the whole Phase 5 pipeline, one stage at a time.
- `features.py`: model features per arm (identifiers, addresses, ports, timestamps and labels dropped).
- `phase5_data.py`: per arm tables on a conversation subsample shared by all arms.
- `phase5_grid.py`: tuning and the 330 cell grid, checkpointed per cell.
- `phase5_analysis.py`: variance shares, Kendall's W, cluster bootstrap, H2 judgement.
- `phase5_sanity.py`: recount of three random result rows from the predictions.
- `phase5_repro.sh`: reruns three cells and checks the predictions are identical.
- `phase5_progress.py`: progress of a running grid.
- `phase5_te_check.py`: why NFS-2023 TE scores near 0.667 for several classes.
- `tests/test_phase5.py`: unit tests for the shares, Kendall's W and the bootstrap weights.

## M6, controlled re-extraction of Wednesday (revision weeks 4 to 6)

- `m6_fetch_pcap.sh`: downloads the Wednesday pcap and checks it against CIC's MD5.
- `m6_extract.py` (needs `.venv-m6`, `requirements-m6.txt`): prep (editcap, reordercap) and the
  runs A0, A1, K1, K2, K3 with NFStream 6.5.4; writes `Datasets/M6_<run>/Wednesday.csv` and a
  manifest. A0 and A1 are checked against the published NFS-2023 counts.
- `releases.M6_RELEASES`: the five runs as arms `m6_a0` to `m6_k3`, kept out of `RELEASES` so the
  inventory and clock check outputs stay frozen.
- `m6_grid.py map|hand|table|run|summary` (main `.venv`): the runs through the frozen Wednesday
  instrument as non-defining arms, twenty hand check cases per K run, tables on the frozen
  subsample, the grid (3 models, 2 splits, 5 seeds, nfs2023_nte's tuned settings) and
  `04_Results/revision/m6/results.csv`. Reference arm `nte_wed` = nfs2023_nte's Wednesday rows.
  Hand check decisions: `00_Plan/M6_Hand_Check.md`.
