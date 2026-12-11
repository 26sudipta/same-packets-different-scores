# Results

## Layout

`conference_results/` holds the 83 CSV outputs of the conference paper's E1 to E4 runs, plus the SHAP,
bootstrap and Wilcoxon outputs. Kept because the journal paper's decomposition compares against them.
Treat as read only.

New results go in this directory, in subfolders by experiment. Suggested naming, following the
convention that already worked: `j1_agreement/`, `j2_decomposition/`, `j3_conversation_unit/`,
`j4_evaluability/`, `j5_log_probe/`.

## What was left behind

The cached intermediates from the conference runs were not copied: `cleaned_*.pkl`,
`*_prepped_arrays_full.npz` and similar, about 13 GB in total with the raw data and the virtual
environment. All of it is regenerable from the scripts in `03_Code/conference_src/`.

## Rules

- Every number that reaches the manuscript comes from a CSV in this directory, written by a script in
  `03_Code/`. Nothing is retyped by hand.
- Build the equivalent of `reconcile_table1.py` early. It is the script that re-derives every table
  cell from the CSVs, and it is what makes the sanity gate cheap enough to actually run.
- When you freeze results, regenerate everything from raw data in one run and record the date in
  `PROGRESS_LOG.md`.
