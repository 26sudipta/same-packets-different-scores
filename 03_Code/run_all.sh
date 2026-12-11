#!/bin/bash
# Step 9.4, the freeze: every result of Phases 2 to 8, the paper's tables and figures and the
# unit tests, from the raw releases, in one run. From the workspace root of a clean clone:
#
#   NIDS_CACHE_ROOT=$PWD/_freeze_cache setsid nohup systemd-inhibit --what=sleep:idle \
#       bash 03_Code/run_all.sh > /dev/null 2>&1 &
#   watch -n 30 bash 03_Code/freeze_progress.sh
#
# NIDS_CACHE_ROOT must name an empty folder, so that no cache of an earlier run is read
# (03_Code/releases.py). The raw releases are read from NIDS_DATA (default: the Datasets folder
# in releases.py). At the first start 03_Code/freeze_clear.py removes every committed result
# (04_Results, 05_Paper/tables, 05_Paper/figures, apart from a short list of fixed inputs and
# records), so that each one is written again by this run; it refuses unless the checkout is a
# fresh clone with no change. The last step checks that every removed file was written again.
# A restart after a failure skips the steps already done (04_Results/freeze/steps/). One heavy
# job at a time: peak memory is about 8.5 GB (Phase 8 R3). About 12 hours on the laptop
# (i5-11300H, 14 GB) for Phases 2 to 9 in run 3; Phase 11, the revision and M6 steps (added 2 Dec
# 2026) and the referee steps (added 8 Dec 2026, about 5 hours of tuning and refitting on 8 Dec)
# were never timed as one run, so expect well over a day.
# Since 2 Dec 2026 the clone also needs .venv-m6 (03_Code/requirements-m6.txt), editcap and
# reordercap (wireshark-common), the Wednesday pcap in Datasets/M6_pcap/original, LaTeX for the
# paper step, and about 30 GB free: M6 prep holds about 13 GB of temporary files.
cd "$(dirname "$0")/.."
set -u
PY=.venv/bin/python
F=04_Results/freeze
mkdir -p $F/steps $F/logs
LOG=$F/run.log
say() {
  echo "$(date '+%F %T') $*" >> $LOG
  case "$*" in FAILED*) notify-send -u critical "Freeze run" "$*" 2> /dev/null ;; esac
}
# The run gives way to other work on the laptop (asked 9 Dec 2026): each step runs at the lowest
# CPU priority and a low disk priority, so it takes the whole machine only when nothing else wants
# it, and with oom_score_adj 1000, so earlyoom (which otherwise prefers chrome and code) ends the
# step, not another app, when memory runs out. A step killed by a signal waits until MEM_NEED_MB
# is available and runs again, up to MAX_TRIES tries. This shell keeps the default score, so a
# kill never ends the run itself. No result depends on speed: no reported number is a timing.
MEM_NEED_MB=${MEM_NEED_MB:-9000}   # peak about 8.5 GB (Phase 8 R3), plus a margin
MAX_TRIES=10                       # kills while other apps need the memory are expected now
mem_mb() { awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo; }
wait_mem() {
  [ "$(mem_mb)" -ge $MEM_NEED_MB ] && return 0
  say "waiting for $MEM_NEED_MB MB of free memory (now $(mem_mb) MB)"
  until [ "$(mem_mb)" -ge $MEM_NEED_MB ]; do sleep 60; done
  say "memory free ($(mem_mb) MB), going on"
}
step() {   # name, then the command; any failure other than a kill stops the run
  local n=$1; shift
  [ -f $F/steps/$n.done ] && return 0
  local try rc t0
  for try in $(seq $MAX_TRIES); do
    say "start $n"
    t0=$(date +%s)
    nice -n 19 ionice -c 2 -n 7 choom -n 1000 -- "$@" > $F/logs/$n.log 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
      echo $(( $(date +%s) - t0 )) > $F/steps/$n.done
      say "done $n ($(( $(date +%s) - t0 )) s)"
      return 0
    fi
    if [ $rc -le 128 ] || [ $try -eq $MAX_TRIES ]; then break; fi
    say "KILLED $n (signal $(( rc - 128 )), try $try of $MAX_TRIES)"
    wait_mem
  done
  say "FAILED $n (see $F/logs/$n.log)"
  exit 1
}

if [ ! -f $F/start_time ]; then
  [ -n "${NIDS_CACHE_ROOT:-}" ] || { echo "set NIDS_CACHE_ROOT to an empty folder" >&2; exit 2; }
  mkdir -p "$NIDS_CACHE_ROOT"
  if [ -n "$(ls -A "$NIDS_CACHE_ROOT")" ]; then
    echo "the cache folder is not empty; this would not be a clean run" >&2; exit 2
  fi
  # every committed result goes, so that this run writes each one again (checkpoints included)
  $PY 03_Code/freeze_clear.py > $F/logs/clear.log 2>&1 || { cat $F/logs/clear.log >&2; exit 2; }
  date +%s > $F/start_time
  echo "$NIDS_CACHE_ROOT" > $F/cache_root
fi
export NIDS_CACHE_ROOT=$(cat $F/cache_root)
DATA=$($PY -c 'import sys; sys.path.insert(0, "03_Code"); import releases as R; print(R.DATA)')
say "run_all.sh at commit $(git rev-parse --short HEAD), data $DATA, caches $NIDS_CACHE_ROOT"
# no memory wait at a start: a step too big for the memory now is killed and waits, as above

# Environment and inputs
step env        bash -c "$PY --version; uv pip freeze --python $PY; git rev-parse HEAD; git status --short"
step hashes     $PY 03_Code/freeze_hashes.py
# M6 (revision weeks 4 to 6): the Wednesday re-extraction from the pcap, first, because prep holds
# about 13 GB of temporary files before the caches grow. The CSVs the grid used are copied once to
# Datasets/M6_before_freeze, never overwritten; each new CSV must hold the same rows (any order).
PY6=.venv-m6/bin/python
step m6_backup  bash -c 'B="$1/M6_before_freeze"; [ -d "$B" ] && exit 0; mkdir "$B" && for r in A0 A1 K1 K2 K3; do cp -a "$1/M6_$r" "$B/"; done' _ "$DATA"
step m6_selftest $PY6 03_Code/m6_extract.py selftest
step m6_prep    $PY6 03_Code/m6_extract.py prep
for r in A0 A1 K1 K2 K3; do
  step m6_run_$r     $PY6 03_Code/m6_extract.py run $r
  step m6_compare_$r $PY6 03_Code/m6_extract.py compare $r --against "$DATA/M6_before_freeze"
done
# Phase 2, release inventory and checks
step p2_inventory $PY 03_Code/inventory.py
step p2_counts    $PY 03_Code/compare_counts.py
step p2_clock     $PY 03_Code/clock_check.py
# Phase 3, the instrument (also runs the unit tests)
step p3         bash 03_Code/run_phase3.sh
# flowalign, the command line tool, against the frozen UNSW-NB15 instrument (needs Phase 3)
step flowalign_check $PY 03_Code/check_flowalign.py
# M5: conversations re-derived from the Wednesday pcap, matched to the frozen instrument (after p3)
step m5_pcap_selftest $PY 03_Code/m5_pcap.py selftest
step m5_pcap_read     $PY6 03_Code/m5_pcap.py read
step m5_pcap_compare  $PY 03_Code/m5_pcap.py compare
# M5: semi-automated audit of 300 stratified cases; the review sheets under private/ are not regenerated
step m5_audit         $PY 03_Code/feedback_alignment_audit.py
step m5_audit_review  $PY 03_Code/feedback_alignment_audit.py --summarise-review 04_Results/revision/alignment_audit/review_verdicts_2Dec2026.csv
# Phase 4, RQ1 (agreement, Figure 1, RQ1 tables)
# (make_numbers.py runs once at the end, when every result it reads exists)
step p4         env PHASE4_NUMBERS=0 bash 03_Code/run_phase4.sh
# Phase 5, RQ2 (the same commands as run_phase5.sh all, one step each)
step p5_data_cic  $PY 03_Code/phase5_data.py CICIDS2017
step p5_data_unsw $PY 03_Code/phase5_data.py UNSW-NB15
step p5_tune_cic  $PY 03_Code/phase5_grid.py tune CICIDS2017
step p5_tune_unsw $PY 03_Code/phase5_grid.py tune UNSW-NB15
step p5_grid_unsw $PY 03_Code/phase5_grid.py run UNSW-NB15
step p5_grid_cic  $PY 03_Code/phase5_grid.py run CICIDS2017
step p5_analysis  $PY 03_Code/phase5_analysis.py
step p5_sanity    $PY 03_Code/phase5_sanity.py
step p5_tests     $PY -m unittest 03_Code/tests/test_phase5.py
step p5_repro     bash 03_Code/phase5_repro.sh
# Phase 6, RQ3
step p6         $PY 03_Code/phase6_rq3.py
# Phase 7, RQ4
step p7_extras  $PY 03_Code/phase7_extras.py
step p7_fold    $PY 03_Code/phase7_retrain.py fold CICIDS2017
step p7_own     $PY 03_Code/phase7_retrain.py own CICIDS2017
step p7_rq4     $PY 03_Code/phase7_rq4.py
step p7_resid   $PY 03_Code/phase7_residual.py
step p7_omega   $PY 03_Code/phase7_omega.py
# Phase 8, RQ5 (the steps of run_phase8.sh, run_phase8_rest.sh, run_phase8_rp.sh and
# run_phase8_r3.sh that produced the frozen results, without their waits). The Exp_RP steps run
# only when the files are in Datasets/CRiSIS2022_RP (protocol amendment 4).
RP=$(ls "$DATA"/CRiSIS2022_RP/*-WorkingHours.csv 2>/dev/null | wc -l)
say "CRiSIS-2022 Exp_RP files present: $RP of 5"
for c in R1 R5 R2 R4 R3; do step p8_flow_$c $PY 03_Code/phase8_flow.py $c; done
if [ "$RP" -eq 5 ]; then
  step p8_flow_R3rp $PY 03_Code/phase8_flow.py R3rp
  step p8_rp_map    $PY 03_Code/phase8_rp_map.py
fi
step p8_conv_R5   $PY 03_Code/phase8_conv.py R5
step p8_conv_R1   $PY 03_Code/phase8_conv.py R1
step p8_conv_R2   $PY 03_Code/phase8_conv.py R2
step p8_conv_R2f  $PY 03_Code/phase8_conv.py R2 --variant fold
step p8_conv_R4   $PY 03_Code/phase8_conv.py R4
if [ "$RP" -eq 5 ]; then
  step p8_conv_R3   $PY 03_Code/phase8_conv.py R3
  step p8_conv_R3f  $PY 03_Code/phase8_conv.py R3 --variant fold
fi
step p8_decomp_flow  $PY 03_Code/phase8_decomp.py R1 R2 R3 R4 R5
step p8_decomp_conv  $PY 03_Code/phase8_decomp.py R1 R2 R4 R5 --stage conv
step p8_decomp_convf $PY 03_Code/phase8_decomp.py R2 --stage conv --variant fold
if [ "$RP" -eq 5 ]; then
  step p8_decomp_conv_R3  $PY 03_Code/phase8_decomp.py R3 --stage conv
  step p8_decomp_conv_R3f $PY 03_Code/phase8_decomp.py R3 --stage conv --variant fold
fi
step p8_verdicts      $PY 03_Code/phase8_verdicts.py --variant sched
step p8_verdicts_fold $PY 03_Code/phase8_verdicts.py --variant fold
# Revision week 3 (M9): RQ5 gaps reweighted to full-data class prevalence
step p8_decomp_ht    $PY 03_Code/phase8_decomp.py R1 R2 R4 R5 --stage conv --ht
if [ "$RP" -eq 5 ]; then
  step p8_decomp_ht_R3 $PY 03_Code/phase8_decomp.py R3 --stage conv --ht
fi
step p8_verdicts_ht  $PY 03_Code/phase8_verdicts.py --variant sched --ht
# Phase 11 (answer to the IJIS review, 31 Oct 2026): the steps of run_phase11.sh, two probes and
# the analysis
step p11_payload_check $PY 03_Code/phase11_payload.py check
step p11_payload_run   $PY 03_Code/phase11_payload.py run
step p11_ttl_run       $PY 03_Code/phase11_ttl.py
step p11_models_tune_cic  $PY 03_Code/phase11_models.py tune CICIDS2017
step p11_models_run_cic   $PY 03_Code/phase11_models.py run CICIDS2017
step p11_models_tune_unsw $PY 03_Code/phase11_models.py tune UNSW-NB15
step p11_models_run_unsw  $PY 03_Code/phase11_models.py run UNSW-NB15
step p11_full_build_cic  $PY 03_Code/phase11_full.py build CICIDS2017
step p11_full_run_cic    $PY 03_Code/phase11_full.py run CICIDS2017
step p11_full_build_unsw $PY 03_Code/phase11_full.py build UNSW-NB15
step p11_full_run_unsw   $PY 03_Code/phase11_full.py run UNSW-NB15
step p11_loo_cic    $PY 03_Code/phase11_instrument_loo.py CICIDS2017
step p11_loo_unsw   $PY 03_Code/phase11_instrument_loo.py UNSW-NB15
step p11_nfs_idle   $PY 03_Code/phase11_nfs_idle_probe.py
step p11_split      $PY 03_Code/phase11_split_probe.py
for w in core payload own ttl models loo full ht_h2 payload_h2; do
  step p11_analysis_$w $PY 03_Code/phase11_analysis.py $w --boot 1000
done
# Revision week 2 (supervisor feedback of 30 Nov 2026): analyses on stored results
step w2_all      $PY 03_Code/revision_w2.py all
step w2_rq5_ht   $PY 03_Code/revision_w2.py rq5_ht
step w2_seedboot $PY 03_Code/revision_w2.py seedboot
# Revision week 3: retraining (the steps of run_w3.sh; the full-data tables are Phase 11's)
step w3_shortcut  $PY 03_Code/revision_w3.py shortcut
step w3_harm      $PY 03_Code/revision_w3.py harm
step w3_convagg   $PY 03_Code/revision_w3.py convagg
step w3_episode   $PY 03_Code/revision_w3.py episode
step w3_full_unsw $PY 03_Code/revision_w3.py full --bench UNSW-NB15
step w3_full_cic  $PY 03_Code/revision_w3.py full --bench CICIDS2017
step w3_packets_full $PY 03_Code/revision_w3.py packets --tag full
step w3_packets_main $PY 03_Code/revision_w3.py packets --tag main
for w in shortcut harm convagg episode full; do
  step w3_analysis_$w $PY 03_Code/revision_w3_analysis.py $w --boot 1000
done
# Referee revision of 8 Dec 2026 (00_Plan/Referee_Revision_Plan_8Dec2026.md, the steps of
# revision_retune_chain.sh without its wait): the vote and tuning overlap checks, then every seed
# tuned on its own training conversations. Each self-check runs on the frozen cells first, as on
# 8 Dec; the retune analysis checks its frozen side against the w3 and Phase 11 results above.
step ref_checks          $PY 03_Code/revision_referee.py
step ref_retune_selftest $PY 03_Code/revision_retune.py selftest
step ref_retune_tune     $PY 03_Code/revision_retune.py tune --seeds 1 2 3 4
step ref_retune_diff     $PY 03_Code/revision_retune.py diff
step ref_retune_refit    $PY 03_Code/revision_retune.py refit
step ref_sanity_frozen   $PY 03_Code/revision_retune.py sanity --root 04_Results/phase5
step ref_sanity_refit    $PY 03_Code/revision_retune.py sanity
step ref_retune_selfcheck $PY 03_Code/revision_w3_analysis.py retune --boot 50 --retuned-root 04_Results/phase5/preds
step ref_retune_analysis $PY 03_Code/revision_w3_analysis.py retune
# M6 grid (revision weeks 5 and 6) on the re-extracted CSVs; the hand check (m6_grid.py hand) is
# a person's work and is not rerun
step m6_map     $PY 03_Code/m6_grid.py map
step m6_table   $PY 03_Code/m6_grid.py table
step m6_grid    $PY 03_Code/m6_grid.py run
step m6_summary $PY 03_Code/m6_grid.py summary
step m6_shares  $PY 03_Code/m6_grid.py shares --boot 1000
# Phase 9: one-off counts quoted in the text (UNSW protocol names, truncation window, near
# repeats) and the leave-one-arm-out shares of RQ2
step p9_oneoffs $PY 03_Code/phase9_oneoffs.py
step p9_loao    $PY 03_Code/phase9_loao.py
# Paper: every table and number macro, the figures, the sanity gate, then all unit tests
step numbers    $PY 03_Code/make_numbers.py
step figures    $PY 03_Code/make_figures.py
# the paper from the regenerated tables: fails on an undefined macro, reference or citation
step paper      bash 05_Paper/build.sh --no-regen
# Step 9.3: three drawn results re-derived from the raw CSVs
step p9_sanity  $PY 03_Code/phase9_sanity.py
step tests      $PY -m unittest discover -s 03_Code/tests
# every committed result removed at the start was written again
step regen      $PY 03_Code/freeze_clear.py --check
date +%s > $F/end_time
say "ALL DONE"
