#!/bin/bash
# Revision week 3 retraining runs (revision_w3.py), one heavy job at a time. From the workspace root:
#
#   setsid nohup systemd-inhibit --what=sleep:idle bash 03_Code/run_w3.sh > /dev/null 2>&1 &
#
# NIDS_CACHE_ROOT defaults to the cache rebuilt on 1 Dec 2026 (Datasets/_cache_w3, checked against
# the freeze in 04_Results/revision/w3/cache_rebuild_check.csv). A restart skips finished steps,
# and inside a step revision_w3.py / phase5_grid.run skip finished cells.
cd "$(dirname "$0")/.."
set -u
export NIDS_CACHE_ROOT="${NIDS_CACHE_ROOT:-/home/sudipta/Research/AI-Driven Cyber Threat Detection and Log Analysis/Datasets/_cache_w3}"
PY=.venv/bin/python
W=04_Results/revision/w3
mkdir -p $W/steps $W/logs
LOG=$W/run.log
say() { echo "$(date '+%F %T') $*" >> $LOG; }
step() {   # name, then the command; stops on the first failure
  local n=$1; shift
  [ -f $W/steps/$n.done ] && return 0
  say "start $n"
  if "$@" > $W/logs/$n.log 2>&1; then touch $W/steps/$n.done; say "done $n"
  else say "FAILED $n (see $W/logs/$n.log)"; exit 1; fi
}
say "run_w3.sh, cache $NIDS_CACHE_ROOT"
step shortcut $PY 03_Code/revision_w3.py shortcut
step harm $PY 03_Code/revision_w3.py harm
step convagg $PY 03_Code/revision_w3.py convagg
step episode $PY 03_Code/revision_w3.py episode
step full_build_unsw $PY 03_Code/phase11_full.py build UNSW-NB15
step full_unsw $PY 03_Code/revision_w3.py full --bench UNSW-NB15
step full_build_cic $PY 03_Code/phase11_full.py build CICIDS2017
step packets $PY 03_Code/revision_w3.py packets          # M5, needs both full builds
step full_cic $PY 03_Code/revision_w3.py full --bench CICIDS2017
step full_analysis $PY 03_Code/revision_w3_analysis.py full
say "all done"
