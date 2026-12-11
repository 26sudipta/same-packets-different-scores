#!/usr/bin/env bash
# Referee plan of 8 December 2026, track A, unattended after the tuning job (A4): waits for it to
# end, resumes it if rows are missing, then A5 diff, A6 refit, A8 sanity gate, A7 retune analysis.
# A8 runs before A7 because it checks the refit cells A7 reads. Stops at the first failure.
# Usage, from the workspace root:
#   setsid nohup bash 03_Code/revision_retune_chain.sh <tune PID> > 04_Results/revision/retune/chain.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export NIDS_CACHE_ROOT="${NIDS_CACHE_ROOT:-/home/sudipta/Research/AI-Driven Cyber Threat Detection and Log Analysis/Datasets/_cache_w3}"
PY=.venv/bin/python
R=04_Results/revision/retune
ROWS_EXPECTED=480   # 10 arms x 3 models x 4 settings x seeds 1 to 4

stamp() { echo "=== $(date '+%d %b %H:%M:%S') $*"; }
rows() { $PY -c "import pandas as pd; print(len(pd.read_csv('$R/tuning_by_seed.csv')))"; }
stop() { stamp "STOP: $*"; exit 1; }

stamp "waiting for tune PID ${1:?tune PID}"
while kill -0 "$1" 2>/dev/null; do sleep 60; done
for try in 1 2; do
  n=$(rows); stamp "A4 rows: $n of $ROWS_EXPECTED"
  [ "$n" -ge $ROWS_EXPECTED ] && break
  stamp "A4 incomplete, resuming (try $try)"
  $PY 03_Code/revision_retune.py tune --seeds 1 2 3 4 >> $R/tune.log 2>&1
done
[ "$(rows)" -ge $ROWS_EXPECTED ] || stop "A4 incomplete after two resumes, see tune.log"

stamp "A5 diff";  $PY 03_Code/revision_retune.py diff || stop "A5 failed"
stamp "A6 refit"; $PY 03_Code/revision_retune.py refit > $R/refit.log 2>&1 || stop "A6 failed, see refit.log"
stamp "A8 sanity gate"; $PY 03_Code/revision_retune.py sanity || stop "A8 sanity gate failed"
stamp "A7 retune analysis, B = 1000"
$PY 03_Code/revision_w3_analysis.py retune > $R/a7.log 2>&1 || stop "A7 failed, see a7.log"
if grep -q "DECISION RULE FIRES" $R/a7.log; then
  stamp "A7 done: DECISION RULE FIRES, show Sudipta analysis/retune_decision.csv before any rewrite"
else
  stamp "A7 done: decision rule does not fire"
fi
stamp "chain finished"
