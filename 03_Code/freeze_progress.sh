#!/bin/bash
# Progress of the freeze run (03_Code/run_all.sh). From the clone's workspace root:
#   watch -n 30 bash 03_Code/freeze_progress.sh
# Only the run log lines since the latest (re)start of run_all.sh are read, so a
# failure that a restart has since fixed is not reported again.
# An optional argument names the clone to watch, so the clone itself is never edited:
#   watch -n 30 bash 03_Code/freeze_progress.sh ../Journal_Paper_2026_freeze4
cd -P -- "${1:-$(dirname "$0")/..}" || exit 1
F=04_Results/freeze
if [[ ! -f 03_Code/run_all.sh ]]; then
  echo "No freeze runner in $PWD" >&2
  exit 1
fi
# step name and expected minutes on the laptop (for the time estimate only): the minutes of
# the first freeze run (28 Oct 2026), and for the tuning, which that run skipped, the tuning
# time recorded in phase5/tuning.csv. Steps added since (8 Dec 2026): the step logs of their own
# runs where one exists (M6 manifests, phase11/run.log, revision/w3/run.log, the RP progress
# script, retune tune.log and chain.log, the M6 grid's 54 min); a guess of 1 to 20 min for the
# short analyses and checks never timed (flowalign, M5, ht, Phase 11 analyses, w2).
W="env 1 hashes 1 p2_inventory 2 p2_counts 1 p2_clock 2 p3 24 p4 3
p5_data_cic 2 p5_data_unsw 1 p5_tune_cic 45 p5_tune_unsw 15 p5_grid_unsw 100 p5_grid_cic 119
p5_analysis 9 p5_sanity 1 p5_tests 1 p5_repro 2 p6 1 p7_extras 11 p7_fold 52 p7_own 51
p7_rq4 42 p7_resid 1 p7_omega 1 p8_flow_R1 7 p8_flow_R5 23 p8_flow_R2 36 p8_flow_R4 53
p8_flow_R3 8 p8_conv_R5 2 p8_conv_R1 6 p8_conv_R2 4 p8_conv_R2f 4 p8_conv_R4 7
p8_decomp_flow 13 p8_decomp_conv 3 p8_decomp_convf 1 p8_verdicts 1 p8_verdicts_fold 1
p9_oneoffs 1 p9_loao 1 numbers 1 figures 1 p9_sanity 105 tests 1 regen 1
m6_backup 1 m6_selftest 1 m6_prep 6 m6_run_A0 4 m6_run_A1 6 m6_run_K1 4 m6_run_K2 4 m6_run_K3 5
m6_compare_A0 1 m6_compare_A1 1 m6_compare_K1 1 m6_compare_K2 1 m6_compare_K3 1 flowalign_check 10
m5_pcap_selftest 1 m5_pcap_read 20 m5_pcap_compare 5 m5_audit 5 m5_audit_review 1
p8_flow_R3rp 10 p8_rp_map 10 p8_conv_R3 10 p8_conv_R3f 10 p8_decomp_conv_R3 2 p8_decomp_conv_R3f 2
p8_decomp_ht 5 p8_decomp_ht_R3 2 p8_verdicts_ht 1
p11_payload_check 1 p11_payload_run 55 p11_ttl_run 21 p11_models_tune_cic 24 p11_models_run_cic 71
p11_models_tune_unsw 16 p11_models_run_unsw 41 p11_full_build_cic 1 p11_full_run_cic 18
p11_full_build_unsw 1 p11_full_run_unsw 6 p11_loo_cic 12 p11_loo_unsw 2 p11_nfs_idle 5 p11_split 5
p11_analysis_core 5 p11_analysis_payload 5 p11_analysis_own 5 p11_analysis_ttl 5 p11_analysis_models 5
p11_analysis_loo 5 p11_analysis_full 5 p11_analysis_ht_h2 5 p11_analysis_payload_h2 5
w2_all 10 w2_rq5_ht 5 w2_seedboot 15
w3_shortcut 155 w3_harm 163 w3_convagg 117 w3_episode 141 w3_full_unsw 120 w3_full_cic 130
w3_packets_full 1 w3_packets_main 1 w3_analysis_shortcut 5 w3_analysis_harm 5 w3_analysis_convagg 5
w3_analysis_episode 5 w3_analysis_full 5 m6_map 5 m6_table 1 m6_grid 57 m6_summary 1 m6_shares 10
ref_checks 5 ref_retune_selftest 8 ref_retune_tune 200 ref_retune_diff 1 ref_retune_refit 54
ref_sanity_frozen 1 ref_sanity_refit 1 ref_retune_selfcheck 4 ref_retune_analysis 8 paper 3"
cnt() { find "$1" -type f -name '*.csv' 2>/dev/null | wc -l; }
now=$(date +%s)
seg=$(awk '/ run_all.sh at commit /{b=""} {b=b $0 "\n"} END{printf "%s", b}' "$F/run.log" 2>/dev/null)
read -r phase cur cur_d cur_t <<< "$(awk '
  $3=="start" {p="start"; c=$4; d=$1; t=$2}
  $3=="done" {p="done"; c=""}
  $3=="KILLED" || $3=="FAILED" {p=$3; c=$4}
  $3=="waiting" {p="waiting"}
  $3=="memory" && $4=="free" {p="retry"}
  END {print (p ? p : "init"), (c ? c : "none"), d, t}' <<< "$seg")"

# Multiple clones can run the same command. Match the script and cwd before looking for its child.
runner=""
while read -r pid; do
  [[ /proc/$pid/cwd -ef . ]] || continue
  mapfile -d '' -t argv < "/proc/$pid/cmdline" 2>/dev/null || continue
  [[ ${argv[1]:-} -ef 03_Code/run_all.sh ]] || continue
  runner=$pid
  break
done < <(pgrep -x bash)
worker=""; worker_state=""; worker_name=""; runner_state=""
if [[ -n $runner ]]; then
  read -r runner_state <<< "$(ps -o stat= -p "$runner")"
  read -r worker worker_state cpu_time worker_name <<< "$(ps -o pid=,stat=,time=,comm= --ppid "$runner" | awk '$2 !~ /^Z/ {print; exit}')"
fi
if [[ -f $F/end_time ]]; then
  status="FINISHED"
elif [[ $phase == FAILED ]]; then
  status="FAILED"
elif [[ -z $runner ]]; then
  if [[ ! -f $F/start_time && -z $seg ]]; then
    status="NO RUN RECORDED"
  elif systemd-detect-virt --container --quiet 2>/dev/null; then
    status="UNVERIFIED (check on the host to see its processes)"
  else
    status="STOPPED (no runner visible for this clone)"
  fi
elif [[ $runner_state == [Tt]* ]]; then
  status="RUNNER PAUSED"
elif [[ $phase == waiting ]]; then
  status="WAITING FOR RAM (no step running)"
elif [[ $phase == KILLED || $phase == retry ]]; then
  status="WORKER STOPPED (runner preparing a retry)"
elif [[ $phase != start ]]; then
  status="BETWEEN STEPS"
elif [[ -z $worker ]]; then
  status="NO LIVE WORKER (runner present, refresh to confirm)"
elif [[ $worker_state == [Tt]* ]]; then
  status="WORKER PAUSED"
else
  status="RUNNING"
fi
step_el=0
[[ $status == RUNNING ]] && step_el=$((now - $(date -d "$cur_d $cur_t" +%s)))
rp=$(awk '/CRiSIS-2022 Exp_RP files present:/ {n=$7} END {print n}' <<< "$seg")
read -r -a weights <<< "${W//$'\n'/ }"
total=0; done=0; wcur=0; later=0; steps=0; finished=0
for ((i=0; i<${#weights[@]}; i+=2)); do
  name=${weights[i]}; minutes=${weights[i+1]}
  case $name in
    p8_flow_R3rp|p8_rp_map|p8_conv_R3|p8_conv_R3f|p8_decomp_conv_R3|p8_decomp_conv_R3f|p8_decomp_ht_R3)
      [[ $rp =~ ^[0-4]$ ]] && continue ;;
  esac
  ((steps++, total+=minutes))
  if [[ -f $F/steps/$name.done ]]; then
    ((finished++, done+=minutes))
  elif [[ $name == "$cur" ]]; then
    wcur=$minutes
  else
    ((later+=minutes))
  fi
done
# progress inside the running step: partial minutes and seconds left, from its own output
part=0; left_cur=""; extra=""; measured_cells=0
case $cur in
  p5_grid_unsw) n=$(cnt 04_Results/phase5/cells/UNSW-NB15); part=$((100*n/150)); extra="$n of 150 cells" ;;
  p5_grid_cic)  n=$(cnt 04_Results/phase5/cells/CICIDS2017); part=$((119*n/210)); extra="$n of 210 cells" ;;
  p7_fold)      n=$(cnt 04_Results/phase7/retrain/fold/cells); part=$((52*n/105)); extra="$n of 105 models" ;;
  p7_own)       n=$(cnt 04_Results/phase7/retrain/own/cells); part=$((51*n/105)); extra="$n of 105 models" ;;
  w3_shortcut|w3_harm|w3_convagg|w3_episode|w3_full_cic|w3_full_unsw)
    cells=04_Results/revision/w3/${cur#w3_}/cells
    case $cur in
      w3_full_cic) cells=04_Results/revision/w3/full/cells/CICIDS2017 ;;
      w3_full_unsw) cells=04_Results/revision/w3/full/cells/UNSW-NB15 ;;
    esac
    n=0; expected=0
    if [[ -r $F/cleared.txt ]]; then
      while IFS= read -r cell; do
        ((expected++))
        [[ -f $cell ]] && ((n++))
      done < <(awk -v prefix="$cells/" 'index($0,prefix)==1 && /\.csv$/' "$F/cleared.txt")
    fi
    if ((expected)); then
      part=$((wcur*n/expected))
      extra="$n of $expected model cells written"
      log=$F/logs/$cur.log
      if [[ $status == RUNNING && -r $log ]]; then
        # The runner truncates this log on retry. Earlier checkpoints count only toward cells done.
        measured_cells=$(awk -v step="$cur" '/_(grouped|episode)_s[0-9]+: train / {
          if (!(step ~ /^w3_full_/ && $3 ~ /^rf_/)) n++
        } END {print n+0}' "$log")
        if ((measured_cells >= 2)); then
          left_cur=$((step_el * (expected - n) / measured_cells))
        fi
      fi
    fi ;;
  p9_sanity)
    # log lines "[  3111 s] (a) bootstrap 500 of 1000"; the bootstrap is nearly all of the step
    read k t0 tk <<<$(awk '{ s = $0; sub(/^\[ */, "", s); sub(/ s\].*/, "", s) }
      /bootstrap of 1000 resamples/{t0 = s + 0}
      /\(a\) bootstrap [0-9]+ of 1000/{tk = s + 0; k = $(NF-2) + 0}
      END{print k + 0, t0 + 0, tk + 0}' $F/logs/p9_sanity.log 2>/dev/null)
    if [ "${t0:-0}" -gt 0 ]; then
      extra="bootstrap $k of 1000 resamples"
      part=$((105*k/1000))
      if [ "$k" -gt 0 ]; then
        # rate from the resamples so far; 30 s for the last checks after the bootstrap
        left_cur=$(awk -v k=$k -v t0=$t0 -v tk=$tk -v el=$step_el 'BEGIN{
          r = (tk - t0) / k; x = t0 + 1000 * r + 30 - el; printf "%d", (x < 30 ? 30 : x) }')
      fi
    else
      extra="re-reading the raw CSVs"
    fi ;;
esac
# no step output to go on: expected minutes less the time the step has run, at least 1 min
if [ -z "$left_cur" ]; then
  left_cur=$(( wcur*60 - step_el )); [ $left_cur -lt 60 ] && left_cur=60
  [ "$cur" = none ] && left_cur=0
fi
left=$(( left_cur + later*60 ))
dn=$((done + part)); [ $dn -gt $total ] && dn=$total
pct=$(awk -v a=$dn -v b=$total 'BEGIN{printf "%.1f", 100*a/b}')
bar=$(awk -v a=$dn -v b=$total 'BEGIN{n=int(40*a/b); for(i=0;i<40;i++) printf (i<n?"#":".")}')
printf 'Freeze run  %s  |  %s\n' "${PWD##*/}" "$(date '+%F %T %Z')"
printf 'Status: %s\n' "$status"
printf 'Steps: %d of %d complete   [%s] %s%% by estimated work\n' "$finished" "$steps" "$bar" "$pct"
if [ "$cur" != none ]; then
  printf 'Step: %s' "$cur"
  if [[ $status == RUNNING ]]; then
    printf '   |   active for %dh %02dm%s' "$((step_el/3600))" "$((step_el%3600/60))" "${extra:+ ($extra)}"
  fi
  printf '\n'
fi
if [[ $status == FINISHED && -r $F/start_time ]]; then
  el=$(( $(cat $F/end_time) - $(cat $F/start_time) ))
  printf "Finished. Took %dh%02dm from the first start\n" $((el/3600)) $((el%3600/60))
elif [[ $status == RUNNING ]]; then
  if ((measured_cells >= 2)); then
    printf 'This step: about %dh %02dm left at the average pace of this attempt.\n' "$((left_cur/3600))" "$((left_cur%3600/60))"
    printf 'Later steps: %dh %02dm at historical speeds. Resource limits can extend this.\n' "$((later/60))" "$((later%60))"
  else
    printf 'Historical estimate: about %dh %02dm left. Resource limits can extend it.\n' "$((left/3600))" "$((left%3600/60))"
  fi
fi
if [[ -n $runner ]]; then
  printf 'Runner PID %s' "$runner"
  if [[ -n $worker ]]; then
    printf '   |   Child PID %s (%s, state %s, CPU time %s)' "$worker" "$worker_name" "$worker_state" "$cpu_time"
  fi
  printf '\n'
  group_path=$(awk -F: '$1 == 0 {print $3}' "/proc/$runner/cgroup" 2>/dev/null)
  if [[ -n $group_path ]]; then
    group=/sys/fs/cgroup$group_path
    if [[ -r $group/cpu.max ]]; then
      awk -v n="$(nproc --all)" '{if ($1=="max") print "Group CPU: no local quota"; else printf "Group CPU cap: %g of %d logical CPUs\n", $1/$2,n}' "$group/cpu.max"
    fi
    if [[ -r $group/memory.max && -r $group/memory.current ]]; then
      awk 'NR==1 {used=$1/2^30; next} {printf "Group RAM: %.2f GiB used",used;
        if ($1=="max") print " (no local cap)"; else printf " of %.2f GiB cap\n",$1/2^30}' "$group/memory.current" "$group/memory.max"
    fi
    if [[ -r $group/memory.events ]]; then
      awk '$1=="oom_kill" && $2>0 {print "Kernel out-of-memory kills in this group (lifetime):", $2}' "$group/memory.events"
    fi
  fi
fi
awk '/^MemAvailable:/ {printf "Host RAM available: %.2f GiB (%d MiB)\n", $2/1048576, $2/1024}' /proc/meminfo
if [[ $phase == waiting && -n $runner ]]; then
  awk '$3=="waiting" {need=$5} END {if (need) print "Retry threshold:",need,"MiB of available host RAM"}' <<< "$seg"
fi
if [[ -n $seg ]]; then
  interruption=$(awk '$3=="KILLED" {last=$0} END {print last}' <<< "$seg")
  [[ -n $interruption ]] && printf 'Last worker interruption this run: %s\n' "$interruption"
  printf '\nLatest runner events:\n'
  tail -4 <<< "$seg"
elif [[ $status == "NO RUN RECORDED" ]]; then
  echo "Pass the freeze clone's path as the script argument."
fi
if [[ $cur != none && -f $F/logs/$cur.log ]]; then
  step_log=$F/logs/$cur.log
  printf '\nStep log (updated %s):\n' "$(date -r "$step_log" '+%F %T')"
  if [[ -s $step_log ]]; then tail -3 "$step_log"; else echo "No output yet."; fi
  printf 'Log file: %s/%s\n' "$PWD" "$step_log"
fi
