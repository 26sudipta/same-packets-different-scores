#!/usr/bin/env bash
# Fetch the CRiSIS-2022 label files used by the study (instrument arm Exp_RPD, and Exp_RP,
# Exp_R, Exp_RD for RQ5) from gitlab.inria.fr/mlanvin/crisis2022 at commit c4aa1f3, and check
# each file by its git blob id from the repository tree. Written 30 November 2026 after the
# Datasets folder was lost (00_Plan/Recovery_and_Revision_Plan_30Nov2026.md, step 1.5).
#
#   bash 03_Code/fetch_crisis2022.sh            (NIDS_DATA overrides the Datasets folder)
#
# The server ignores byte ranges, so a cut download restarts from zero. A file that is already
# present with the right blob id is skipped. Exp_RD and Exp_R share their Monday, Tuesday,
# Wednesday and Friday files with Exp_RPD and Exp_RP (same blob ids, Phase8_Protocol.md
# amendment 2), so those days are relative symlinks, as in 04_Results/freeze/input_hashes.csv.
set -uo pipefail
DATA="${NIDS_DATA:-/home/sudipta/Research/AI-Driven Cyber Threat Detection and Log Analysis/Datasets}"
RAW="https://gitlab.inria.fr/mlanvin/crisis2022/-/raw/c4aa1f3ded78848185f699b88e8a9b70bebdd363/Labels"
TRIES=8

# variant  day  blob id (repository tree of commit c4aa1f3)
FILES="
Exp_RPD Monday 0aa317d8117ed5b79e04f55c21d7e92aaa5627a3
Exp_RPD Tuesday 868420c50bdc8b33491e14682dd946f8d078dc1f
Exp_RPD Wednesday c2a16adf9d587dd6059c85c5b607a7a9996891fe
Exp_RPD Thursday d058247b23545d6a35320604acb021d32af49bc5
Exp_RPD Friday a84b3f8bb04f99a1a3257534c4b80dd14ae54727
Exp_RP Monday 0e15b2279511bdf1523a1ba5b0bd6495e0234f68
Exp_RP Tuesday 68c1beb33eefa936bc70ccdfc286b1f91bb6f6ab
Exp_RP Wednesday e7566f1482c7224a38212af69c97dd7850ac0ab2
Exp_RP Thursday 01e8ea94ac6d1255ad44525e0cfd35da4d976a81
Exp_RP Friday 742b69ccf5463dbd37d2446c81526c1c2455884d
Exp_R Thursday 9847d24e7cf5169ccff61d52441a3781c42bb3b4
Exp_RD Thursday b8f992a8daff38ffa343d05dec085c77010197b1
"

fetch() {  # variant day blob
  local dir="$DATA/CRiSIS2022_${1#Exp_}" name="$2-WorkingHours.csv"
  local dest="$dir/$name"
  mkdir -p "$dir"
  if [ -f "$dest" ] && [ ! -L "$dest" ] && [ "$(git hash-object "$dest")" = "$3" ]; then
    echo "ok (present) $1/$name"; return 0
  fi
  for k in $(seq 1 "$TRIES"); do
    rm -f "$dest.part"
    if curl -sS -L --fail --connect-timeout 30 --speed-limit 20000 --speed-time 120 \
         -o "$dest.part" "$RAW/$1/$name"; then
      local got; got=$(git hash-object "$dest.part")
      if [ "$got" = "$3" ]; then
        mv -f "$dest.part" "$dest"; echo "ok (attempt $k) $1/$name $(stat -c %s "$dest") bytes"; return 0
      fi
      echo "blob mismatch (attempt $k) $1/$name: got $got"
    else
      echo "cut (attempt $k) $1/$name after $(stat -c %s "$dest.part" 2>/dev/null || echo 0) bytes"
    fi
    sleep 20
  done
  rm -f "$dest.part"; echo "FAILED $1/$name"; return 1
}

fail=0
while read -r v d b; do
  [ -z "$v" ] && continue
  fetch "$v" "$d" "$b" || fail=$((fail + 1))
done <<< "$FILES"

for pair in "RD RPD" "R RP"; do
  set -- $pair
  for d in Monday Tuesday Wednesday Friday; do
    ln -sfn "../CRiSIS2022_$2/$d-WorkingHours.csv" "$DATA/CRiSIS2022_$1/$d-WorkingHours.csv"
  done
done
echo "done: $fail failed"
exit "$fail"
