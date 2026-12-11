#!/usr/bin/env bash
# Copy the committed release set (HEAD) into a clone of the public repository
# github.com/26sudipta/same-packets-different-scores. Selection as in v1.0.0: code, results,
# paper sources, the four protocol notes, README, LICENSE, CITATION.cff, .zenodo.json, .gitignore.
# Working notes, literature, the conference pipeline and paper archives stay private.
# Usage, from the workspace root: bash 03_Code/export_public.sh <public clone>
# It changes only the clone's working tree; committing and pushing are left to a person.
set -euo pipefail

dest=${1:?usage: export_public.sh <clone of same-packets-different-scores>}
[ -d "$dest/.git" ] || { echo "not a git clone: $dest" >&2; exit 1; }
root=$(git rev-parse --show-toplevel)
if [ -n "$(git -C "$root" status --porcelain --untracked-files=no)" ]; then
  echo "workspace has uncommitted changes; the export takes HEAD only, commit first" >&2
  exit 1
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git -C "$root" archive HEAD | tar -x -C "$tmp"

keep_top='README.md LICENSE CITATION.cff .zenodo.json .gitignore 00_Plan 03_Code 04_Results 05_Paper'
keep_plan='Phase6_Protocol.md Phase7_Protocol.md Phase8_Protocol.md Phase10_Dataset_Licences.md'
drop='03_Code/conference_src 03_Code/conference_runbooks 04_Results/conference_results 05_Paper/cose'

for f in "$tmp"/* "$tmp"/.[!.]*; do
  [ -e "$f" ] || continue
  case " $keep_top " in *" $(basename "$f") "*) ;; *) rm -rf "$f" ;; esac
done
for f in "$tmp"/00_Plan/*; do
  case " $keep_plan " in *" $(basename "$f") "*) ;; *) rm -rf "$f" ;; esac
done
for d in $drop; do rm -rf "${tmp:?}/$d"; done
rm -rf "$tmp"/05_Paper/_archive_*

rsync -a --delete --exclude=.git "$tmp"/ "$dest"/
echo "exported $(git -C "$root" rev-parse --short HEAD) to $dest"
git -C "$dest" status --short | awk '{print $1}' | sort | uniq -c
