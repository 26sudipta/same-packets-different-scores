#!/usr/bin/env bash
# Fetch the CICIDS2017 Wednesday pcap for M6 (03_Code/m6_extract.py) and prove it is CIC's file.
#
# Official source: cicresearch.ca/CICDataset/CIC-IDS-2017/ (registration form, then
# download.php?file=CIC-IDS-2017/PCAPs/Wednesday-workingHours.pcap). Checked 1 Dec 2026: about
# 50 KB/s, no byte ranges, one request per session, so a 13.4 GB download takes about 3 days
# and restarts from zero after any break. The bytes therefore come from an unofficial
# Hugging Face mirror (dataset bvsam/cic-ids-2017, about 7.6 MB/s, resumable), and the file is
# accepted only if it matches CIC's own MD5 (Wednesday-workingHours.md5, fetched from CIC
# 1 Dec 2026) and the mirror's published SHA-256. Its first 41,574,456 bytes were also compared
# with bytes from CIC's server: identical.
#
# Usage: bash 03_Code/m6_fetch_pcap.sh
set -u
name=Wednesday-workingHours.pcap
url="https://huggingface.co/datasets/bvsam/cic-ids-2017/resolve/main/pcap/$name"
md5_cic=a8c9cd0ea22e3df6acc1c5972f38f0bf
sha256_hf=cd2674db7559a53f24bc03be3239b315700174ccaef72d10f5edc4c1a08f6186
size=13420789612
dir="${NIDS_DATA:-/home/sudipta/Research/AI-Driven Cyber Threat Detection and Log Analysis/Datasets}/M6_pcap/original"
part="$dir/$name.partial"
mkdir -p "$dir"
log() { echo "$(date '+%F %T') $*"; }

until curl -sS -f -L -C - --speed-limit 1024 --speed-time 120 -o "$part" "$url"; do
  log "curl exit $? at $(stat -c %s "$part" 2>/dev/null) bytes, resuming in 30 s"; sleep 30
done
got=$(stat -c %s "$part")
[ "$got" -eq "$size" ] || { log "size $got, expected $size"; exit 1; }
md5=$(md5sum "$part" | cut -d' ' -f1)
[ "$md5" = "$md5_cic" ] || { log "MD5 $md5 does not match CIC's $md5_cic"; exit 1; }
sha=$(sha256sum "$part" | cut -d' ' -f1)
[ "$sha" = "$sha256_hf" ] || { log "SHA-256 $sha does not match the mirror's $sha256_hf"; exit 1; }
mv "$part" "$dir/$name"
log "done: $size bytes, MD5 matches CIC ($md5), SHA-256 $sha"
