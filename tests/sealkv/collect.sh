#!/usr/bin/env bash
# collect.sh [RUNS] [DEST] - copy the text receipts of the SealKV validation runs into the repo, and list
# sha256 + size of the binary artifacts that stay outside it (eval6 refs/KL dumps, needle prompts).
set -u
cd "$(dirname "$0")/../.." || exit 1
R=${1:-$HOME/q36-runs/sealkv}; D=${2:-docs/research/logs/sealkv-20261218}
mkdir -p "$D"
printf '!*.log\n!*.json\n' > "$D/.gitignore"
for sub in eval6 quality quality/failed speed speed/contaminated speed/bad131k ceiling ceiling/contaminated \
           ceiling/bad-prompt ceiling/undersized; do
  [ -d "$R/$sub" ] || continue
  mkdir -p "$D/$sub"
  find "$R/$sub" -maxdepth 1 -type f \( -name '*.log' -o -name '*.txt' -o -name '*.md' -o -name '*.tsv' \
       -o -name '*.json' -o -name '*.out' \) ! -name 'prompt-*' -size -2M -exec cp {} "$D/$sub/" \;
done
mkdir -p "$D/phase-bc"
for f in f32k_q8_0.log f32k_sealkv4.log qsa_det_8k.txt dump4.log lg/main_2048.log lg/seal_2048.log \
         lg/main_8192.log lg/seal_8192.log; do
  [ -f "$R/$f" ] && cp "$R/$f" "$D/phase-bc/$(echo $f | tr / _)"
done
mkdir -p "$D/drivers"; for f in "$R"/chain*.sh "$R"/chain.out; do [ -f "$f" ] && cp "$f" "$D/drivers/"; done
[ -f docs/roadmap/sealkv-phaseA-real.txt ] && cp docs/roadmap/sealkv-phaseA-real.txt "$D/phase-bc/"
( cd "$R" && find eval6 quality ceiling -maxdepth 2 -type f \( -name '*.ref' -o -name '*.kl' -o -name '*.prompt' \) \
    -exec sha256sum {} \; | sort -k2 ) > "$D/binary-artifacts.sha256"
echo "copied to $D: $(find "$D" -type f | wc -l) files, $(du -sh "$D" | cut -f1)"
