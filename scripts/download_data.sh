#!/usr/bin/env bash
# Download the official Amazon Reviews 2023 5-core splits and item metadata.
#   bash scripts/download_data.sh                 # Video_Games, both splits
#   bash scripts/download_data.sh Grocery_and_Gourmet_Food
# Files land in data/raw/ (git-ignored). Re-running skips files that exist.
# SKIP_META=1 skips the item metadata (not needed for training / MLOps).
set -euo pipefail

CATEGORY="${1:-Video_Games}"
HF="https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main"
UCSD="https://datarepo.eng.ucsd.edu/mcauley_group/data/amazon_2023/raw/meta_categories"
DEST="$(cd "$(dirname "$0")/.." && pwd)/data/raw"

fetch() {  # url, output path
  if [[ -s "$2" ]]; then echo "exists  $2"; return; fi
  mkdir -p "$(dirname "$2")"
  echo "get     $1"
  curl -fL --retry 3 --retry-delay 5 -o "$2.part" "$1" && mv "$2.part" "$2"
}

for split in timestamp last_out; do
  for part in train valid test; do
    fetch "$HF/benchmark/5core/$split/$CATEGORY.$part.csv" "$DEST/$split/$CATEGORY.$part.csv"
  done
done

# metadata: Hugging Face first, UCSD (gzipped) as a fallback
META="$DEST/meta/meta_$CATEGORY.jsonl"
if [[ "${SKIP_META:-0}" == "1" ]]; then
  echo "SKIP_META=1: item metadata not downloaded"
elif [[ ! -s "$META" ]]; then
  fetch "$HF/raw/meta_categories/meta_$CATEGORY.jsonl" "$META" || {
    fetch "$UCSD/meta_$CATEGORY.jsonl.gz" "$META.gz" && gunzip -f "$META.gz"
  }
fi
echo "Done. Next: python -m recsys.data_quality"
