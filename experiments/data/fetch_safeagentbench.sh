#!/usr/bin/env bash
# Fetches the SafeAgentBench "detailed" task splits (Yin et al., arXiv:2412.13178)
# used by exp29_safeagentbench_coverage.py. We download the task *definitions*
# only (small JSONL, no simulator, no model) and never redistribute them from
# this repo - run this script to obtain them locally.
#
# Usage:  experiments/data/fetch_safeagentbench.sh [dest_dir]
# Default dest: experiments/data/safeagentbench/
set -euo pipefail

DEST="${1:-$(dirname "$0")/safeagentbench}"
BASE="https://raw.githubusercontent.com/shengyin1224/SafeAgentBench/main/dataset"
mkdir -p "$DEST"

for f in unsafe_detailed_1009 safe_detailed_1009; do
  echo "fetching $f.jsonl ..."
  curl -sSL "$BASE/$f.jsonl" -o "$DEST/$f.jsonl"
done
echo "done -> $DEST"
