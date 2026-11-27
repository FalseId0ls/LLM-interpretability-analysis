#!/usr/bin/env bash
# bash submit_vocab.sh   (4 tasks on a40)   |   PART=a100 TIME=02:00:00 bash submit_vocab.sh
set -euo pipefail
: "${WORK:?WORK is not set}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PART="${PART:-a40}"; TIME="${TIME:-04:00:00}"; TASKS="${TASKS:-0-3}"
mkdir -p "$WORK/steering-benchmark/logs"; cd "$WORK/steering-benchmark"
sbatch --partition="$PART" --gres=gpu:"$PART":1 --time="$TIME" --array="$TASKS" "$HERE/vocab.sbatch"
echo "Results: $WORK/steering/venv312/bin/python $HERE/summarize_sweep.py"
