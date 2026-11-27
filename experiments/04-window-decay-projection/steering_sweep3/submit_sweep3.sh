#!/usr/bin/env bash
# bash submit_sweep3.sh   (8 tasks on a40, at most 6 at once)   |   TASKS=0-2 bash submit_sweep3.sh
set -euo pipefail
: "${WORK:?WORK is not set}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PART="${PART:-a40}"; TIME="${TIME:-04:00:00}"; TASKS="${TASKS:-0-7}"; MAXPAR="${MAXPAR:-6}"
mkdir -p "$WORK/steering-benchmark/logs"; cd "$WORK/steering-benchmark"
sbatch --partition="$PART" --gres=gpu:"$PART":1 --time="$TIME" --array="$TASKS%$MAXPAR" "$HERE/sweep3.sbatch"
echo "Results: $WORK/steering/venv312/bin/python $HERE/summarize_sweep.py   and   ... $HERE/report_v3.py --model Llama --track t2 --targets mt sw el th tr fa"
