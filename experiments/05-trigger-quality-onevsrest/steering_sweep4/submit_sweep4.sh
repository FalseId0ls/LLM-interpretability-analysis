#!/usr/bin/env bash
# PART=a100 TIME=02:00:00 bash submit_sweep4.sh      (9 tasks; defaults: a100, 2 h, at most 9 at once)
set -euo pipefail
: "${WORK:?WORK is not set}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PART="${PART:-a100}"; TIME="${TIME:-02:00:00}"; TASKS="${TASKS:-0-8}"; MAXPAR="${MAXPAR:-9}"
mkdir -p "$WORK/steering-benchmark/logs"; cd "$WORK/steering-benchmark"
sbatch --partition="$PART" --gres=gpu:"$PART":1 --time="$TIME" --array="$TASKS%$MAXPAR" "$HERE/sweep4.sbatch"
