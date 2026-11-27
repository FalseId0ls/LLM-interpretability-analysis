#!/usr/bin/env bash
# bash submit_sweep5.sh     (20 tasks on a100, 3 h each, at most 10 at once)
# tasks 0-6: experiments (256 tokens), 7-19: final mosaic at 1024 tokens
set -euo pipefail
: "${WORK:?WORK is not set}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PART="${PART:-a100}"; TIME="${TIME:-03:00:00}"; TASKS="${TASKS:-0-19}"; MAXPAR="${MAXPAR:-10}"
mkdir -p "$WORK/steering-benchmark/logs"; cd "$WORK/steering-benchmark"
sbatch --partition="$PART" --gres=gpu:"$PART":1 --time="$TIME" --array="$TASKS%$MAXPAR" "$HERE/sweep5.sbatch"
