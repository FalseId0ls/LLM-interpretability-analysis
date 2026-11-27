#!/usr/bin/env bash
# bash ~/steering_swap/submit_swap.sh            4 tasks (Llama/tiny-aya x Track 3 ja / Track 1 zh), 256 tokens
# PART=a40 TIME=05:00:00 bash ~/steering_swap/submit_swap.sh
set -euo pipefail
: "${WORK:?WORK is not set}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PART="${PART:-a100}"; TIME="${TIME:-03:00:00}"; TASKS="${TASKS:-0-3}"
mkdir -p "$WORK/steering-benchmark/logs"; cd "$WORK/steering-benchmark"
sbatch --partition="$PART" --gres=gpu:"$PART":1 --time="$TIME" --array="$TASKS" "$HERE/swap.sbatch"
