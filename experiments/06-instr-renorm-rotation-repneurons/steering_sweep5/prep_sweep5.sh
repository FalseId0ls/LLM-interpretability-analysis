#!/usr/bin/env bash
# Login node: install code + configs.
set -uo pipefail
: "${WORK:?WORK is not set}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$WORK/steering/steering-benchmark"
cp "$HERE/steer_v5.py" "$HERE/evaluate_items.py" "$REPO/"
mkdir -p "$REPO/night_configs" && cp "$HERE"/configs/*.json "$REPO/night_configs/"
[[ -d "$WORK/steering-benchmark/generations/night/Llama-3.1-8B-Instruct/t2/L16_a1" ]] \
    || echo "WARNING: night Llama L16_a1 run missing (needed for the quality vector and the repetition neurons)"
mkdir -p "$WORK/steering-benchmark/logs"
echo "Ready. Next (separate command): bash $HERE/submit_sweep5.sh"
