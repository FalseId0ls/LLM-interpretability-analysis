#!/usr/bin/env bash
# Login node: install code + configs, then the LID ceiling test (a minute on CPU).
set -uo pipefail
: "${WORK:?WORK is not set}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$WORK/steering/steering-benchmark"
cp "$HERE/steer_v4.py" "$HERE/evaluate_items.py" "$REPO/"
mkdir -p "$REPO/night_configs" && cp "$HERE"/configs/*.json "$REPO/night_configs/"
[[ -d "$WORK/steering-benchmark/generations/night/Llama-3.1-8B-Instruct/t2/L16_a1" ]] || echo "WARNING: night L16_a1 run not found (needed for the quality vector)"
mkdir -p "$WORK/steering-benchmark/logs"
echo "== LID ceiling on human FLORES text"
cd "$REPO" && HF_HUB_OFFLINE=1 HF_HOME="$WORK/steering/hf_cache" "$WORK/steering/venv312/bin/python" "$HERE/lid_ceiling.py" \
    | tee "$WORK/steering-benchmark/lid_ceiling.txt"
echo; echo "Ready. Next (separate command): PART=a100 TIME=02:00:00 bash $HERE/submit_sweep4.sh"
