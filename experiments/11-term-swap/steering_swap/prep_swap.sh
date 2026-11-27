#!/usr/bin/env bash
# Login node: install code, configs and the term dictionary.   bash ~/steering_swap/prep_swap.sh
set -uo pipefail
: "${WORK:?WORK is not set}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$WORK/steering/steering-benchmark"
[[ -f "$REPO/steer_v6.py" ]] || { echo "sweep 6 package not installed (steer_v6.py missing)"; exit 1; }
cp "$HERE"/{steer_v7.py,term_swap.py,term_dict.json} "$REPO/" || exit 1
mkdir -p "$REPO/night_configs" && cp "$HERE"/configs/*.json "$REPO/night_configs/" || exit 1
mkdir -p "$WORK/steering-benchmark/logs"
echo "Ready. Next (separate command): bash $HERE/submit_swap.sh"
