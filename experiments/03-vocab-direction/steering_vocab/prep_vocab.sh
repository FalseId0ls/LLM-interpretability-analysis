#!/usr/bin/env bash
# Login node, once: installs the code and configs (all FLORES files were downloaded by prep_sweep2.sh).
set -uo pipefail
: "${WORK:?WORK is not set}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$WORK/steering/steering-benchmark"
cp "$HERE/steer_vocab.py" "$HERE/evaluate_items.py" "$REPO/"
mkdir -p "$REPO/night_configs" && cp "$HERE"/configs/*.json "$REPO/night_configs/"
miss=""
for c in ja en zh sw sn mt it tr fa prs tn; do [[ -f "$REPO/data/train/$c.txt" ]] || miss="$miss $c"; done
[[ -z "$miss" ]] || { echo "missing FLORES:$miss - run prep_sweep2.sh first"; exit 1; }
mkdir -p "$WORK/steering-benchmark/logs"
echo "Ready. Next (separate command): bash $HERE/submit_vocab.sh"
