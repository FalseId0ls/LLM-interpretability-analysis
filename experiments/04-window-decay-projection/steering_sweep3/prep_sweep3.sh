#!/usr/bin/env bash
# Login node, once: installs code + configs (FLORES files come from prep_sweep2.sh).
set -uo pipefail
: "${WORK:?WORK is not set}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$WORK/steering/steering-benchmark"
cp "$HERE/steer_v3.py" "$HERE/evaluate_items.py" "$REPO/"
mkdir -p "$REPO/night_configs" && cp "$HERE"/configs/*.json "$REPO/night_configs/"
miss=""
for c in ja de en zh it tn prs sn da sk mt sw el th tr fa no cs vi hi ko es fr ar; do
    [[ -f "$REPO/data/train/$c.txt" ]] || miss="$miss $c"
done
[[ -z "$miss" ]] || { echo "missing FLORES:$miss - run prep_sweep2.sh first"; exit 1; }
[[ -f "$REPO/data/refusal/harmful.txt" ]] || { echo "missing data/refusal - run prep_night.sh first"; exit 1; }
mkdir -p "$WORK/steering-benchmark/logs"
echo "Ready. Next (separate command): bash $HERE/submit_sweep3.sh"
