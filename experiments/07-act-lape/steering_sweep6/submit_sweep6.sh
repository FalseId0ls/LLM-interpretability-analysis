#!/usr/bin/env bash
# bash submit_sweep6.sh            all three arrays on a100 (6 + 6 + 14 tasks, 3 h limit each)
# bash submit_sweep6.sh heldout    only one of: sweep6 | lq | heldout
# PART=a40 TASKS=2,3 bash submit_sweep6.sh sweep6     other partition / only some tasks (TASKS needs one array)
set -euo pipefail
: "${WORK:?WORK is not set}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PART="${PART:-a100}"; TIME="${TIME:-03:00:00}"; MAXPAR="${MAXPAR:-8}"
WHICH=("${@:-sweep6 lq heldout}")
read -r -a WHICH <<< "${WHICH[*]}"
if [[ -n "${TASKS:-}" && ${#WHICH[@]} -ne 1 ]]; then echo "TASKS=... needs exactly one array name"; exit 1; fi
declare -A RANGE=([sweep6]=0-5 [lq]=0-5 [heldout]=0-13)
mkdir -p "$WORK/steering-benchmark/logs"; cd "$WORK/steering-benchmark"
for w in "${WHICH[@]}"; do
    [[ -n "${RANGE[$w]:-}" ]] || { echo "unknown array '$w' (sweep6 | lq | heldout)"; exit 1; }
    sbatch --partition="$PART" --gres=gpu:"$PART":1 --time="$TIME" --array="${TASKS:-${RANGE[$w]}}%$MAXPAR" "$HERE/$w.sbatch"
done
