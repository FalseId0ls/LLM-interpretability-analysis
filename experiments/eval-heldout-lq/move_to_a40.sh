#!/usr/bin/env bash
# Move tasks that are still PENDING on a100 to a40. Running / finished tasks are never touched.
#   bash ~/steering_sweep6/move_to_a40.sh sweep6 0,2
#   bash ~/steering_sweep6/move_to_a40.sh heldout 0,6-7
set -uo pipefail
ARR="${1:?array: sweep6 | lq | heldout}"; WANT="${2:?task ids, e.g. 0,2 or 6-9}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ids=()
for tok in ${WANT//,/ }; do
    if [[ "$tok" == *-* ]]; then ids+=($(seq "${tok%-*}" "${tok#*-}")); else ids+=("$tok"); fi
done
queue=$(squeue -u "$USER" -r -h -p a100 -n "steering-$ARR" -o "%F %K %T")
moved=()
for t in "${ids[@]}"; do
    line=$(awk -v t="$t" '$2 == t' <<< "$queue" | head -1)
    st=$(awk '{print $3}' <<< "$line")
    case "$st" in
        PENDING) if scancel "$(awk '{print $1 "_" $2}' <<< "$line")"; then moved+=("$t"); echo "task $t: removed from a100"; fi ;;
        "")      echo "task $t: not waiting on a100 (finished, failed or already moved) - skipped" ;;
        *)       echo "task $t: $st on a100 - left alone" ;;
    esac
done
(( ${#moved[@]} )) || { echo "nothing to move"; exit 0; }
list=$(IFS=,; echo "${moved[*]}")
echo "resubmitting $ARR tasks $list on a40"
PART=a40 TIME="${TIME:-08:00:00}" TASKS="$list" bash "$HERE/submit_sweep6.sh" "$ARR"
