#!/usr/bin/env bash
# Login node (needs internet for the git clone): install code + configs, build the held-out question set.
#   bash ~/steering_sweep6/prep_sweep6.sh
set -uo pipefail
: "${WORK:?WORK is not set}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$WORK/steering/steering-benchmark"
PY="$WORK/steering/venv312/bin/python"
G="$WORK/steering-benchmark/generations"
ok=1

cp "$HERE"/{steer_v6.py,evaluate_items.py,evaluate_lq.py,baseline_subset.py,make_lcb_questions.py} "$REPO/" || exit 1
mkdir -p "$REPO/night_configs" && cp "$HERE"/configs/*.json "$REPO/night_configs/" || exit 1
mkdir -p "$WORK/steering-benchmark/logs"
echo "code + configs installed in $REPO"

# FLORES sentences of all 20 track languages (LAPE neuron statistics)
for l in ar de en es fr ja zh ru hi ko cs el fa vi uk mt no sw th tr; do
    [[ -s "$REPO/data/train/$l.txt" ]] || { echo "MISSING $REPO/data/train/$l.txt"; ok=0; }
done
# earlier results the new jobs build on
for d in "$G/night/Llama-3.1-8B-Instruct/t2/L16_a1" \
         "$G/sweep5/Llama-3.1-8B-Instruct/t2/mos1024_A" "$G/sweep5/tiny-aya-global/bonus/mos1024_A" \
         "$G/full-kall/Llama-3.1-8B-Instruct/t2/english"; do
    [[ -d "$d" ]] || { echo "MISSING $d"; ok=0; }
done

# held-out questions: Language Confusion Benchmark (Marchisio et al., EMNLP 2024), monolingual prompts
LCB="$HOME/lcb"
if [[ ! -d "$LCB/test_sets/monolingual" ]]; then
    [[ -d "$LCB/repo" ]] || git clone --depth 1 https://github.com/for-ai/language-confusion "$LCB/repo" \
        || { echo "git clone failed - is there internet on this node?"; exit 1; }
    unzip -q -o "$LCB/repo/test_sets.zip" -d "$LCB" || { echo "unzip failed"; exit 1; }
fi
cd "$REPO" || exit 1
HF_HUB_OFFLINE=1 HF_HOME="$WORK/steering/hf_cache" "$PY" make_lcb_questions.py --lcb-dir "$LCB/test_sets" --per-lang 40 \
    || { echo "make_lcb_questions.py failed"; exit 1; }
n=$(ls data/lcb/*.txt 2>/dev/null | wc -l)
echo "data/lcb: $n languages: $(cd data/lcb && ls *.txt | sed 's/.txt//' | tr '\n' ' ')"
[[ -s data/lcb/en.txt ]] || { echo "MISSING data/lcb/en.txt"; ok=0; }

if (( ok )); then
    echo "Ready. Next (separate command): bash $HERE/submit_sweep6.sh"
else
    echo "Something is missing (see above) - tell me before submitting."
fi
