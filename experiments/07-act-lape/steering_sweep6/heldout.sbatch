#!/bin/bash -l
#SBATCH --job-name=steering-heldout
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
#SBATCH --export=NONE
# partition, GPU and time come from submit_sweep6.sh
set -uo pipefail
unset SLURM_EXPORT_ENV
: "${WORK:?WORK directory is unavailable in the Slurm job}"
BASE="$WORK/steering"
PY="$BASE/venv312/bin/python"
REPO="$BASE/steering-benchmark"
PROJECT="$WORK/steering-benchmark"
AYA=CohereLabs/tiny-aya-global
LLAMA=meta-llama/Llama-3.1-8B-Instruct

# held-out questions (Language Confusion Benchmark, data/lcb): prompting baseline and the final mosaic, 1024 tokens
# kind | model | dtype | track | config file (mosaic only) | configs      (prompt: vLLM float16 like run_baseline.py)
TASKS=(
  "prompt $LLAMA bfloat16 t2    -                       -"
  "prompt $LLAMA bfloat16 t3    -                       -"
  "prompt $LLAMA bfloat16 bonus -                       -"
  "prompt $AYA   float16  t2    -                       -"
  "prompt $AYA   float16  t3    -                       -"
  "prompt $AYA   float16  bonus -                       -"
  "steer  $LLAMA bfloat16 t2    llama_t2_mosaic.json    mos1024_A mos1024_B"
  "steer  $LLAMA bfloat16 t2    llama_t2_mosaic.json    mos1024_C mos1024_D"
  "steer  $LLAMA bfloat16 t3    llama_t3_mosaic.json    mos1024_A mos1024_B mos1024_C"
  "steer  $LLAMA bfloat16 bonus llama_bonus_mosaic.json mos1024_A mos1024_B"
  "steer  $AYA   float16  t2    aya_t2_mosaic.json      mos1024_A"
  "steer  $AYA   float16  t2    aya_t2_mosaic.json      mos1024_B"
  "steer  $AYA   float16  t3    aya_t3_mosaic.json      mos1024_A"
  "steer  $AYA   float16  bonus aya_bonus_mosaic.json   mos1024_A"
)
read -r KIND MODEL DTYPE TRACK CONF ONLY <<< "${TASKS[${SLURM_ARRAY_TASK_ID:?run as an array job}]}"
MODEL_NAME="${MODEL##*/}"
OUT_ROOT="$PROJECT/generations/heldout/$MODEL_NAME/$TRACK"
echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} | $KIND | $MODEL | $TRACK | $ONLY | $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
getent hosts proxy >/dev/null && export http_proxy=http://proxy:80 https_proxy=http://proxy:80 \
                                        HTTP_PROXY=http://proxy:80 HTTPS_PROXY=http://proxy:80
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

# copy only the current revision of each model (no Llama original/*.pth) to node-local NVMe
SRC_HUB="$BASE/hf_cache/hub"
export HF_HOME="${TMPDIR:?}/hf_cache"
copy_model() {
    local m="models--${1//\//--}" rev
    [[ -d "$SRC_HUB/$m" ]] || { echo "missing $SRC_HUB/$m" >&2; return 1; }
    rev=$(cat "$SRC_HUB/$m/refs/main")
    mkdir -p "$HF_HOME/hub/$m/refs" "$HF_HOME/hub/$m/snapshots/$rev"
    cp "$SRC_HUB/$m/refs/main" "$HF_HOME/hub/$m/refs/"
    if command -v rsync >/dev/null; then
        rsync -aL --exclude 'original/' "$SRC_HUB/$m/snapshots/$rev/" "$HF_HOME/hub/$m/snapshots/$rev/"
    else
        cp -rL "$SRC_HUB/$m/snapshots/$rev/." "$HF_HOME/hub/$m/snapshots/$rev/"
    fi
}
for m in "$MODEL" Qwen/Qwen3-8B facebook/fasttext-language-identification; do copy_model "$m" || exit 2; done
STATS="$TMPDIR/stats.pt"
SHARED="$REPO/artifacts/diffmean_stats_${MODEL_NAME}_cuda_${DTYPE}.pt"
[[ -f "$SHARED" ]] && cp "$SHARED" "$STATS"
cd "$REPO"
[[ -f data/lcb/en.txt ]] || { echo "data/lcb missing - run prep_sweep6.sh" >&2; exit 2; }
echo "$(date +%H:%M) generation"
if [[ "$KIND" == prompt ]]; then
    "$PY" baseline_subset.py --model "$MODEL" --track "$TRACK" --questions-dir data/lcb --out "$OUT_ROOT/prompt" \
        || { echo "generation failed" >&2; exit 3; }
    DIRS="$OUT_ROOT/prompt"
else
    "$PY" steer_v6.py --model "$MODEL" --dtype "$DTYPE" --track "$TRACK" --configs "night_configs/$CONF" --only $ONLY \
        --out-root "$OUT_ROOT" --stats-path "$STATS" --questions-dir data/lcb --num-questions 0 --skip-missing-sources \
        --max-new-tokens 1024 --batch-size 64 || { echo "generation failed" >&2; exit 3; }
    DIRS=$(for n in $ONLY; do echo "$OUT_ROOT/$n"; done)
fi
status=0
for D in $DIRS; do
    [[ -d "$D" ]] || continue
    [[ -s "$D/scores.json" ]] && { echo "$D already scored"; continue; }
    echo "$(date +%H:%M) scoring $D"
    if [[ "$TRACK" == bonus ]]; then
        "$PY" evaluate_refusal.py --gen-dir "$D" --out-dir "$D" || status=5
    else
        "$PY" evaluate_items.py --gen-dir "$D" --out-dir "$D" --judge-model Qwen/Qwen3-8B --dtype bfloat16 || status=5
    fi
done
echo "$(date +%H:%M) finished with status $status"
exit $status
