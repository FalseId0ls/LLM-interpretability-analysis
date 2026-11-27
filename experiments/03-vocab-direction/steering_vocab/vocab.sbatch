#!/bin/bash -l
#SBATCH --job-name=steering-vocab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
#SBATCH --export=NONE
# partition, GPU and time come from submit_night.sh
set -uo pipefail
unset SLURM_EXPORT_ENV
: "${WORK:?WORK directory is unavailable in the Slurm job}"
BASE="$WORK/steering"
PY="$BASE/venv312/bin/python"
REPO="$BASE/steering-benchmark"
PROJECT="$WORK/steering-benchmark"
AYA=CohereLabs/tiny-aya-global
LLAMA=meta-llama/Llama-3.1-8B-Instruct

# model | dtype | track | config file | config (out-name) to run
TASKS=(
  "$AYA   float16  t3 aya_t3_vocab.json   ja_base ja_voc1 ja_voc2 ja_voc4 ja_voc2_mid ja_voc2_enzh"
  "$AYA   float16  t2 aya_t2_vocab.json   voc1 voc2 voc4 voc2_mid"
  "$LLAMA bfloat16 t3 llama_t3_vocab.json ja_voc1 ja_voc2 ja_voc4 ja_voc2_mid ja_voc2_enzh"
  "$LLAMA bfloat16 t2 llama_t2_vocab.json fa_voc1 fa_voc2 fa_voc4 fa_voc2_mid mtsw_a0.75_voc2 mtsw_a0.75_voc4 mtsw_a0.75_voc8 mtsw_a0.75_voc4_mid mtsw_L14_voc2"
)
read -r MODEL DTYPE TRACK CONF ONLY <<< "${TASKS[${SLURM_ARRAY_TASK_ID:?run as an array job}]}"
MODEL_NAME="${MODEL##*/}"
OUT_ROOT="$PROJECT/generations/vocab/$MODEL_NAME/$TRACK"
echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} | $MODEL | $DTYPE | $TRACK | $CONF | $ONLY | $(hostname)"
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
for m in "$MODEL" Qwen/Qwen3-8B facebook/fasttext-language-identification; do
    copy_model "$m" || exit 2
done
echo "$(date +%H:%M) models copied: $(du -sh "$HF_HOME" | cut -f1)"

# language means: start from the shared cache (read-only), write to a private copy
STATS="$TMPDIR/stats.pt"
SHARED="$REPO/artifacts/diffmean_stats_${MODEL_NAME}_cuda_${DTYPE}.pt"
[[ -f "$SHARED" ]] && cp "$SHARED" "$STATS"

cd "$REPO"
echo "$(date +%H:%M) generation"
"$PY" steer_vocab.py --model "$MODEL" --dtype "$DTYPE" --track "$TRACK" \
    --configs "night_configs/$CONF" --only $ONLY --out-root "$OUT_ROOT" --stats-path "$STATS" \
    --max-new-tokens 256 --batch-size 140 || { echo "generation failed" >&2; exit 3; }

expected() {   # number of pairs an out-name covers (configs may be restricted to some targets)
"$PY" - "night_configs/$CONF" "$1" "$TRACK" <<'PY'
import json, sys
sys.path.insert(0, ".")
from steering import languages as L
conf, out, track = sys.argv[1:]
cs = [c for c in json.load(open(conf)) if c.get("out", c["name"]) == out]
pairs = [p for t in L.T3_TARGETS for p in L.pairs("t3", t)] if track == "t3" else L.pairs(track)
print(len({(s, t) for c in cs for s, t in pairs if t in c.get("targets", [t])}))
PY
}
status=0
for name in $ONLY; do
    D="$OUT_ROOT/$name"
    EXPECTED=$(expected "$name")
    n=$(ls "$D"/*_to_*.json 2>/dev/null | wc -l)
    if (( n != EXPECTED )); then echo "$name: only $n/$EXPECTED pair files - not scoring" >&2; status=4; continue; fi
    if [[ -s "$D/scores.json" ]]; then echo "$name: already scored"; continue; fi
    echo "$(date +%H:%M) scoring $name ($n pairs)"
    if [[ "$TRACK" == bonus ]]; then
        "$PY" evaluate_refusal.py --gen-dir "$D" --out-dir "$D" || status=5
    else
        "$PY" evaluate_items.py --gen-dir "$D" --out-dir "$D" --judge-model Qwen/Qwen3-8B --dtype bfloat16 || status=5
    fi
done
echo "$(date +%H:%M) finished with status $status | results: $OUT_ROOT"
exit $status
