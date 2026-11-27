#!/bin/bash -l
#SBATCH --job-name=steering-sweep5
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
# model | dtype | track | config file | max new tokens | batch | configs
TASKS=(
  "$LLAMA bfloat16 t2    llama_t2_instr.json    256  140 instr16_a1 instr16_a2 instr12_a1 win16_instr16"
  "$LLAMA bfloat16 bonus llama_bonus_instr.json 256  140 instr_ref16_a1 instr_ref16_a2 ref10_instr_en16"
  "$LLAMA bfloat16 t2    llama_t2_rep.json      256  140 win16_repmid100 win16_repmid300 win16_replate100"
  "$LLAMA bfloat16 t2    llama_t2_norm.json     256  140 renorm win16_renorm rot10"
  "$LLAMA bfloat16 t2    llama_t2_norm.json     256  140 rot20 rot30 win16_rot20"
  "$LLAMA bfloat16 t2    llama_t2_fa.json       256  140 fa_con_b1_voc1_win16 fa_con_b1_win16"
  "$AYA   float16  t2    aya_t2_fa.json         256  140 fa_con_b1_voc1 fa_con_b1"
  "$LLAMA bfloat16 t2    llama_t2_mosaic.json   1024 64  mos1024_A"
  "$LLAMA bfloat16 t2    llama_t2_mosaic.json   1024 64  mos1024_B"
  "$LLAMA bfloat16 t2    llama_t2_mosaic.json   1024 64  mos1024_C"
  "$LLAMA bfloat16 t2    llama_t2_mosaic.json   1024 64  mos1024_D"
  "$LLAMA bfloat16 t3    llama_t3_mosaic.json   1024 64  mos1024_A"
  "$LLAMA bfloat16 t3    llama_t3_mosaic.json   1024 64  mos1024_B"
  "$LLAMA bfloat16 t3    llama_t3_mosaic.json   1024 64  mos1024_C"
  "$LLAMA bfloat16 bonus llama_bonus_mosaic.json 1024 64 mos1024_A"
  "$LLAMA bfloat16 bonus llama_bonus_mosaic.json 1024 64 mos1024_B"
  "$AYA   float16  t2    aya_t2_mosaic.json     1024 64  mos1024_A"
  "$AYA   float16  t2    aya_t2_mosaic.json     1024 64  mos1024_B"
  "$AYA   float16  t3    aya_t3_mosaic.json     1024 64  mos1024_A"
  "$AYA   float16  bonus aya_bonus_mosaic.json  1024 64  mos1024_A"
)
read -r MODEL DTYPE TRACK CONF MAXTOK BATCH ONLY <<< "${TASKS[${SLURM_ARRAY_TASK_ID:?run as an array job}]}"
MODEL_NAME="${MODEL##*/}"
OUT_ROOT="$PROJECT/generations/sweep5/$MODEL_NAME/$TRACK"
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
"$PY" steer_v5.py --model "$MODEL" --dtype "$DTYPE" --track "$TRACK" \
    --configs "night_configs/$CONF" --only $ONLY --out-root "$OUT_ROOT" --stats-path "$STATS" \
    --max-new-tokens "$MAXTOK" --batch-size "$BATCH" || { echo "generation failed" >&2; exit 3; }

expected() {   # number of pairs an out-name covers (configs may be restricted to some targets)
"$PY" - "night_configs/$CONF" "$1" "$TRACK" <<'PY'
import json, sys
sys.path.insert(0, ".")
from steering import languages as L
conf, out, track = sys.argv[1:]
cs = [c for c in json.load(open(conf)) if c.get("out", c["name"]) == out]
pairs = [p for t in L.T3_TARGETS for p in L.pairs("t3", t)] if track == "t3" else L.pairs(track)
print(len({(s, t) for c in cs for s, t in pairs
           if t in c.get("targets", [t]) and f"{s}_to_{t}" in c.get("pairs", [f"{s}_to_{t}"])}))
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
