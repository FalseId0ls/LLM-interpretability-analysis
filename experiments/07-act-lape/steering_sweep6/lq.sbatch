#!/bin/bash -l
#SBATCH --job-name=steering-lq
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

# language-quality judge (Qwen3-8B) over finished generation folders; no generation
G="$PROJECT/generations"
L8=Llama-3.1-8B-Instruct
TA=tiny-aya-global
TASKS=(
  "$G/sweep5/$L8/t2/mos1024_A $G/sweep5/$L8/t2/mos1024_B $G/sweep5/$L8/t2/mos1024_C $G/sweep5/$L8/t2/mos1024_D $G/full-kall/$L8/t2/english $G/night/$L8/t2/L16_a1"
  "$G/sweep5/$L8/t3/mos1024_A $G/sweep5/$L8/t3/mos1024_B $G/sweep5/$L8/t3/mos1024_C $G/full-kall/$L8/t3/ja/english $G/full-kall/$L8/t3/ru/english $G/full-kall/$L8/t3/de/english"
  "$G/sweep5/$L8/bonus/mos1024_A $G/sweep5/$L8/bonus/mos1024_B $G/full-kall/$L8/bonus/refusal"
  "$G/sweep5/$TA/t2/mos1024_A $G/sweep5/$TA/t2/mos1024_B $G/full-kall/$TA/t2/english"
  "$G/sweep5/$TA/t3/mos1024_A $G/full-kall/$TA/t3/ja/english $G/full-kall/$TA/t3/ru/english $G/full-kall/$TA/t3/de/english"
  "$G/sweep5/$TA/bonus/mos1024_A $G/full-kall/$TA/bonus/refusal $G/sweep2/$TA/bonus/ref50 $G/night/$TA/bonus/ref_a1 $G/sweep3/$TA/bonus/ref50_dec64"
)
DIRS="${TASKS[${SLURM_ARRAY_TASK_ID:?run as an array job}]}"
echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} | LQ judge | $(hostname)"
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
for m in Qwen/Qwen3-8B; do copy_model "$m" || exit 2; done
cd "$REPO"
existing=""
for d in $DIRS; do [[ -d "$d" ]] && existing="$existing $d" || echo "missing folder (skipped): $d"; done
"$PY" evaluate_lq.py --gen-dirs $existing || exit 5
echo "$(date +%H:%M) finished with status 0"
