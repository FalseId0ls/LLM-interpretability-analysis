#!/bin/bash
# Финальный прогон tiny-aya: 9 вариантов steering (405 пар-прогонов) + оба промпта на 90 парах,
# судья Qwen3-8B по всему, затем мозаика с перекрёстной оценкой.
# Каждый шаг возобновляемый: если задача упрётся в лимит времени, просто отправьте её снова.
#
# SLURM (имена раздела и ресурса проверьте в документации кластера):
#SBATCH --job-name=steering-final
#SBATCH --gres=gpu:a100:1
#SBATCH --time=06:00:00
#SBATCH --output=steering-final-%j.log
#   sbatch run_final.sh      или в интерактивной сессии на GPU-узле:   bash run_final.sh
set -uo pipefail
# NHR@FAU: интернет с вычислительных узлов только через прокси
getent hosts proxy >/dev/null && export http_proxy=http://proxy:80 https_proxy=http://proxy:80 HTTP_PROXY=http://proxy:80 HTTPS_PROXY=http://proxy:80
WORK=${WORK:-$HOME}
BASE=$WORK/steering
export HF_HOME=$BASE/hf_cache
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}        # всё скачано setup.sh; 0, если на узле есть интернет
PY=$BASE/venv312/bin/python
cd $BASE/steering-benchmark
GEN=generations/tiny-aya-global
ALL=$($PY -c "h='ar de en es fr ja zh ru hi ko'.split(); print(' '.join(f'{s}:{t}' for s in h for t in h if s!=t))")
nvidia-smi --query-gpu=name,memory.total --format=csv
t() { date +%H:%M; }

echo "=== $(t) 1. генерация steering (~1.5 ч)"
$PY steer_multi.py --configs configs_final.json --pairs $ALL --out-root $GEN/final --batch-size 140

echo "=== $(t) 2. промпты-базовые линии на 90 парах (~15 мин)"
for ins in english target_native; do
  [ $(ls $GEN/t1/$ins/*_to_*.json 2>/dev/null | wc -l) -ge 90 ] && continue
  $PY run_baseline.py --track t1 -m CohereLabs/tiny-aya-global --instruction $ins --max-tokens 256 --max-model-len 4096
done

echo "=== $(t) 3. судья по всем вариантам и промптам (~1.5 ч)"
for d in $GEN/final/*/; do
  [ -f "$d/items.jsonl" ] && continue
  $PY evaluate_items.py --gen-dir "$d" --out-dir "$d" --judge-model Qwen/Qwen3-8B --dtype bfloat16
done
for ins in english target_native; do
  out=$GEN/final_prompts/prompt_$ins
  [ -f "$out/items.jsonl" ] && continue
  $PY evaluate_items.py --gen-dir $GEN/t1/$ins --out-dir $out --judge-model Qwen/Qwen3-8B --dtype bfloat16
done

echo "=== $(t) 4. мозаика и честная оценка"
$PY mosaic_cv.py --roots $GEN/final --prompt-root $GEN/final_prompts
cd $GEN && tar czf $BASE/steering_final_results.tgz final/*/items.jsonl final/*/scores.json final/mosaic_* final_prompts
echo "=== $(t) готово: $BASE/steering_final_results.tgz"
