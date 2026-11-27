#!/bin/bash
# Облегчённый финал tiny-aya: генерируем только недостающее, судим ночные ответы с Mac и новое,
# собираем мозаику из всех сохранённых результатов (04, 07, 09, Mac, новое).
# Архивы положите в $WORK/steering/uploads/ (steering_diffmean90_L24_a1.zip, steering_hard13.zip, steering_lagging2.zip, steer_mac_night.zip).
#SBATCH --job-name=steering-slim
#SBATCH --gres=gpu:a100:1
#SBATCH --time=03:00:00
#SBATCH --output=steering-slim-%j.log
set -uo pipefail
# NHR@FAU: интернет с вычислительных узлов только через прокси
getent hosts proxy >/dev/null && export http_proxy=http://proxy:80 https_proxy=http://proxy:80 HTTP_PROXY=http://proxy:80 HTTPS_PROXY=http://proxy:80
WORK=${WORK:-$HOME}
BASE=$WORK/steering
export HF_HOME=$BASE/hf_cache
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
PY=$BASE/venv312/bin/python
REPO=$BASE/steering-benchmark
GEN=$REPO/generations/tiny-aya-global
cd $REPO
mkdir -p $GEN
t() { date +%H:%M; }

echo "=== $(t) 0. распаковка сохранённых результатов"
for z in $BASE/uploads/*.zip; do
  [ -e "$z" ] || continue
  if unzip -Z1 "$z" | head -1 | grep -q '^generations/'; then unzip -q -n "$z" -d $REPO; else unzip -q -n "$z" -d $GEN; fi
  echo "  $(basename $z)"
done
ls $GEN

echo "=== $(t) 1. генерация недостающего (166 пар-прогонов, ~35 мин)"
ALL=$($PY -c "h='ar de en es fr ja zh ru hi ko'.split(); print(' '.join(f'{s}:{t}' for s in h for t in h if s!=t))")
$PY steer_multi.py --configs configs_slim.json --pairs $ALL --out-root $GEN/slim --batch-size 140

echo "=== $(t) 2. судья: ночные ответы с Mac и новое (~20 тыс. ответов, ~50 мин)"
for d in $GEN/steer_mac_night/*/ $GEN/slim/*/; do
  [ -d "$d" ] || continue
  case "$(basename $d)" in _*) continue;; esac
  [ -f "$d/items.jsonl" ] && continue
  $PY evaluate_items.py --gen-dir "$d" --out-dir "$d" --judge-model Qwen/Qwen3-8B --dtype bfloat16
done

echo "=== $(t) 3. мозаика из всех источников (новые первыми) и честная оценка"
$PY mosaic_cv.py --roots $GEN/slim $GEN/steer_mac_night $GEN/steer_lagging2 $GEN/steer_hard13 $GEN/diffmean90 --out $GEN/mosaic
cd $GEN && tar czf $BASE/steering_slim_results.tgz mosaic slim/*/items.jsonl steer_mac_night/*/items.jsonl
echo "=== $(t) готово: $BASE/steering_slim_results.tgz"
