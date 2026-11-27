#!/bin/bash
# Ночной прогон на Mac: недостающие кандидаты для «мозаики» (L20 и варианты) + слои 19/21 для 20 худших пар.
# Запуск из папки репозитория steering-benchmark с активированным окружением:
#   caffeinate -is bash night_mac.sh
# Прерванный прогон можно просто запустить снова: готовые файлы пар пропускаются.
set -u
OUT=generations/tiny-aya-global/steer_mac_night
LOG=artifacts/night_mac.log
mkdir -p artifacts
ALL=$(python -c "h='ar de en es fr ja zh ru hi ko'.split(); print(' '.join(f'{s}:{t}' for s in h for t in h if s!=t))")

for phase in 1 2; do
  echo "=== фаза $phase: $(date)" | tee -a $LOG
  python steer_multi.py --configs night_phase$phase.json --pairs $ALL --out-root $OUT --batch-size 35 2>&1 | tee -a $LOG
done

# язык ответов (fastText, без судьи) — отдельно от ответов, чтобы завтрашний судья их не пропустил
echo "=== LFS: $(date)" | tee -a $LOG
for d in $OUT/*/; do
  name=$(basename "$d")
  [ "$name" = "_lfs" ] && continue
  python evaluate_items.py --gen-dir "$d" --skip-judge --out-dir "$OUT/_lfs/$name" 2>&1 | grep -E "scoring|overall" | tee -a $LOG
done

python - <<'PY' 2>&1 | tee -a $LOG
import pandas as pd, pathlib
root = pathlib.Path("generations/tiny-aya-global/steer_mac_night/_lfs")
x = pd.concat([pd.read_json(p, lines=True).assign(cfg=p.parent.name) for p in root.glob("*/items.jsonl")])
t = x.groupby(["pair", "cfg"]).lfs.mean().unstack()
pd.set_option("display.width", 200)
print(t.round(3).to_string())
print("\nсредний LFS по вариантам:\n", x.groupby("cfg").lfs.mean().round(3).to_string())
PY
echo "=== готово: $(date)" | tee -a $LOG
