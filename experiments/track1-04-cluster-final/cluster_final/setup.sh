#!/bin/bash
# Один раз: окружение, репозиторий, данные и модели. Запускать на login-узле (там есть интернет).
# bash setup.sh                 (после: export HF_TOKEN=... ; лучше в ~/.bashrc)
set -euo pipefail
WORK=${WORK:-$HOME}                        # на кластере обычно есть $WORK или $SCRATCH с большим диском
BASE=$WORK/steering
export HF_HOME=$BASE/hf_cache              # все модели и датасеты сюда (их увидят и вычислительные узлы)
mkdir -p $BASE && cd $BASE

[ -d steering-benchmark ] || git clone -q ${STEERING_BENCHMARK_URL} steering-benchmark
cp "$(dirname "$0")"/{steer_multi.py,evaluate_items.py,mosaic_cv.py,configs_final.json,run_final.sh} steering-benchmark/ 2>/dev/null \
  || cp {steer_multi.py,evaluate_items.py,mosaic_cv.py,configs_final.json,run_final.sh} steering-benchmark/

command -v uv >/dev/null || pip install --user -q uv
export PATH=$HOME/.local/bin:$PATH
[ -x venv312/bin/python ] || uv venv -q -p 3.12 --seed venv312
uv pip install -q --python venv312/bin/python -r steering-benchmark/requirements.txt
uv pip install -q --python venv312/bin/python "datasets>=2.19,<4" "pyarrow>=15,<20" pandas tabulate
PY=$BASE/venv312/bin/python

cd steering-benchmark
# вопросы и предложения FLORES+ для 10 языков; FLORES+ для соседей (bg, uk, gl, ca) скачиваются здесь же заранее
$PY download_data.py --out data --langs ar de en es fr ja zh ru hi ko
$PY - <<'PY'
from datasets import load_dataset
from pathlib import Path
for code, cfg in {"bg": "bul_Cyrl", "uk": "ukr_Cyrl", "gl": "glg_Latn", "ca": "cat_Latn"}.items():
    p = Path("data/train") / f"{code}.txt"
    if p.exists():
        continue
    sents = []
    for split in ("dev", "devtest"):
        ds = load_dataset("openlanguagedata/flores_plus", cfg, split=split)
        col = "text" if "text" in ds.column_names else ds.column_names[-1]
        sents += [s.strip().replace("\n", " ") for s in ds[col] if s and s.strip()]
    p.write_text("\n".join(sents) + "\n", encoding="utf-8")
    print(code, len(sents))
PY
# модели заранее в кэш
$PY -c "from huggingface_hub import snapshot_download as d; [d(m) for m in ('CohereLabs/tiny-aya-global', 'Qwen/Qwen3-8B')]; d('facebook/fasttext-language-identification', allow_patterns=['model.bin'])"
$PY -c "import vllm, torch, transformers; print('ok: vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
echo "готово: $BASE"
