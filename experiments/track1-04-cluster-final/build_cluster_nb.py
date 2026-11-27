"""Builds 10_cluster_final.ipynb: the final tiny-aya mosaic run as a Jupyter notebook for a cluster A100."""
from pathlib import Path
from nbbuild import md, code, write

HERE = Path(__file__).parent / "cluster_final"
SRC = {n: (HERE / n).read_text(encoding="utf-8") for n in ("steer_multi.py", "evaluate_items.py", "mosaic_cv.py", "run_final.sh")}
CONFIGS = (HERE / "configs_final.json").read_text(encoding="utf-8")

SETTINGS = r'''
import os, sys, json, subprocess, time
from pathlib import Path

BASE = Path(os.environ.get("WORK", Path.home())) / "steering"     # поменяйте, если большой диск называется иначе ($SCRATCH, ...)
REPO = BASE / "steering-benchmark"
PY = str(BASE / "venv312" / "bin" / "python")                 # отдельный Python 3.12 с версиями пакетов организаторов
os.environ["HF_HOME"] = str(BASE / "hf_cache")                 # модели и датасеты (~25 ГБ)
os.environ["PYTHONUNBUFFERED"] = "1"                           # вывод скриптов сразу, а не в конце
GEN = REPO / "generations" / "tiny-aya-global"
BASE.mkdir(parents=True, exist_ok=True)

# на кластерах NHR@FAU вычислительные узлы (и Jupyter на них) выходят в интернет только через прокси
import socket
try:
    socket.gethostbyname("proxy")
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.setdefault(k, "http://proxy:80")
    print("интернет через прокси http://proxy:80")
except OSError:
    pass

def sh(cmd, cwd=None):
    """Команда с выводом в ячейку (без прогресс-баров); возвращает код выхода."""
    print(f"$ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, cwd=cwd or (REPO if REPO.exists() else BASE),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=os.environ.copy())
    for line in p.stdout:
        if not any(s in line for s in ("it/s]", "s/it]", "Processed prompts")):
            print(line, end="")
    return p.wait()

sh("nvidia-smi --query-gpu=name,memory.total --format=csv", cwd=BASE)
print("BASE =", BASE)
'''

TOKEN = r'''
from getpass import getpass
os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN") or getpass("HF token (tiny-aya и FLORES+): ")
print("токен задан")
'''

INSTALL = r'''
# ~5 мин; повторный запуск ничего не переустанавливает
if not REPO.exists():
    sh("git clone -q ${STEERING_BENCHMARK_URL} steering-benchmark", cwd=BASE)
sh(f"{sys.executable} -m pip install -q --user uv", cwd=BASE)
UV = str(Path.home() / ".local" / "bin" / "uv") if not subprocess.run("command -v uv", shell=True, capture_output=True).stdout else "uv"
if not Path(PY).exists():
    sh(f"{UV} venv -q -p 3.12 --seed {BASE / 'venv312'}", cwd=BASE)
sh(f"{UV} pip install -q --python {PY} -r requirements.txt")
sh(f'{UV} pip install -q --python {PY} "datasets>=2.19,<4" "pyarrow>=15,<20" pandas tabulate')
sh(f"{PY} -c \"import vllm, torch, transformers; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())\"")
'''

DATA = r'''
# вопросы + FLORES+ для 10 языков и соседей (bg, uk, gl, ca); модели в кэш. ~5–10 мин
sh(f"{PY} download_data.py --out data --langs ar de en es fr ja zh ru hi ko")
(REPO / "_get_neighbors.py").write_text("""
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
        sents += [s.strip().replace(chr(10), " ") for s in ds[col] if s and s.strip()]
    p.write_text(chr(10).join(sents) + chr(10), encoding="utf-8")
    print(code, len(sents))
""")
sh(f"{PY} _get_neighbors.py")
sh(f"{PY} -c \"from huggingface_hub import snapshot_download as d; [d(m) for m in ('CohereLabs/tiny-aya-global', 'Qwen/Qwen3-8B')]; "
   f"d('facebook/fasttext-language-identification', allow_patterns=['model.bin']); print('модели в кэше')\"")
for part in ("validation", "train"):
    print(part, sorted(p.stem for p in (REPO / "data" / part).glob("*.txt")))
'''

GENERATE = r'''
# 9 вариантов steering, 405 пар-прогонов × 70 вопросов (~28 тыс. ответов): ~1.5 ч на A100
ALL = " ".join(f"{s}:{t}" for s in "ar de en es fr ja zh ru hi ko".split() for t in "ar de en es fr ja zh ru hi ko".split() if s != t)
t0 = time.time()
sh(f"{PY} steer_multi.py --configs configs_final.json --pairs {ALL} --out-root {GEN / 'final'} --batch-size 140")
print(f"\n=== {(time.time() - t0) / 60:.0f} мин")
'''

BASELINES = r'''
# оба промпта на 90 парах официальным run_baseline.py (~15 мин)
for ins in ("english", "target_native"):
    if len(list((GEN / "t1" / ins).glob("*_to_*.json"))) >= 90:
        print(ins, "уже есть"); continue
    sh(f"{PY} run_baseline.py --track t1 -m CohereLabs/tiny-aya-global --instruction {ins} --max-tokens 256 --max-model-len 4096")
'''

JUDGE = r'''
# судья Qwen3-8B (bf16) по всем ответам, с оценкой каждого ответа (~1.5 ч)
def judge(gen_dir, out_dir):
    if (out_dir / "items.jsonl").exists():
        print(out_dir.name, "уже оценено"); return
    t0 = time.time()
    sh(f"{PY} evaluate_items.py --gen-dir {gen_dir} --out-dir {out_dir} --judge-model Qwen/Qwen3-8B --dtype bfloat16")
    print(f"--- {out_dir.name}: {(time.time() - t0) / 60:.1f} мин\n")

for d in sorted(p for p in (GEN / "final").iterdir() if p.is_dir()):
    judge(d, d)
for ins in ("english", "target_native"):
    judge(GEN / "t1" / ins, GEN / "final_prompts" / f"prompt_{ins}")
'''

MOSAIC = r'''
sh(f"{PY} mosaic_cv.py --steer-root {GEN / 'final'} --prompt-root {GEN / 'final_prompts'}")
'''

PACK = r'''
sh(f"tar czf {BASE / 'steering_final_results.tgz'} final/*/items.jsonl final/*/scores.json final/mosaic_* final_prompts", cwd=GEN)
print("архив:", BASE / "steering_final_results.tgz")
'''

BACKGROUND = r'''
# ВАРИАНТ Б: всё в фоне одной командой (переживает закрытие браузера; вывод — в лог)
sh(f"nohup bash run_final.sh > {BASE / 'run_final.log'} 2>&1 &")
'''

TAIL = r'''
# следить за фоновым прогоном (запускайте эту ячейку время от времени)
sh(f"grep -E '^===|\\] [0-9]+ answers|overall|код|мин' {BASE / 'run_final.log'} | tail -n 25", cwd=BASE)
'''

cells = [
    md("""
# Steering: финальный прогон tiny-aya на A100 (мозаика steering)

1. ставит репозиторий Steering и окружение организаторов (Python 3.12, vLLM 0.10.1);
2. генерирует **9 вариантов steering** (L24, L20, L20 α = 1.25, L20 + контраст с соседями для ru/de/es/zh/ja; для zh и ja ещё 5 вариантов против латиницы и зацикливания) — 405 пар-прогонов × 70 вопросов;
3. генерирует **оба промпта** на 90 парах (официальный `run_baseline.py`);
4. судья **Qwen3-8B** по всем ответам, с оценкой каждого;
5. **мозаика**: вариант на целевой язык + свой вариант для пары, если он лучше > 0.02; **честная оценка** — 20 стратифицированных разбиений вопросов пополам (подбор на одной половине, оценка на другой) и выбор по всем 70 для сабмишена (`mosaic_submission.json`).

**Два способа запуска.** А — ячейки по порядку (вывод в ноутбуке; если браузер закроется, процесс продолжится, но вывод ячейки пропадёт). Б — после шагов 1–4 одной ячейкой в фоне с логом (надёжнее для ~4 ч). Всё возобновляемое: повторный запуск пропускает готовое.

На A100: установка + данные ~15 мин, генерация ~1.5 ч, промпты ~15 мин, судья ~1.5 ч.
"""),
    md("## 1. Настройки"),
    code(SETTINGS),
    code(TOKEN),
    md("## 2. Установка"),
    code(INSTALL),
    md("## 3. Данные и модели (нужен интернет)"),
    code(DATA),
    md("## 4. Скрипты и варианты"),
    code("%%writefile {REPO}/steer_multi.py\n" + SRC["steer_multi.py"]),
    code("%%writefile {REPO}/evaluate_items.py\n" + SRC["evaluate_items.py"]),
    code("%%writefile {REPO}/mosaic_cv.py\n" + SRC["mosaic_cv.py"]),
    code("%%writefile {REPO}/run_final.sh\n" + SRC["run_final.sh"]),
    code("(REPO / 'configs_final.json').write_text('''" + CONFIGS + "''')\n"
         "print([c['name'] for c in json.loads((REPO / 'configs_final.json').read_text())])"),
    md("## 5А. По шагам\n\n### Генерация steering (~1.5 ч)"),
    code(GENERATE),
    md("### Промпты на 90 парах (~15 мин)"),
    code(BASELINES),
    md("### Судья (~1.5 ч)"),
    code(JUDGE),
    md("### Мозаика и честная оценка"),
    code(MOSAIC),
    code(PACK),
    md("## 5Б. Или всё в фоне (вместо 5А)\n\nЗапускает `run_final.sh` (те же шаги) через `nohup`: прогон продолжится, даже если закрыть браузер. Прогресс — следующей ячейкой."),
    code(BACKGROUND),
    code(TAIL),
]
write(str(Path(__file__).parent / "10_cluster_final.ipynb"), cells)
print("written")
