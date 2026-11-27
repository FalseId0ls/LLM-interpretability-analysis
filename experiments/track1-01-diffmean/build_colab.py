"""Builds 03_colab_official_eval.ipynb: official Steering baselines on all 90 track-1 pairs + official judge."""
from nbbuild import md, code, write

CONFIG = r'''
# ---- настройки (перезапустите эту ячейку после перезапуска среды) ----
import os, json, subprocess, shutil, time
from pathlib import Path

ROOT = Path("/content/steering-benchmark")
PY = "/content/venv312/bin/python"     # отдельный Python 3.12 с пакетами организаторов (Colab сам на 3.13)
MODEL = "CohereLabs/tiny-aya-global"
MODEL_NAME = MODEL.split("/")[-1]
MAX_TOKENS = 256                      # как в ваших прогонах на Mac
INSTRUCTIONS = ["english", "target_native"]
HIGH = ["ar", "de", "en", "es", "fr", "ja", "zh", "ru", "hi", "ko"]
MY_PAIRS = ["de_to_en", "de_to_ko", "de_to_hi", "de_to_ru", "de_to_ar", "de_to_ja", "de_to_zh",
            "zh_to_ko", "ja_to_ru", "hi_to_ar", "ru_to_ja"]
STEER_ZIP = "/content/steer_gens.zip"  # zip генераций steering с Mac (необязательно)
SKIP_RUNS = {"none"}                   # прогоны steering, которые не нужно судить (LFS = 0)

def sh(cmd, cwd=ROOT):
    """Запуск команды с выводом в ячейку; возвращает код выхода."""
    print(f"$ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if not any(s in line for s in ("it/s]", "s/it]", "Processed prompts")):   # без прогресс-баров
            print(line, end="")
    return p.wait()
print("ok")
'''

MERGE = r'''
# Склеивает ответы steering с Mac: вопросы 0–29 (k30_t256) + 30–69 (q30-70_t256) → один файл на 70 вопросов.
SRC = ROOT / "generations" / MODEL_NAME / "diffmean"
DST = ROOT / "generations" / MODEL_NAME / "steer70"
PARTS = ["k30_t256", "q30-70_t256"]

def merge_steering():
    if not Path(STEER_ZIP).exists():
        print(f"нет {STEER_ZIP}: часть со steering пропущена (это нормально, если нужны только базовые линии)")
        return {}
    sh(f"unzip -q -o {STEER_ZIP} -d {ROOT}")
    runs = {}
    for part in PARTS:
        for f in (SRC / part).glob("*/*_to_*.json"):
            runs.setdefault(f.parent.name, {}).setdefault(f.name, {})[part] = f
    made = {}
    for run, pairs in sorted(runs.items()):
        if run in SKIP_RUNS:
            continue
        for pair, ps in sorted(pairs.items()):
            if len(ps) < len(PARTS):
                continue                                   # есть только одна половина вопросов
            a, b = (json.load(open(ps[p], encoding="utf-8")) for p in PARTS)
            res = sorted(a["results"] + b["results"], key=lambda r: r["question_idx"])
            if [r["question_idx"] for r in res] != list(range(70)):
                print(f"  пропуск {run}/{pair}: номера вопросов не 0–69")
                continue
            out = dict(a, results=res, settings={"merged_from": PARTS, "part_settings": [a.get("settings"), b.get("settings")]})
            (DST / run).mkdir(parents=True, exist_ok=True)
            json.dump(out, open(DST / run / pair, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            made.setdefault(run, []).append(pair)
    # итоговый метод: DiffMean L24 на всех парах + контрастный вектор только для de→ru
    base, con = "L24_a1_raw_all", "L24_a1_con-b1"
    if base in made:
        comb = DST / "combined_L24_con-ru"
        comb.mkdir(parents=True, exist_ok=True)
        for pair in made[base]:
            src = con if (pair == "de_to_ru.json" and pair in made.get(con, [])) else base
            shutil.copy(DST / src / pair, comb / pair)
        made["combined_L24_con-ru"] = sorted(made[base])
    for run, ps in made.items():
        print(f"  {run}: {len(ps)} пар по 70 вопросов")
    return made

steer_runs = merge_steering()
'''

EVAL = r'''
# Официальная оценка: LFS (fastText) + OR (судья Qwen3-8B) → LSS. Готовые папки (есть scores.json) пропускаются.
gen = ROOT / "generations" / MODEL_NAME
dirs = [gen / "t1" / ins for ins in INSTRUCTIONS]
dirs += sorted(d for d in (gen / "steer70").glob("*") if d.is_dir()) if (gen / "steer70").exists() else []
for d in dirs:
    if not list(d.glob("*_to_*.json")):
        print(f"нет файлов в {d}, пропуск"); continue
    if (d / "scores.json").exists():
        print(f"{d.name}: уже оценено"); continue
    t0 = time.time()
    rc = sh(f"{PY} evaluate.py --gen-dir {d} --judge-model {JUDGE}")
    print(f"--- {d.relative_to(gen)}: код {rc}, {(time.time() - t0) / 60:.1f} мин\n")
'''

SUMMARY = r'''
# Сводка: читает scores.json, которые написал evaluate.py
from IPython.display import Markdown, display
H = lambda a, b: 0.0 if a + b == 0 else 2 * a * b / (a + b)

def load(d):
    p = d / "scores.json"
    return json.load(open(p)) if p.exists() else None

def agg(by_pair, keys):
    rows = [by_pair[k] for k in keys if k in by_pair]
    if not rows:
        return None
    l = sum(r["lfs"] for r in rows) / len(rows); o = sum(r["or"] for r in rows) / len(rows)
    return l, o, H(l, o), len(rows)

gen = ROOT / "generations" / MODEL_NAME
methods = [(f"prompt: {ins}", gen / "t1" / ins) for ins in INSTRUCTIONS]
methods += [(f"steer: {d.name}", d) for d in sorted((gen / "steer70").glob("*"))] if (gen / "steer70").exists() else []
S = {name: load(d) for name, d in methods}

out = ["### Все 90 пар трека 1 (только базовые линии)", "", "| метод | LFS | OR | LSS | пар |", "|---|---|---|---|---|"]
for name, s in S.items():
    if s and name.startswith("prompt"):
        o = s["overall"]; out.append(f"| {name} | {o['lfs']:.3f} | {o['or']:.3f} | {o['lss']:.3f} | {o['n_pairs']} |")
out += ["", "### Ваши 11 пар, все 70 вопросов: базовые линии vs steering", "", "| метод | LFS | OR | LSS | пар |", "|---|---|---|---|---|"]
for name, s in S.items():
    a = agg(s["by_pair"], MY_PAIRS) if s else None
    if a:
        out.append(f"| {name} | {a[0]:.3f} | {a[1]:.3f} | {a[2]:.3f} | {a[3]} |")
names = [n for n, s in S.items() if s]
out += ["", "### LSS по парам (11 пар)", "", "| пара | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
for p in MY_PAIRS:
    out.append(f"| {p.replace('_to_', '→')} | " + " | ".join(
        f"{S[n]['by_pair'][p]['lss']:.3f}" if p in S[n]["by_pair"] else "–" for n in names) + " |")
tgt = {}
for name, s in S.items():
    if s and name.startswith("prompt"):
        for t, v in s["by_target_language"].items():
            tgt.setdefault(t, {})[name] = v["lss"]
out += ["", "### Базовые линии по целевому языку (LSS, 9 пар на язык)", "", "| цель | " + " | ".join(n for n in names if n.startswith("prompt")) + " |", "|---" * (1 + sum(n.startswith("prompt") for n in names)) + "|"]
for t in sorted(tgt):
    out.append(f"| {t} | " + " | ".join(f"{tgt[t].get(n, float('nan')):.3f}" for n in names if n.startswith("prompt")) + " |")
out.insert(0, f"Судья: **{JUDGE}**" + ("" if JUDGE == "Qwen/Qwen3-8B" else " (сжатая версия на T4 — не точный официальный судья)") + "\n")
text = "\n".join(out)
(ROOT / "summary_official.md").write_text(text, encoding="utf-8")
display(Markdown(text))
'''

DOWNLOAD = r'''
# Архив: все scores.json/scores.md, сводка и сгенерированные ответы базовых линий
arch = "/content/steering_official_results.zip"
sh(f"rm -f {arch} && zip -q -r {arch} summary_official.md generations/{MODEL_NAME}/t1 "
   f"$(find generations/{MODEL_NAME}/steer70 -name 'scores.*' 2>/dev/null)")
from google.colab import files
files.download(arch)
'''

GPU = r'''
cap = subprocess.run("nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader", shell=True,
                     capture_output=True, text=True).stdout.strip().splitlines()[0]
name, cc = [x.strip() for x in cap.split(",")]
if float(cc) >= 8.0:
    JUDGE = "Qwen/Qwen3-8B"
    sh("git checkout -- run_baseline.py evaluate.py")          # официальные файлы без правок
    print(f"{name}: bfloat16, официальный судья {JUDGE}")
else:
    JUDGE = "Qwen/Qwen3-8B-AWQ"
    for f in ("run_baseline.py", "evaluate.py"):
        p = ROOT / f
        p.write_text(p.read_text(encoding="utf-8").replace('dtype="bfloat16"', 'dtype="float16"'), encoding="utf-8")
    sh("grep -n dtype= run_baseline.py evaluate.py")
    print(f"{name} (compute {cc}): float16 и сжатый судья {JUDGE}; ожидайте ~3–4 ч всего")
'''

cells = [
    md("""
# Steering: базовые линии на всех 90 парах трека 1 + официальный судья (Colab)

Что делает ноутбук:
1. ставит официальный репозиторий steering-benchmark и vLLM;
2. генерирует **обе базовые линии-промпта** (`english`: «… Respond in X.», `target_native`: «… Ответь на русском.») для **всех 90 пар** трека 1 на tiny-aya-global, 70 вопросов, 256 новых токенов (как на Mac);
3. по желанию склеивает ваши ответы steering с Mac (вопросы 0–29 + 30–69) в файлы на 70 вопросов;
4. запускает **официальный `evaluate.py`**: LFS (fastText) + OR (судья **Qwen3-8B**) → LSS;
5. печатает сводку и даёт скачать архив.

**Нужна GPU с bfloat16: L4 или A100** (Colab Pro / платные вычислительные единицы). На T4 не пойдёт: скрипты организаторов используют bfloat16, а Qwen3-8B не помещается в 16 ГБ. `Среда выполнения → Сменить среду → A100 (или L4)`.

Ориентировочно на A100: установка ~5 мин, генерация ~10–15 мин, судья ~25–40 мин. На L4 примерно в 2–3 раза дольше. Каждая тяжёлая часть запускается отдельным процессом, так что прерванную ячейку можно просто запустить снова — готовые файлы пропускаются.
"""),
    code("!nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv"),
    md("""
## 1. Установка

Colab работает на Python 3.13, а требования организаторов (`vllm==0.10.1`, `numpy==1.26.4`) есть только до Python 3.12. Поэтому ставим отдельное окружение Python 3.12 через `uv` с теми же версиями, что у организаторов. Ядро Colab оно не трогает, так что перезапуск среды ничего не ломает (после перезапуска просто снова выполните ячейку с настройками). Установка ~3–6 мин.
"""),
    code("""
%cd /content
!test -d steering-benchmark || git clone -q ${STEERING_BENCHMARK_URL} steering-benchmark
!pip install -q uv
!test -x /content/venv312/bin/python || uv venv -q -p 3.12 --seed /content/venv312
!cd /content/steering-benchmark && uv pip install -q --python /content/venv312/bin/python -r requirements.txt
# свежий pyarrow требует NumPy 2, а организаторы закрепили numpy 1.26.4 → берём совместимые datasets/pyarrow
!uv pip install -q --python /content/venv312/bin/python "datasets>=2.19,<4" "pyarrow>=15,<20"
!/content/venv312/bin/python -c "import vllm, torch, numpy, fasttext; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| numpy', numpy.__version__)"
"""),
    code(CONFIG),
    md("""
### Проверка GPU

На L4/A100 всё идёт по-официальному (bfloat16, судья Qwen3-8B). На T4 (нет bfloat16, 16 ГБ) ячейка переключает скрипты на float16 и берёт сжатого судью **Qwen3-8B-AWQ**: оценки близки к официальным, но это не точно тот же судья.
"""),
    code(GPU),
    md("""
## 2. Доступ к Hugging Face

tiny-aya-global — закрытая модель: нужен токен аккаунта, которому вы уже открыли доступ. Лучше всего добавить его в **Secrets** Colab (значок ключа слева) под именем `HF_TOKEN`; иначе ячейка спросит его вручную. Qwen3-8B и fastText открыты.
"""),
    code("""
from getpass import getpass
try:
    from google.colab import userdata
    tok = userdata.get("HF_TOKEN")
except Exception:
    tok = None
os.environ["HF_TOKEN"] = tok or getpass("HF token: ")
print("токен задан")
"""),
    md("## 3. Вопросы валидации (70 на язык, 10 языков трека 1)"),
    code("""
langs = " ".join(HIGH)
rc = sh(f"{PY} download_data.py --out data --skip-train --langs {langs}")
if rc != 0 or len(list((ROOT / "data" / "validation").glob("*.txt"))) < len(HIGH):
    print("через HF не вышло, пробую GitHub")
    sh(f"{PY} download_data.py --out data --skip-train --steering-source github --langs {langs}")
for c in HIGH:
    p = ROOT / "data" / "validation" / f"{c}.txt"
    print(c, len(p.read_text(encoding="utf-8").splitlines()) if p.exists() else "НЕТ ФАЙЛА")
"""),
    md("""
**Запасной вариант**, если файлов всё равно нет: возьмите вопросы с Mac.

```bash
cd ~/Desktop/ThesisFolder/steering-benchmark && zip -r ../validation.zip data/validation
```

и загрузите `validation.zip` следующей ячейкой (если все 10 файлов уже есть, она ничего не делает).
"""),
    code("""
missing = [c for c in HIGH if not (ROOT / "data" / "validation" / f"{c}.txt").exists()]
if missing:
    print("нет вопросов для:", missing, "→ загрузите validation.zip")
    from google.colab import files
    for name in files.upload():
        if name.endswith(".zip"):
            sh(f"unzip -q -o /content/{name} -d {ROOT}", cwd="/content")
    missing = [c for c in HIGH if not (ROOT / "data" / "validation" / f"{c}.txt").exists()]
print("всё на месте" if not missing else f"всё ещё нет: {missing}")
"""),
    md("""
## 4. Генерация базовых линий: 90 пар × 2 промпта

Официальный `run_baseline.py`: жадное декодирование (temperature 0), bfloat16, vLLM. Ответы: `generations/tiny-aya-global/t1/<промпт>/<src>_to_<tgt>.json`.
"""),
    code("""
for ins in INSTRUCTIONS:
    t0 = time.time()
    sh(f"{PY} run_baseline.py --track t1 -m {MODEL} --instruction {ins} --max-tokens {MAX_TOKENS} --max-model-len 4096")
    n = len(list((ROOT / "generations" / MODEL_NAME / "t1" / ins).glob("*_to_*.json")))
    print(f"=== {ins}: {n}/90 пар, {(time.time() - t0) / 60:.1f} мин\\n")
"""),
    md("""
## 5. (Необязательно) ответы steering с Mac

Чтобы получить официальный LSS и для steering, упакуйте на Mac обе половины вопросов:

```bash
cd ~/Desktop/ThesisFolder/steering-benchmark && zip -r ../steer_gens.zip generations/tiny-aya-global/diffmean/k30_t256 generations/tiny-aya-global/diffmean/q30-70_t256
```

и загрузите `steer_gens.zip` в `/content` (значок папки слева → «Загрузить», или следующая ячейка). Склеиваются только прогоны, у которых есть **обе** половины (сейчас это `L24_a1_raw_all` на 11 парах, `L24_a1_con-b1`, `L28_a1_raw_all`, `L24_a0.75_raw_all` для отдельных пар), плюс собирается итоговый метод `combined_L24_con-ru` (DiffMean везде + контрастный вектор для de→ru). Ответы steering сделаны на Mac (transformers, float16), промпты — здесь (vLLM, bfloat16): тексты одной и той же настройки могут слегка различаться, но судья и метрика одинаковые.
"""),
    code("""
# загрузка zip через браузер (можно пропустить, если файл уже лежит в /content)
if not Path(STEER_ZIP).exists():
    from google.colab import files
    up = files.upload()
    for name in up:
        if name.endswith(".zip"):
            shutil.move(name, STEER_ZIP)
"""),
    code(MERGE),
    md("""
## 6. Официальная оценка (LFS + судья Qwen3-8B)

Для каждой папки отдельный процесс `evaluate.py`; результат — `scores.json` и `scores.md` рядом с ответами. Загрузка судьи ~2–3 мин на папку.
"""),
    code(EVAL),
    md("## 7. Сводка"),
    code(SUMMARY),
    md("## 8. Скачать результаты"),
    code(DOWNLOAD),
]
write("/home/claude/nb/03_colab_official_eval.ipynb", cells)
print("written")
