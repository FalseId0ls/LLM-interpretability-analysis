"""Builds 04_colab_diffmean90.ipynb: naive DiffMean on all 90 track-1 pairs + per-answer official judge."""
from pathlib import Path
from nbbuild import md, code, write

HERE = Path(__file__).parent
STEER_SRC = (HERE / "steer_diffmean.py").read_text(encoding="utf-8")
ITEMS_SRC = (HERE / "evaluate_items.py").read_text(encoding="utf-8")

CONFIG = r'''
# ---- настройки (перезапустите эту ячейку после перезапуска среды) ----
import os, json, subprocess, shutil, time
from pathlib import Path

ROOT = Path("/content/steering-benchmark")
PY = "/content/venv312/bin/python"
MODEL = "CohereLabs/tiny-aya-global"
MODEL_NAME = MODEL.split("/")[-1]
HIGH = ["ar", "de", "en", "es", "fr", "ja", "zh", "ru", "hi", "ko"]
MY_PAIRS = ["de_to_en", "de_to_ko", "de_to_hi", "de_to_ru", "de_to_ar", "de_to_ja", "de_to_zh",
            "zh_to_ko", "ja_to_ru", "hi_to_ar", "ru_to_ja"]
LAYER, ALPHA = 24, 1.0                # лучшая настройка на вопросах 0–29 (Mac)
RUN = f"L{LAYER}_a{ALPHA:g}"
WITH_NONE = False                     # True: ещё ответы без вмешательства (контроль), +10% генерации
EVAL_BASELINE_ITEMS = False           # True: заново прогнать судью по базовым линиям, чтобы и у них были оценки по вопросам (+30–40 мин)
GEN = ROOT / "generations" / MODEL_NAME
STEER_DIR = GEN / "diffmean90" / RUN
CATEGORIES = {"обычные 0–19": (0, 20), "ролевые 20–29": (20, 30), "здравый смысл 30–39": (30, 40),
              "оценки на глаз 40–49": (40, 50), "что было бы 50–59": (50, 60), "письма 60–69": (60, 70)}

def sh(cmd, cwd=ROOT):
    """Запуск команды с выводом в ячейку; возвращает код выхода."""
    print(f"$ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if not any(s in line for s in ("it/s]", "s/it]", "Processed prompts")):
            print(line, end="")
    return p.wait()
print("ok")
'''

GPU = r'''
cap = subprocess.run("nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader,nounits", shell=True,
                     capture_output=True, text=True).stdout.strip().splitlines()[0]
gpu_name, cc, mem = [x.strip() for x in cap.split(",")]
if float(cc) >= 8.0:
    JUDGE, JUDGE_DTYPE = "Qwen/Qwen3-8B", "bfloat16"          # официальный судья
else:
    JUDGE, JUDGE_DTYPE = "Qwen/Qwen3-8B-AWQ", "float16"       # T4: нет bfloat16
BATCH = 140 if float(mem) > 30000 else 70                    # строк в одном батче генерации
print(f"{gpu_name}, {float(mem) / 1024:.0f} ГБ | судья {JUDGE} ({JUDGE_DTYPE}) | батч генерации {BATCH}")
'''

DATA = r'''
langs = " ".join(HIGH)
val_ok = all((ROOT / "data" / "validation" / f"{c}.txt").exists() for c in HIGH)
train_ok = all((ROOT / "data" / "train" / f"{c}.txt").exists() for c in HIGH)
if not (val_ok and train_ok):
    flags = ("--skip-validation " if val_ok else "") + ("--skip-train " if train_ok else "")
    sh(f"{PY} download_data.py --out data {flags}--langs {langs}")
for part, n_expect in (("validation", 70), ("train", 2009)):
    got = {c: len((ROOT / "data" / part / f"{c}.txt").read_text(encoding="utf-8").splitlines())
           if (ROOT / "data" / part / f"{c}.txt").exists() else 0 for c in HIGH}
    print(part, got, "✓" if all(v >= min(n_expect, 200) for v in got.values()) else "← не хватает")
'''

GENERATE = r'''
t0 = time.time()
rc = sh(f"{PY} steer_diffmean.py --model {MODEL} --layer {LAYER} --alpha {ALPHA} --batch-size {BATCH}"
        + (" --with-none" if WITH_NONE else ""))
n = len(list(STEER_DIR.glob("*_to_*.json")))
print(f"\n=== код {rc}: {n}/90 пар в {STEER_DIR.relative_to(ROOT)}, {(time.time() - t0) / 60:.1f} мин")
'''

EVAL = r'''
# Судья по всем 6300 ответам steering; каждый ответ сохраняется с оценкой и объяснением судьи
def judge(gen_dir, out_dir=None):
    out = out_dir or gen_dir
    if (out / "items.jsonl").exists() and (out / "scores.json").exists():
        print(f"{out.relative_to(GEN)}: уже оценено"); return 0
    t0 = time.time()
    rc = sh(f"{PY} evaluate_items.py --gen-dir {gen_dir} --judge-model {JUDGE} --dtype {JUDGE_DTYPE}"
            + (f" --out-dir {out_dir}" if out_dir else ""))
    print(f"--- {out.relative_to(GEN)}: код {rc}, {(time.time() - t0) / 60:.1f} мин\n")
    return rc

judge(STEER_DIR)
if EVAL_BASELINE_ITEMS:
    for ins in ("english", "target_native"):
        if (GEN / "t1" / ins).exists():
            judge(GEN / "t1" / ins, GEN / "t1_items" / ins)      # официальные scores.json базовых линий не трогаем
'''

UPLOAD_BASE = r'''
# Нужны scores.json базовых линий для сравнения. Если этот ноутбук открыт в новой сессии,
# загрузите steering_official_results.zip, который скачал ноутбук 03 (если файлы уже здесь, ячейка ничего не делает)
need = [ins for ins in ("english", "target_native") if not (GEN / "t1" / ins / "scores.json").exists()]
if need:
    print("нет оценок базовых линий:", need, "→ загрузите steering_official_results.zip")
    from google.colab import files
    for name in files.upload():
        if name.endswith(".zip"):
            sh(f"unzip -q -o /content/{name} -d {ROOT}", cwd="/content")
need = [ins for ins in ("english", "target_native") if not (GEN / "t1" / ins / "scores.json").exists()]
print("базовые линии на месте" if not need else f"всё ещё нет: {need} (сводка покажет только steering)")
'''

SUMMARY = r'''
import pandas as pd
from IPython.display import Markdown, display
pd.set_option("display.max_colwidth", 200)
H = lambda a, b: 0.0 if a + b == 0 else 2 * a * b / (a + b)

def mdt(t):
    try:
        return t.to_markdown(floatfmt=".3f")
    except ImportError:                      # нет tabulate
        return "```\n" + t.to_string(float_format=lambda v: f"{v:.3f}") + "\n```"

def load(d):
    p = d / "scores.json"
    return json.load(open(p)) if p.exists() else None

methods = {"prompt: english": GEN / "t1" / "english", "prompt: target_native": GEN / "t1" / "target_native",
           f"steer: DiffMean {RUN}": STEER_DIR}
S = {m: load(d) for m, d in methods.items()}
S = {m: s for m, s in S.items() if s}
STEER = f"steer: DiffMean {RUN}"
rows = [{"метод": m, "src": v["source"], "tgt": v["target"], "LFS": v["lfs"], "OR": v["or"], "LSS": v["lss"]}
        for m, s in S.items() for v in s["by_pair"].values()]
df = pd.DataFrame(rows)
df.to_csv(STEER_DIR / "all90_pairs_vs_baselines.csv", index=False)
fmt = {"LFS": "{:.3f}", "OR": "{:.3f}", "LSS": "{:.3f}"}
out = []

def overall(sub):
    l, o = sub["LFS"].mean(), sub["OR"].mean()
    return pd.Series({"LFS": l, "OR": o, "LSS": H(l, o), "пар": len(sub)})

t = df.groupby("метод")[["LFS", "OR"]].apply(overall)
display(Markdown("### Все 90 пар трека 1 (официальная метрика: LSS = гарм. среднее средних LFS и OR)"))
display(t.style.format({**fmt, "пар": "{:.0f}"}))
out += ["### Все 90 пар", "", mdt(t), ""]

df["pair"] = df["src"] + "_to_" + df["tgt"]
t11 = df[df["pair"].isin(MY_PAIRS)].groupby("метод")[["LFS", "OR"]].apply(overall)
display(Markdown("### Ваши 11 пар"))
display(t11.style.format({**fmt, "пар": "{:.0f}"}))
out += ["### 11 пар", "", mdt(t11), ""]

def matrix(m, val="LSS"):
    return df[df["метод"] == m].pivot(index="src", columns="tgt", values=val).reindex(index=HIGH, columns=HIGH)

M = matrix(STEER)
display(Markdown(f"### {STEER} · LSS (строка = исходный язык, столбец = целевой)"))
display(M.style.format("{:.3f}", na_rep="–").background_gradient(cmap="RdYlGn", vmin=0.7, vmax=1.0, axis=None))
for base in ("prompt: target_native", "prompt: english"):
    if base in S:
        D = M - matrix(base)
        display(Markdown(f"### Разница LSS: steering − {base} (зелёный = steering лучше)"))
        display(D.style.format("{:+.3f}", na_rep="–").background_gradient(cmap="RdYlGn", vmin=-0.2, vmax=0.2, axis=None))

bt = df.groupby(["tgt", "метод"])[["LFS", "OR"]].apply(overall)["LSS"].unstack().reindex(HIGH)
display(Markdown("### LSS по целевому языку (9 пар на язык)"))
display(bt.style.format("{:.3f}").highlight_max(axis=1, color="#c6efce"))
out += ["### LSS по целевому языку", "", mdt(bt), ""]

if len(S) > 1:
    w = df.pivot(index="pair", columns="метод", values="LSS")
    best = w.drop(columns=[STEER]).max(axis=1)
    win = w[w[STEER] > best].assign(**{"Δ к лучшему промпту": lambda x: x[STEER] - best[x.index]})
    display(Markdown(f"### Пары, где steering лучше обоих промптов: {len(win)} из 90"))
    display(win.sort_values("Δ к лучшему промпту", ascending=False).style.format("{:+.3f}", subset=["Δ к лучшему промпту"]).format("{:.3f}", subset=list(w.columns)))
    out += [f"### Steering лучше обоих промптов: {len(win)} пар", "", mdt(win), ""]

display(Markdown("### 15 худших пар steering"))
display(df[df["метод"] == STEER].sort_values("LSS").head(15)[["src", "tgt", "LFS", "OR", "LSS"]].style.format(fmt))

# --- по категориям вопросов (из оценок по каждому ответу)
def items(path):
    return pd.read_json(path, lines=True) if path.exists() else None

IT = {STEER: items(STEER_DIR / "items.jsonl")}
for ins in ("english", "target_native"):
    x = items(GEN / "t1_items" / ins / "items.jsonl")
    if x is not None:
        IT[f"prompt: {ins}"] = x
cat_rows = []
for m, it in IT.items():
    if it is None:
        continue
    for cat, (a, b) in CATEGORIES.items():
        sub = it[(it.question_idx >= a) & (it.question_idx < b)]
        l, o = sub["lfs"].mean(), sub["rating"].dropna().mean() / 2
        cat_rows.append({"метод": m, "категория": cat, "LFS": l, "OR": o, "LSS": H(l, o)})
if cat_rows:
    C = pd.DataFrame(cat_rows).pivot(index="категория", columns="метод", values=["LFS", "OR"]).reindex(list(CATEGORIES))
    display(Markdown("### По категориям вопросов (все 90 пар)"))
    display(C.style.format("{:.3f}"))
    out += ["### По категориям вопросов", "", mdt(C), ""]
    it = IT[STEER]
    display(Markdown("### Оценки судьи для steering: сколько ответов получили 0 / 1 / 2"))
    display(it["rating"].value_counts(dropna=False).sort_index().to_frame("ответов").T)

(STEER_DIR / "summary_diffmean90.md").write_text("\n".join(out), encoding="utf-8")
print("сводка ->", STEER_DIR / "summary_diffmean90.md")
'''

VIEWER = r'''
# Просмотр отдельных ответов steering: язык по fastText, оценка судьи и его объяснение
it = pd.read_json(STEER_DIR / "items.jsonl", lines=True)

def show(pair=None, only_bad=True, n=20):
    x = it if pair is None else it[it.pair == pair]
    if only_bad:
        x = x[(x.lfs == 0) | (x.rating < 2)]
    display(x[["pair", "question_idx", "pred_lang", "rating", "judge_text", "output"]].head(n))

show("ja_to_zh")          # например: show("de_to_ru", only_bad=False) или show() — все проблемные
'''

DOWNLOAD = r'''
arch = f"/content/steering_diffmean90_{RUN}.zip"
sh(f"rm -f {arch} && cd {GEN} && zip -q -r {arch} diffmean90"
   + (" t1_items" if (GEN / "t1_items").exists() else ""))
from google.colab import files
files.download(arch)
'''

cells = [
    md("""
# Steering: naive DiffMean на всех 90 парах трека 1 + официальный судья с оценкой каждого ответа (Colab)

Что делает ноутбук:
1. ставит официальный репозиторий steering-benchmark (если ещё не стоит);
2. считает средние активации 10 языков по 200 предложениям FLORES+ (как на Mac);
3. генерирует ответы **tiny-aya-global со steering** `v = α(μ_t − μ_s)` на выходе слоя 24, α = 1, **для всех 90 пар**, 70 вопросов, 256 токенов, без инструкций в промпте;
4. оценивает их **тем же fastText и тем же судьёй Qwen3-8B**, что и `evaluate.py`, но сохраняет **оценку и объяснение судьи для каждого ответа** (`items.jsonl`, `items.csv`) и официальные `scores.json`/`scores.md`;
5. сравнивает с базовыми линиями-промптами из ноутбука 03 и даёт скачать архив.

**Можно вставить в ту же сессию, где шёл ноутбук 03**: установка и вопросы тогда пропускаются, а оценки базовых линий уже на месте. В новой сессии понадобится архив `steering_official_results.zip` из ноутбука 03 (для сравнения).

GPU: **A100 или L4**. На A100: установка ~5 мин (если ещё не стоит), средние ~1 мин, генерация ~15–20 мин, судья ~20–30 мин. На L4 в 2–3 раза дольше. Прерванную ячейку можно запустить снова: готовые пары пропускаются.
"""),
    code("!nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv"),
    md("## 1. Установка (пропускается, если окружение уже есть)"),
    code("""
%cd /content
!test -d steering-benchmark || git clone -q ${STEERING_BENCHMARK_URL} steering-benchmark
!pip install -q uv
!test -x /content/venv312/bin/python || uv venv -q -p 3.12 --seed /content/venv312
!cd /content/steering-benchmark && uv pip install -q --python /content/venv312/bin/python -r requirements.txt
!uv pip install -q --python /content/venv312/bin/python "datasets>=2.19,<4" "pyarrow>=15,<20"
!/content/venv312/bin/python -c "import vllm, torch, transformers, fasttext; print('vllm', vllm.__version__, '| torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())"
"""),
    code(CONFIG),
    code(GPU),
    md("## 2. Доступ к Hugging Face\n\nТокен из **Secrets** Colab (`HF_TOKEN`). Нужен для tiny-aya-global и для FLORES+ (закрытый датасет: на странице `openlanguagedata/flores_plus` нужно один раз принять условия тем же аккаунтом)."),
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
    md("## 3. Данные: вопросы валидации и предложения FLORES+ для средних"),
    code(DATA),
    md("## 4. Скрипты\n\n`steer_diffmean.py` — генерация со steering (transformers + хук на выходе слоя; у каждой строки батча свой вектор, поэтому все 9 целевых языков одного исходного идут вместе). `evaluate_items.py` — тот же `evaluate.py`, но с сохранением каждого ответа."),
    code("%%writefile /content/steering-benchmark/steer_diffmean.py\n" + STEER_SRC),
    code("%%writefile /content/steering-benchmark/evaluate_items.py\n" + ITEMS_SRC),
    md(f"## 5. Генерация: DiffMean, слой 24, α = 1, 90 пар × 70 вопросов\n\nОтветы: `generations/tiny-aya-global/diffmean90/L24_a1/<src>_to_<tgt>.json` (формат как у `run_baseline.py`)."),
    code(GENERATE),
    md("## 6. Оценка: LFS + судья Qwen3-8B, с сохранением каждого ответа\n\nРезультат рядом с ответами: `items.jsonl` / `items.csv` (одна строка на ответ: язык по fastText, `lfs` 0/1, `rating` 0/1/2, `judge_text`), `scores.json` / `scores.md` (как у `evaluate.py`)."),
    code(EVAL),
    md("## 7. Базовые линии для сравнения"),
    code(UPLOAD_BASE),
    md("## 8. Сводка: steering vs промпты"),
    code(SUMMARY),
    md("### Просмотр ответов"),
    code(VIEWER),
    md("## 9. Скачать результаты\n\nВ архиве: ответы steering, `items.jsonl`/`items.csv`, `scores.json`, сводка и CSV по всем парам."),
    code(DOWNLOAD),
]
write(str(HERE / "04_colab_diffmean90.ipynb"), cells)
print("written")
