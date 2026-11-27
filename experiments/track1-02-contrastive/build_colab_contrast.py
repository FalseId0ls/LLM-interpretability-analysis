"""Builds 05_colab_contrastive.ipynb: neighbour-contrastive DiffMean, beta tuned on q0-29, held-out q30-69."""
from pathlib import Path
from nbbuild import md, code, write

HERE = Path(__file__).parent
STEER_SRC = (HERE / "steer_diffmean.py").read_text(encoding="utf-8")
ITEMS_SRC = (HERE / "evaluate_items.py").read_text(encoding="utf-8")

CONFIG = r'''
# ---- настройки ноутбука 05 (перезапустите после перезапуска среды) ----
import os, json, subprocess, shutil, time
from pathlib import Path

ROOT = Path("/content/steering-benchmark")
PY = "/content/venv312/bin/python"
MODEL = "CohereLabs/tiny-aya-global"
MODEL_NAME = MODEL.split("/")[-1]
HIGH = ["ar", "de", "en", "es", "fr", "ja", "zh", "ru", "hi", "ko"]
LAYER, ALPHA = 24, 1.0
BASE_RUN = f"L{LAYER}_a{ALPHA:g}"
GEN = ROOT / "generations" / MODEL_NAME
BASE_DIR = GEN / "diffmean90" / BASE_RUN            # обычный DiffMean из ноутбука 04 (все 90 пар, 70 вопросов, с судьёй)
TUNE_ROOT = GEN / "diffmean90" / "q0-30"            # подбор β
TEST_ROOT = GEN / "diffmean90" / "q30-70"           # итог на отложенных вопросах
BASE_ITEMS_TEST = GEN / "t1_items_q30-70"           # промпты, оценённые на тех же вопросах 30–69

# Цели, для которых проверяем контрастный вектор, и их «соседи» (выбраны лингвистически, а не по отложенным вопросам)
TARGETS = ["ru", "es", "fr", "de"]
NEIGHBORS = {"ru": ["bg", "uk"], "es": ["gl", "ca", "en"], "fr": ["en"], "de": ["en"]}
BETAS = [0.5, 1.0, 2.0]
TUNE_PER_TARGET = 4                                  # самые трудные пары каждой цели по LFS на вопросах 0–29

AFFECTED = [f"{s}_to_{t}" for t in TARGETS for s in HIGH if s != t]
NEIGH_ARGS = " ".join(f"{t}={','.join(n)}" for t, n in NEIGHBORS.items())

def sh(cmd, cwd=ROOT):
    print(f"$ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if not any(s in line for s in ("it/s]", "s/it]", "Processed prompts")):
            print(line, end="")
    return p.wait()

cap = subprocess.run("nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader,nounits",
                     shell=True, capture_output=True, text=True).stdout.strip().splitlines()[0]
gpu_name, cc, mem = [x.strip() for x in cap.split(",")]
JUDGE, JUDGE_DTYPE = ("Qwen/Qwen3-8B", "bfloat16") if float(cc) >= 8.0 else ("Qwen/Qwen3-8B-AWQ", "float16")
BATCH = 140 if float(mem) > 30000 else 70
print(f"{gpu_name} | судья {JUDGE} | батч {BATCH} | цели {TARGETS} | {len(AFFECTED)} пар")
'''

UPLOAD = r'''
# Нужны: ответы и оценки обычного DiffMean (ноутбук 04) и ответы промптов (ноутбук 03).
# В той же сессии всё уже есть; в новой загрузите steering_diffmean90_L24_a1.zip и steering_official_results.zip.
def missing():
    m = []
    if not (BASE_DIR / "items.jsonl").exists():
        m.append("steering_diffmean90_L24_a1.zip (ноутбук 04)")
    if not all((GEN / "t1" / ins / "de_to_ru.json").exists() for ins in ("english", "target_native")):
        m.append("steering_official_results.zip (ноутбук 03)")
    return m

if missing():
    print("не хватает:", missing())
    from google.colab import files
    for name in files.upload():
        if "diffmean90" in name:
            GEN.mkdir(parents=True, exist_ok=True)
            sh(f"unzip -q -o /content/{name} -d {GEN}", cwd="/content")
        elif name.endswith(".zip"):
            sh(f"unzip -q -o /content/{name} -d {ROOT}", cwd="/content")
print("всё на месте" if not missing() else f"всё ещё нет: {missing()}")
'''

DATA = r'''
langs = " ".join(HIGH)
val_ok = all((ROOT / "data" / "validation" / f"{c}.txt").exists() for c in HIGH)
train_ok = all((ROOT / "data" / "train" / f"{c}.txt").exists() for c in HIGH)
if not (val_ok and train_ok):
    flags = ("--skip-validation " if val_ok else "") + ("--skip-train " if train_ok else "")
    sh(f"{PY} download_data.py --out data {flags}--langs {langs}")
print("validation:", val_ok or "скачано", "| train:", train_ok or "скачано",
      "| соседние языки (bg, uk, gl, ca) скрипт скачает сам из FLORES+")
'''

PICK = r'''
import pandas as pd
from IPython.display import Markdown, display
pd.set_option("display.max_colwidth", 200)
H = lambda a, b: 0.0 if a + b == 0 else 2 * a * b / (a + b)

base = pd.read_json(BASE_DIR / "items.jsonl", lines=True)
tune_base = base[base.question_idx < 30]
lfs_tune = tune_base[tune_base.target.isin(TARGETS)].groupby(["target", "pair"])["lfs"].mean()
TUNE_PAIRS = []
for t in TARGETS:
    worst = lfs_tune.loc[t].sort_values().head(TUNE_PER_TARGET)
    TUNE_PAIRS += list(worst.index)
    print(f"{t}: " + ", ".join(f"{p} ({v:.2f})" for p, v in worst.items()))
print(f"\n{len(TUNE_PAIRS)} пар для подбора β (выбраны по LFS обычного DiffMean на вопросах 0–29)")
'''

TUNE_GEN = r'''
t0 = time.time()
pairs = " ".join(p.replace("_to_", ":") for p in TUNE_PAIRS)
betas = " ".join(f"{b:g}" for b in BETAS)
sh(f"{PY} steer_diffmean.py --model {MODEL} --vector contrastive --betas {betas} --neighbors {NEIGH_ARGS} "
   f"--layer {LAYER} --alpha {ALPHA} --q-start 0 --q-end 30 --batch-size {BATCH} --pairs {pairs}")
print(f"\n=== {(time.time() - t0) / 60:.1f} мин")
'''

TUNE_EVAL = r'''
# Только язык ответа (fastText): судья для подбора не нужен
def degenerate(text):
    w = str(text).split()
    return len(w) >= 20 and len(set(w)) / len(w) < 0.3          # «се се се …»

rows = []
b0 = tune_base[tune_base.pair.isin(TUNE_PAIRS)]
rows += [{"β": 0.0, "pair": p, "target": g.target.iloc[0], "LFS": g.lfs.mean(),
          "вырожд.": g.output.map(degenerate).mean()} for p, g in b0.groupby("pair")]
for b in BETAS:
    d = TUNE_ROOT / f"{BASE_RUN}_con-b{b:g}"
    if not (d / "items.jsonl").exists():
        sh(f"{PY} evaluate_items.py --gen-dir {d} --skip-judge --out-dir {d}")
    it = pd.read_json(d / "items.jsonl", lines=True)
    rows += [{"β": b, "pair": p, "target": g.target.iloc[0], "LFS": g.lfs.mean(),
              "вырожд.": g.output.map(degenerate).mean()} for p, g in it.groupby("pair")]
T = pd.DataFrame(rows)
by_t = T.groupby(["target", "β"])[["LFS", "вырожд."]].mean().unstack("β")
display(Markdown("### Подбор β на вопросах 0–29 (β = 0 — обычный DiffMean), среднее по трудным парам цели"))
display(by_t.style.format("{:.3f}"))
display(Markdown("### По парам: LFS"))
display(T.pivot(index="pair", columns="β", values="LFS").style.format("{:.2f}").background_gradient(cmap="RdYlGn", vmin=0.5, vmax=1, axis=None))

# Правило выбора: максимум LFS; при равенстве (±0.01) — меньший β; β с ростом вырождения > 2 п.п. отбрасывается
BEST = {}
for t in TARGETS:
    s = T[T.target == t].groupby("β")[["LFS", "вырожд."]].mean()
    ok = s[s["вырожд."] <= s.loc[0.0, "вырожд."] + 0.02]
    top = ok["LFS"].max()
    BEST[t] = float(min(b for b, v in ok["LFS"].items() if v >= top - 0.01))
print("выбранный β по целям:", BEST, "(β = 0 значит: контрастный вектор для этой цели не нужен)")
'''

TEST_GEN = r'''
# Итоговые ответы на отложенных вопросах 30–69: все 9 пар каждой цели с её β
t0 = time.time()
for b in sorted(set(v for v in BEST.values() if v > 0)):
    ts = [t for t in TARGETS if BEST[t] == b]
    pairs = " ".join(f"{s}:{t}" for t in ts for s in HIGH if s != t)
    sh(f"{PY} steer_diffmean.py --model {MODEL} --vector contrastive --betas {b:g} --neighbors {NEIGH_ARGS} "
       f"--layer {LAYER} --alpha {ALPHA} --q-start 30 --q-end 70 --batch-size {BATCH} --pairs {pairs}")
print(f"\n=== {(time.time() - t0) / 60:.1f} мин")
'''

TEST_EVAL = r'''
# Судья Qwen3-8B: контрастные ответы и оба промпта на тех же 36 парах и вопросах 30–69
def judge(gen_dir, out_dir, pairs=None, q=(0, 70)):
    if (out_dir / "items.jsonl").exists():
        print(f"{out_dir.relative_to(GEN)}: уже оценено"); return
    t0 = time.time()
    rc = sh(f"{PY} evaluate_items.py --gen-dir {gen_dir} --out-dir {out_dir} --judge-model {JUDGE} --dtype {JUDGE_DTYPE}"
            f" --q-start {q[0]} --q-end {q[1]}" + (f" --pairs {' '.join(pairs)}" if pairs else ""))
    print(f"--- {out_dir.relative_to(GEN)}: код {rc}, {(time.time() - t0) / 60:.1f} мин\n")

for b in sorted(set(v for v in BEST.values() if v > 0)):
    d = TEST_ROOT / f"{BASE_RUN}_con-b{b:g}"
    judge(d, d)
for ins in ("english", "target_native"):
    judge(GEN / "t1" / ins, BASE_ITEMS_TEST / ins, AFFECTED, (30, 70))
'''

SUMMARY = r'''
def mdt(t):
    try:
        return t.to_markdown(floatfmt=".3f")
    except ImportError:
        return "```\n" + t.to_string(float_format=lambda v: f"{v:.3f}") + "\n```"

def per_pair(it):
    g = it.groupby("pair")
    return pd.DataFrame({"target": g.target.first(), "LFS": g.lfs.mean(), "OR": g.rating.mean() / 2})

def overall(pp):
    l, o = pp["LFS"].mean(), pp["OR"].mean()
    return pd.Series({"LFS": l, "OR": o, "LSS": H(l, o), "пар": len(pp)})

test = lambda x: x[(x.question_idx >= 30) & (x.question_idx < 70)]
used = sorted(set(v for v in BEST.values() if v > 0))
if not used:
    print("для всех целей выбран β = 0: контрастный вектор на вопросах 0–29 не помог, сравнивать нечего")
con = pd.concat([pd.read_json(TEST_ROOT / f"{BASE_RUN}_con-b{b:g}" / "items.jsonl", lines=True) for b in used],
                ignore_index=True) if used else base.iloc[:0]
con = con[con.pair.isin([p for p in AFFECTED if BEST[p.split("_to_")[1]] > 0])]
diff_t = test(base)
# цели с β = 0 остаются обычным DiffMean
con_all = pd.concat([con, diff_t[diff_t.pair.isin(AFFECTED) & ~diff_t.pair.isin(con.pair)]], ignore_index=True)

M = {"prompt: english": pd.read_json(BASE_ITEMS_TEST / "english" / "items.jsonl", lines=True),
     "prompt: target_native": pd.read_json(BASE_ITEMS_TEST / "target_native" / "items.jsonl", lines=True),
     "DiffMean": diff_t[diff_t.pair.isin(AFFECTED)],
     "DiffMean + контрастный": con_all}
PP = {m: per_pair(x) for m, x in M.items()}
out = []

t1 = pd.DataFrame({m: overall(pp) for m, pp in PP.items()}).T
display(Markdown(f"### Отложенные вопросы 30–69 · {len(AFFECTED)} пар с целями {', '.join(TARGETS)} · β = {BEST}"))
display(t1.style.format({"LFS": "{:.3f}", "OR": "{:.3f}", "LSS": "{:.3f}", "пар": "{:.0f}"}))
out += [f"### Вопросы 30–69, {len(AFFECTED)} пар, цели {TARGETS}, β = {BEST}", "", mdt(t1), ""]

bt = pd.DataFrame({m: pp.groupby("target")[["LFS", "OR"]].apply(overall)["LSS"] for m, pp in PP.items()})
display(Markdown("### LSS по целевому языку"))
display(bt.style.format("{:.3f}").highlight_max(axis=1, color="#c6efce"))
out += ["### LSS по целевому языку", "", mdt(bt), ""]

lss = pd.DataFrame({m: pp.apply(lambda r: H(r.LFS, r.OR), axis=1) for m, pp in PP.items()})
lss["Δ контр. − DiffMean"] = lss["DiffMean + контрастный"] - lss["DiffMean"]
display(Markdown("### LSS по парам"))
display(lss.sort_values("Δ контр. − DiffMean").style.format("{:.3f}").background_gradient(
    cmap="RdYlGn", subset=["Δ контр. − DiffMean"], vmin=-0.2, vmax=0.2))
out += ["### LSS по парам", "", mdt(lss), ""]

display(Markdown("### На каком языке ответы, не попавшие в цель (вопросы 30–69)"))
errs = pd.DataFrame({m: x[x.lfs == 0].groupby(["target", "pred_lang"]).size() for m, x in M.items()}).fillna(0).astype(int)
display(errs[errs.sum(axis=1) >= 2])
out += ["### Языки ошибок", "", mdt(errs), ""]

# Все 90 пар, вопросы 30–69: DiffMean против DiffMean с контрастным вектором для целей TARGETS
all_diff = per_pair(diff_t)
all_comb = per_pair(pd.concat([diff_t[~diff_t.pair.isin(con_all.pair)], con_all], ignore_index=True))
t90 = pd.DataFrame({"DiffMean": overall(all_diff), "DiffMean + контрастный (цели " + ",".join(TARGETS) + ")": overall(all_comb)}).T
display(Markdown("### Все 90 пар, вопросы 30–69"))
display(t90.style.format({"LFS": "{:.3f}", "OR": "{:.3f}", "LSS": "{:.3f}", "пар": "{:.0f}"}))
out += ["### Все 90 пар, вопросы 30–69", "", mdt(t90), ""]

(TEST_ROOT / "summary_contrastive.md").write_text("\n".join(out), encoding="utf-8")
print("сводка ->", TEST_ROOT / "summary_contrastive.md")
'''

VIEWER = r'''
def show(pair, method="DiffMean + контрастный", only_bad=True, n=10):
    x = M[method]
    x = x[x.pair == pair]
    if only_bad:
        x = x[(x.lfs == 0) | (x.rating < 2)]
    display(x[["pair", "question_idx", "pred_lang", "rating", "judge_text", "output"]].head(n))

show("hi_to_ru", only_bad=False, n=5)
'''

DOWNLOAD = r'''
arch = "/content/steering_contrastive.zip"
sh(f"rm -f {arch} && cd {GEN} && zip -q -r {arch} diffmean90/q0-30 diffmean90/q30-70 t1_items_q30-70")
from google.colab import files
files.download(arch)
'''

cells = [
    md("""
# Steering: контрастный DiffMean против похожих языков и английского (Colab)

Обычный DiffMean (ноутбук 04) теряет язык в основном на целях **ru** (болгарский, украинский), **es** (галисийский, каталанский, английский), **fr** и **de** (английский). Здесь проверяется вектор

`v = (μ_t − μ_s) + β·(μ_t − μ_N)`, где μ_N — среднее «соседей» цели (ru: bg, uk; es: gl, ca, en; fr: en; de: en).

Протокол без подглядывания:
1. **Подбор β ∈ {0.5, 1, 2}** на вопросах **0–29** и только по LFS (fastText, без судьи), на 4 самых трудных парах каждой цели. Трудность тоже определяется по вопросам 0–29.
2. **Итог** на отложенных вопросах **30–69** для **всех 36 пар** с этими целями: оценка судьёй Qwen3-8B; рядом — обычный DiffMean и оба промпта на тех же вопросах.
3. Сводка по 36 парам и по всем 90 (остальные 54 пары — обычный DiffMean).

Лучше запускать **в той же сессии, где шёл ноутбук 04**: средние, ответы и оценки уже есть. На A100: подбор ~5 мин, итоговая генерация ~5 мин, судья ~10 мин.
"""),
    md("## 1. Установка (пропускается, если окружение уже есть)"),
    code("""
%cd /content
!test -d steering-benchmark || git clone -q ${STEERING_BENCHMARK_URL} steering-benchmark
!pip install -q uv
!test -x /content/venv312/bin/python || uv venv -q -p 3.12 --seed /content/venv312
!cd /content/steering-benchmark && uv pip install -q --python /content/venv312/bin/python -r requirements.txt
!uv pip install -q --python /content/venv312/bin/python "datasets>=2.19,<4" "pyarrow>=15,<20"
"""),
    md("## 2. Настройки"),
    code(CONFIG),
    code("""
from getpass import getpass
try:
    from google.colab import userdata
    tok = userdata.get("HF_TOKEN")
except Exception:
    tok = None
os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN") or tok or getpass("HF token: ")
print("токен задан")
"""),
    md("## 3. Данные и результаты прошлых ноутбуков"),
    code(UPLOAD),
    code(DATA),
    md("## 4. Скрипты (обновлённые: контрастный вектор, диапазон вопросов)"),
    code("%%writefile /content/steering-benchmark/steer_diffmean.py\n" + STEER_SRC),
    code("%%writefile /content/steering-benchmark/evaluate_items.py\n" + ITEMS_SRC),
    md("## 5. Подбор β на вопросах 0–29\n\nСначала выбираются трудные пары (по обычному DiffMean на вопросах 0–29), затем генерация со всеми β за один проход и проверка языка fastText'ом."),
    code(PICK),
    code(TUNE_GEN),
    code(TUNE_EVAL),
    md("## 6. Итог на отложенных вопросах 30–69\n\nГенерация для всех 9 пар каждой цели с выбранным β, затем судья: контрастные ответы и оба промпта на тех же парах и вопросах. Обычный DiffMean уже оценён в ноутбуке 04."),
    code(TEST_GEN),
    code(TEST_EVAL),
    md("## 7. Сводка"),
    code(SUMMARY),
    code(VIEWER),
    md("## 8. Скачать результаты"),
    code(DOWNLOAD),
]
write(str(HERE / "05_colab_contrastive.ipynb"), cells)
print("written")
