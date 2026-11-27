"""Builds 06_colab_es_fr.ipynb: steering variants for targets es and fr, all 70 questions, stratified CV."""
from pathlib import Path
from nbbuild import md, code, write

HERE = Path(__file__).parent
MULTI_SRC = (HERE / "steer_multi.py").read_text(encoding="utf-8")
ITEMS_SRC = (HERE / "evaluate_items.py").read_text(encoding="utf-8")

CONFIG = r'''
# ---- настройки ноутбука 06 ----
import os, json, subprocess, shutil, time
from pathlib import Path

ROOT = Path("/content/steering-benchmark")
PY = "/content/venv312/bin/python"
MODEL = "CohereLabs/tiny-aya-global"
MODEL_NAME = MODEL.split("/")[-1]
HIGH = ["ar", "de", "en", "es", "fr", "ja", "zh", "ru", "hi", "ko"]
GEN = ROOT / "generations" / MODEL_NAME
BASE_DIR = GEN / "diffmean90" / "L24_a1"          # обычный DiffMean из ноутбука 04 (для диагностики)
OUT = GEN / "steer_es_fr"                          # ответы всех вариантов
BASE_ITEMS = GEN / "t1_items_esfr"                 # промпты, оценённые на тех же 18 парах и всех 70 вопросах
TARGETS = ["es", "fr"]
PAIRS = [f"{s}_to_{t}" for t in TARGETS for s in HIGH if s != t]
CATEGORIES = {"обычные": (0, 20), "ролевые": (20, 30), "здравый смысл": (30, 40),
              "оценки на глаз": (40, 50), "что было бы": (50, 60), "письма": (60, 70)}

NB = {"fr": ["en"], "es": ["gl", "ca", "en"]}      # против чего отталкиваемся
CONFIGS = [
    # опорный вариант, сгенерированный в том же прогоне (заодно показывает шум генерации)
    {"name": "L24_a1",            "layers": [24], "alpha": 1.0},
    # сила вектора: вдруг английский — это просто недостаток силы
    {"name": "L24_a1.25",         "layers": [24], "alpha": 1.25},
    {"name": "L24_a1.5",          "layers": [24], "alpha": 1.5},
    # другой слой
    {"name": "L20_a1",            "layers": [20], "alpha": 1.0},
    {"name": "L28_a1",            "layers": [28], "alpha": 1.0},
    # тот же вектор, распределённый по двум слоям (мягче на каждом)
    {"name": "L22+L26_a0.6",      "layers": [22, 26], "alpha": 0.6},
    # контрастный с сохранённой длиной: меняется только направление, не сила
    {"name": "con-norm_b1",       "layers": [24], "alpha": 1.0, "beta": 1.0, "neighbors": NB, "norm_match": True},
    {"name": "con-norm_b2",       "layers": [24], "alpha": 1.0, "beta": 2.0, "neighbors": NB, "norm_match": True},
    {"name": "con-norm_b1_a1.25", "layers": [24], "alpha": 1.25, "beta": 1.0, "neighbors": NB, "norm_match": True},
    # для es: только похожие языки, без английского, малый β без нормировки
    {"name": "con-glca_b0.5",     "layers": [24], "alpha": 1.0, "beta": 0.5, "neighbors": {"es": ["gl", "ca"]},
     "targets": ["es"]},
]
N_SPLITS = 20                                      # случайных стратифицированных разбиений 35/35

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
(ROOT / "configs_es_fr.json").write_text(json.dumps(CONFIGS, indent=1), encoding="utf-8")
n_files = sum(9 * len(c.get("targets", TARGETS)) for c in CONFIGS)
print(f"{gpu_name} | судья {JUDGE} | {len(CONFIGS)} вариантов, {n_files} файлов пар × 70 вопросов = {n_files * 70} ответов")
'''

DIAG = r'''
# Что сейчас не так у обычного DiffMean на es и fr (все 70 вопросов, из ноутбука 04)
import pandas as pd
import numpy as np
from IPython.display import Markdown, display
pd.set_option("display.max_colwidth", 250)
H = lambda a, b: 0.0 if a + b == 0 else 2 * a * b / (a + b)

if (BASE_DIR / "items.jsonl").exists():
    base = pd.read_json(BASE_DIR / "items.jsonl", lines=True)
    b = base[base.target.isin(TARGETS)]
    bad = b[b.lfs == 0]
    display(Markdown(f"### Ответы не на целевом языке: {len(bad)} из {len(b)}. Строки — исходный язык, столбцы — язык ответа"))
    display(pd.crosstab([bad.target, bad.source], bad.pred_lang))
    display(Markdown("### По категориям вопросов: доля ответов не на целевом языке"))
    cat = pd.cut(b.question_idx, [0, 20, 30, 40, 50, 60, 70], right=False, labels=list(CATEGORIES))
    display((1 - b.groupby([b.target, cat], observed=True).lfs.mean()).unstack().style.format("{:.2f}"))
    display(Markdown("### Примеры ответов на английском"))
    display(bad[bad.pred_lang == "en"][["pair", "question_idx", "output"]].head(4))
else:
    print("нет items.jsonl ноутбука 04 — диагностику пропускаем")
'''

GENERATE = r'''
t0 = time.time()
pairs = " ".join(p.replace("_to_", ":") for p in PAIRS)
rc = sh(f"{PY} steer_multi.py --model {MODEL} --configs configs_es_fr.json --pairs {pairs} "
        f"--out-root {OUT} --batch-size {BATCH}")
done = {c["name"]: len(list((OUT / c["name"]).glob("*_to_*.json"))) for c in CONFIGS}
print(f"\n=== код {rc}, {(time.time() - t0) / 60:.1f} мин | файлов: {done}")
'''

JUDGE_CELL = r'''
# Судья по всем вариантам и по обоим промптам на тех же 18 парах (все 70 вопросов)
def judge(gen_dir, out_dir, pairs=None):
    if (out_dir / "items.jsonl").exists():
        print(f"{out_dir.relative_to(GEN)}: уже оценено"); return
    t0 = time.time()
    rc = sh(f"{PY} evaluate_items.py --gen-dir {gen_dir} --out-dir {out_dir} --judge-model {JUDGE} --dtype {JUDGE_DTYPE}"
            + (f" --pairs {' '.join(pairs)}" if pairs else ""))
    print(f"--- {out_dir.relative_to(GEN)}: код {rc}, {(time.time() - t0) / 60:.1f} мин\n")

for c in CONFIGS:
    judge(OUT / c["name"], OUT / c["name"])
for ins in ("english", "target_native"):
    judge(GEN / "t1" / ins, BASE_ITEMS / ins, PAIRS)
'''

ANALYSIS = r'''
def load(path, method):
    x = pd.read_json(path, lines=True)
    x = x[x.pair.isin(PAIRS)].copy()
    x["method"] = method
    x["or"] = x.rating / 2
    return x[["method", "pair", "target", "source", "question_idx", "lfs", "or", "pred_lang", "output", "rating", "judge_text"]]

ALL = pd.concat([load(OUT / c["name"] / "items.jsonl", c["name"]) for c in CONFIGS]
                + [load(BASE_ITEMS / i / "items.jsonl", f"prompt: {i}") for i in ("english", "target_native")],
                ignore_index=True)
STEER = [c["name"] for c in CONFIGS]
PROMPTS = ["prompt: english", "prompt: target_native"]

def lss(x):
    """Официальная формула на подмножестве: средние по парам → среднее по парам → гармоническое."""
    pp = x.groupby("pair").agg(lfs=("lfs", "mean"), orr=("or", "mean"))
    l, o = pp.lfs.mean(), pp.orr.mean()
    return pd.Series({"LFS": l, "OR": o, "LSS": H(l, o)})

def degenerate(text):
    w = str(text).split()
    return len(w) >= 20 and len(set(w)) / len(w) < 0.3

# --- 1. Все 70 вопросов (для выбора варианта в сабмишен)
rows = []
for m, g in ALL.groupby("method"):
    for t, gt in g.groupby("target"):
        r = lss(gt); r["method"], r["target"] = m, t
        bad = gt[gt.lfs == 0]
        r["en"], r["gl/ca"], r["unk"] = (bad.pred_lang == "en").sum(), bad.pred_lang.isin(["glg_Latn", "cat_Latn"]).sum(), (bad.pred_lang == "unk").sum()
        r["вырожд."] = gt.output.map(degenerate).mean()
        rows.append(r)
F = pd.DataFrame(rows)
display(Markdown("### Все 70 вопросов, по целям (LSS — официальная формула по 9 парам цели)"))
display(F.pivot(index="method", columns="target", values="LSS").assign(
    оба=lambda d: d.mean(axis=1)).sort_values("оба", ascending=False).style.format("{:.3f}").background_gradient(cmap="RdYlGn", axis=0))
display(Markdown("### Ошибки языка и вырождение (все 70 вопросов)"))
display(F.set_index(["target", "method"])[["LFS", "OR", "en", "gl/ca", "unk", "вырожд."]].sort_index()
        .style.format({"LFS": "{:.3f}", "OR": "{:.3f}", "вырожд.": "{:.3f}"}))
SUBMIT = {t: F[(F.target == t) & F.method.isin(STEER)].sort_values("LSS").method.iloc[-1] for t in TARGETS}
print("лучший вариант по всем 70 вопросам (для сабмишена):", SUBMIT)
'''

CV = r'''
# --- 2. Стратифицированная перекрёстная проверка: выбор варианта на половине вопросов, оценка на другой
rng = np.random.default_rng(0)
cat_q = {c: list(range(a, b)) for c, (a, b) in CATEGORIES.items()}
res, picks = [], []
for k in range(N_SPLITS):
    A = set()
    for c, qs in cat_q.items():
        A |= set(rng.permutation(qs)[: len(qs) // 2].tolist())   # половина каждой категории
    B = set(range(70)) - A
    for sel, ev in ((A, B), (B, A)):
        for t in TARGETS:
            xt = ALL[ALL.target == t]
            fit = {m: lss(xt[(xt.method == m) & xt.question_idx.isin(sel)])["LSS"]
                   for m in STEER if (xt.method == m).any()}
            best = max(fit, key=fit.get)
            picks.append({"split": k, "target": t, "выбран": best})
            ev_x = xt[xt.question_idx.isin(ev)]
            for name, m in [("выбранный вариант", best), ("DiffMean L24_a1", "L24_a1")] + [(p, p) for p in PROMPTS]:
                r = lss(ev_x[ev_x.method == m]); r["кто"], r["target"], r["split"] = name, t, k
                res.append(r)
R = pd.DataFrame(res)
# обе цели вместе: среднее по 18 парам = среднее двух целей с равным числом пар
both = R.groupby(["кто", "split"])[["LFS", "OR"]].mean()
both["LSS"] = [H(a, b) for a, b in zip(both.LFS, both.OR)]
summ = both.groupby("кто").LSS.agg(["mean", "std"]).rename(columns={"mean": "LSS (среднее)", "std": "разброс"})
display(Markdown(f"### Перекрёстная проверка: {N_SPLITS} стратифицированных разбиений × 2 половины, es и fr вместе (18 пар)"))
display(summ.sort_values("LSS (среднее)").style.format("{:.3f}"))

by_t = R.groupby(["кто", "target"]).LSS.mean().unstack()
display(Markdown("### То же по целям"))
display(by_t.style.format("{:.3f}"))

gain = both.LSS.unstack(0)
d = gain["выбранный вариант"] - gain["DiffMean L24_a1"]
print(f"выигрыш выбранного варианта над DiffMean L24_a1 на проверочных половинах: {d.mean():+.3f} "
      f"(разброс {d.std():.3f}, лучше в {int((d > 0).sum())} из {len(d)} случаев)")
P = pd.DataFrame(picks)
display(Markdown("### Какие варианты выбирались (насколько выбор устойчив)"))
display(pd.crosstab(P["выбран"], P.target))
'''

VIEWER = r'''
def show(pair, method, only_bad=True, n=8):
    x = ALL[(ALL.pair == pair) & (ALL.method == method)]
    if only_bad:
        x = x[(x.lfs == 0) | (x.rating < 2)]
    display(x[["method", "pair", "question_idx", "pred_lang", "rating", "judge_text", "output"]].head(n))

show("hi_to_es", SUBMIT["es"])
'''

DOWNLOAD = r'''
summary = ["# es/fr: варианты steering", "", "## Все 70 вопросов", "",
           F.pivot(index="method", columns="target", values="LSS").to_string(float_format=lambda v: f"{v:.3f}"),
           "", "## Перекрёстная проверка", "", summ.to_string(float_format=lambda v: f"{v:.3f}"),
           "", f"Для сабмишена: {SUBMIT}"]
(OUT / "summary_es_fr.md").write_text("\n".join(summary), encoding="utf-8")
arch = "/content/steering_es_fr.zip"
sh(f"rm -f {arch} && cd {GEN} && zip -q -r {arch} steer_es_fr t1_items_esfr")
from google.colab import files
files.download(arch)
'''

cells = [
    md("""
# Steering: исправляем цели es и fr (Colab)

У обычного DiffMean (слой 24, α = 1) цели **es** и **fr** отстают от промптов сильнее всего (LSS ~0.93 против ~0.99): ответы уходят в **английский**, а для es ещё в **галисийский и каталанский**. Контрастный вектор с английским в качестве соседа здесь ломал модель, потому что удлинял вектор.

Проверяем 10 вариантов на **18 парах** (все исходные языки → es, fr) и **всех 70 вопросах**:

| вариант | идея |
|---|---|
| `L24_a1` | опорный DiffMean, в том же прогоне (заодно виден шум генерации) |
| `L24_a1.25`, `L24_a1.5` | английский — просто нехватка силы? |
| `L20_a1`, `L28_a1` | другой слой |
| `L22+L26_a0.6` | тот же вектор на двух слоях, мягче на каждом |
| `con-norm_b1`, `con-norm_b2` | контрастный (fr: en; es: gl, ca, en), **длина как у обычного вектора** — меняется только направление |
| `con-norm_b1_a1.25` | то же, чуть сильнее |
| `con-glca_b0.5` | только для es: только похожие языки, без английского |

**Оценка без подглядывания, но на всех вопросах:** 20 случайных разбиений вопросов пополам **внутри каждой категории** (поэтому в обеих половинах поровну вопросов с рассуждением). На одной половине выбирается лучший вариант для каждой цели, на другой считается результат, и наоборот. Отдельно — выбор по всем 70 вопросам для сабмишена.

Лучше запускать в той же сессии, что ноутбуки 04–05 (средние для gl и ca уже посчитаны). На A100: генерация ~25 мин, судья ~30 мин.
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
    md("## 2. Настройки и варианты"),
    code(CONFIG),
    code("""
from getpass import getpass
try:
    from google.colab import userdata
    tok = userdata.get("HF_TOKEN")
except Exception:
    tok = None
os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN") or tok or getpass("HF token: ")
langs = " ".join(HIGH)
if not all((ROOT / "data" / p / f"{c}.txt").exists() for p in ("validation", "train") for c in HIGH):
    sh(f"{PY} download_data.py --out data --langs {langs}")
print("готово")
"""),
    md("## 3. Диагностика: где и как ошибается обычный DiffMean"),
    code(DIAG),
    md("## 4. Скрипты"),
    code("%%writefile /content/steering-benchmark/steer_multi.py\n" + MULTI_SRC),
    code("%%writefile /content/steering-benchmark/evaluate_items.py\n" + ITEMS_SRC),
    md("## 5. Генерация: 10 вариантов × 18 пар × 70 вопросов за один проход"),
    code(GENERATE),
    md("## 6. Судья: все варианты и оба промпта на тех же парах"),
    code(JUDGE_CELL),
    md("## 7. Результаты\n\n### На всех 70 вопросах"),
    code(ANALYSIS),
    md("### Перекрёстная проверка (честная оценка для работы)"),
    code(CV),
    code(VIEWER),
    md("## 8. Скачать"),
    code(DOWNLOAD),
]
write(str(HERE / "06_colab_es_fr.ipynb"), cells)
print("written")
