"""Builds 07_colab_hard13.ipynb: layer sweep and contrastive variants on the 13 hardest pairs, all 70 questions, CV."""
from pathlib import Path
from nbbuild import md, code, write

HERE = Path(__file__).parent
MULTI_SRC = (HERE / "steer_multi.py").read_text(encoding="utf-8")
ITEMS_SRC = (HERE / "evaluate_items.py").read_text(encoding="utf-8")

CONFIG = r'''
# ---- настройки ноутбука 07 ----
import os, json, subprocess, shutil, time
from pathlib import Path

ROOT = Path("/content/steering-benchmark")
PY = "/content/venv312/bin/python"
MODEL = "CohereLabs/tiny-aya-global"
MODEL_NAME = MODEL.split("/")[-1]
HIGH = ["ar", "de", "en", "es", "fr", "ja", "zh", "ru", "hi", "ko"]
GEN = ROOT / "generations" / MODEL_NAME
OUT = GEN / "steer_hard13"
BASE_ITEMS = GEN / "t1_items_hard13"               # промпты на тех же 13 парах, все 70 вопросов
PAIRS = ["hi_to_zh", "en_to_de", "ar_to_zh", "hi_to_ru", "ru_to_zh", "ar_to_ru", "ja_to_zh",
         "hi_to_ja", "ja_to_de", "fr_to_ja", "es_to_zh", "ko_to_de", "ko_to_zh"]
TARGETS = sorted({p.split("_to_")[1] for p in PAIRS})
CATEGORIES = {"обычные": (0, 20), "ролевые": (20, 30), "здравый смысл": (30, 40),
              "оценки на глаз": (40, 50), "что было бы": (50, 60), "письма": (60, 70)}

NB_RUDE = {"ru": ["bg", "uk"], "de": ["en"]}         # проверенные в ноутбуке 05
NB_CJK = {"zh": ["ja"], "ja": ["zh"]}                # смешение иероглифов у zh и ja
CONFIGS = [
    # опорные: то, что сейчас используется (в том же прогоне — заодно виден шум)
    {"name": "L24_a1",         "layers": [24], "alpha": 1.0},
    {"name": "L24_con-b0.5",   "layers": [24], "alpha": 1.0, "beta": 0.5, "neighbors": NB_RUDE, "targets": ["ru", "de"]},
    # слой: для es/fr L20 оказался намного лучше L24
    {"name": "L16_a1",         "layers": [16], "alpha": 1.0},
    {"name": "L18_a1",         "layers": [18], "alpha": 1.0},
    {"name": "L20_a1",         "layers": [20], "alpha": 1.0},
    {"name": "L22_a1",         "layers": [22], "alpha": 1.0},
    {"name": "L20_a1.25",      "layers": [20], "alpha": 1.25},
    # L20 вместе с контрастными поправками
    {"name": "L20_con-b0.5",   "layers": [20], "alpha": 1.0, "beta": 0.5, "neighbors": NB_RUDE, "targets": ["ru", "de"]},
    {"name": "L20_cjk-b0.5",   "layers": [20], "alpha": 1.0, "beta": 0.5, "neighbors": NB_CJK, "targets": ["zh", "ja"]},
]
N_SPLITS = 20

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
(ROOT / "configs_hard13.json").write_text(json.dumps(CONFIGS, indent=1), encoding="utf-8")
def covers(c):
    return [p for p in PAIRS if p.split("_to_")[1] in c.get("targets", TARGETS)]
n_ans = sum(len(covers(c)) for c in CONFIGS) * 70
print(f"{gpu_name} | судья {JUDGE} | {len(CONFIGS)} вариантов, {n_ans} ответов | цели {TARGETS}")
'''

GENERATE = r'''
t0 = time.time()
pairs = " ".join(p.replace("_to_", ":") for p in PAIRS)
rc = sh(f"{PY} steer_multi.py --model {MODEL} --configs configs_hard13.json --pairs {pairs} "
        f"--out-root {OUT} --batch-size {BATCH}")
done = {c["name"]: len(list((OUT / c["name"]).glob("*_to_*.json"))) for c in CONFIGS}
print(f"\n=== код {rc}, {(time.time() - t0) / 60:.1f} мин | файлов: {done}")
'''

JUDGE_CELL = r'''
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
import pandas as pd
import numpy as np
from IPython.display import Markdown, display
pd.set_option("display.max_colwidth", 250)
H = lambda a, b: 0.0 if a + b == 0 else 2 * a * b / (a + b)

def load(path, method):
    x = pd.read_json(path, lines=True)
    x = x[x.pair.isin(PAIRS)].copy()
    x["method"], x["or"] = method, x.rating / 2
    return x[["method", "pair", "target", "source", "question_idx", "lfs", "or", "pred_lang", "output", "rating", "judge_text"]]

ALL = pd.concat([load(OUT / c["name"] / "items.jsonl", c["name"]) for c in CONFIGS]
                + [load(BASE_ITEMS / i / "items.jsonl", f"prompt: {i}") for i in ("english", "target_native")],
                ignore_index=True)
# «текущий метод»: контрастный L24 для ru/de, обычный L24 для остальных
cur = pd.concat([ALL[(ALL.method == "L24_con-b0.5")],
                 ALL[(ALL.method == "L24_a1") & ~ALL.target.isin(["ru", "de"])]], ignore_index=True).assign(method="текущий (L24 + контр. ru/de)")
ALL = pd.concat([ALL, cur], ignore_index=True)
STEER = [c["name"] for c in CONFIGS]
FULL = [c["name"] for c in CONFIGS if "targets" not in c]          # варианты на всех 13 парах
REFS = ["текущий (L24 + контр. ru/de)", "prompt: english", "prompt: target_native"]

def lss(x):
    pp = x.groupby("pair").agg(lfs=("lfs", "mean"), orr=("or", "mean"))
    l, o = pp.lfs.mean(), pp.orr.mean()
    return pd.Series({"LFS": l, "OR": o, "LSS": H(l, o), "пар": len(pp)})

def pair_lss(x):
    pp = x.groupby("pair").agg(lfs=("lfs", "mean"), orr=("or", "mean"))
    return pd.Series([H(a, b) for a, b in zip(pp.lfs, pp.orr)], index=pp.index)

# --- 1. По парам, все 70 вопросов
P = pd.DataFrame({m: pair_lss(g) for m, g in ALL.groupby("method")}).reindex(PAIRS)
order = REFS + [m for m in STEER if m in P.columns]
display(Markdown("### LSS по парам, все 70 вопросов (лучший вариант steering в строке подсвечен)"))
display(P[order].style.format("{:.3f}", na_rep="–").highlight_max(axis=1, subset=[m for m in STEER if m in P.columns], color="#c6efce")
        .background_gradient(cmap="RdYlGn", vmin=0.8, vmax=1.0, axis=None))

tot = pd.DataFrame({m: lss(ALL[ALL.method == m]) for m in REFS + FULL}).T
display(Markdown("### Все 13 пар вместе (варианты, покрывающие все пары)"))
display(tot.sort_values("LSS", ascending=False).style.format({"LFS": "{:.3f}", "OR": "{:.3f}", "LSS": "{:.3f}", "пар": "{:.0f}"}))

bt = pd.DataFrame({m: ALL[ALL.method == m].groupby("target")[["pair", "lfs", "or"]].apply(lambda g: lss(g)["LSS"])
                   for m in REFS + STEER}).T
display(Markdown("### LSS по целевому языку"))
display(bt.style.format("{:.3f}", na_rep="–").highlight_max(axis=0, color="#c6efce"))

display(Markdown("### На каком языке ответы не в цель (все 70 вопросов)"))
errs = ALL[ALL.lfs == 0].groupby(["target", "pred_lang", "method"]).size().unstack("method").fillna(0).astype(int)
display(errs[[m for m in order if m in errs.columns]])
'''

CV = r'''
# --- 2. Стратифицированная перекрёстная проверка
rng = np.random.default_rng(0)
cat_q = {c: list(range(a, b)) for c, (a, b) in CATEGORIES.items()}
res, picks = [], []
for k in range(N_SPLITS):
    A = set()
    for c, qs in cat_q.items():
        A |= set(rng.permutation(qs)[: len(qs) // 2].tolist())
    B = set(range(70)) - A
    for sel, ev in ((A, B), (B, A)):
        S, E = ALL[ALL.question_idx.isin(sel)], ALL[ALL.question_idx.isin(ev)]
        # (а) один вариант для всех 13 пар
        g_best = max(FULL, key=lambda m: lss(S[S.method == m])["LSS"])
        # (б) свой вариант для каждой цели
        chosen = []
        for t in TARGETS:
            St = S[S.target == t]
            cands = [m for m in STEER if (St.method == m).any()]
            b = max(cands, key=lambda m: lss(St[St.method == m])["LSS"])
            picks.append({"split": k, "target": t, "выбран": b})
            chosen.append(E[(E.method == b) & (E.target == t)])
        for name, x in [("один вариант на все пары", E[E.method == g_best]),
                        ("свой вариант на цель", pd.concat(chosen))] + [(r, E[E.method == r]) for r in REFS]:
            r = lss(x); r["кто"], r["split"] = name, k
            res.append(r)
        picks.append({"split": k, "target": "все (один вариант)", "выбран": g_best})
R = pd.DataFrame(res)
summ = R.groupby("кто")[["LFS", "OR", "LSS"]].agg(["mean", "std"])
display(Markdown(f"### Перекрёстная проверка: {N_SPLITS} стратифицированных разбиений × 2, все 13 пар"))
display(summ.sort_values(("LSS", "mean")).style.format("{:.3f}"))
w = R.pivot_table(index=["split"], columns="кто", values="LSS", aggfunc=list)
for name in ("один вариант на все пары", "свой вариант на цель"):
    d = np.array(sum(w[name], [])) - np.array(sum(w["текущий (L24 + контр. ru/de)"], []))
    print(f"{name}: выигрыш над текущим методом {d.mean():+.3f} (разброс {d.std():.3f}, лучше в {(d > 0).sum()} из {len(d)})")
display(Markdown("### Какие варианты выбирались"))
display(pd.crosstab(pd.DataFrame(picks)["выбран"], pd.DataFrame(picks).target))

# --- для сабмишена: выбор по всем 70 вопросам
SUBMIT = {t: max([m for m in STEER if (ALL[(ALL.target == t)].method == m).any()],
                 key=lambda m: lss(ALL[(ALL.method == m) & (ALL.target == t)])["LSS"]) for t in TARGETS}
print("лучший вариант по всем 70 вопросам для каждой цели:", SUBMIT)
'''

VIEWER = r'''
def show(pair, method, only_bad=True, n=8):
    x = ALL[(ALL.pair == pair) & (ALL.method == method)]
    if only_bad:
        x = x[(x.lfs == 0) | (x.rating < 2)]
    display(x[["method", "pair", "question_idx", "pred_lang", "rating", "judge_text", "output"]].head(n))

show("hi_to_zh", SUBMIT["zh"])
'''

DOWNLOAD = r'''
md_out = ["# 13 трудных пар", "", "## LSS по парам (все 70 вопросов)", "", P[order].to_string(float_format=lambda v: f"{v:.3f}"),
          "", "## Перекрёстная проверка", "", summ.to_string(float_format=lambda v: f"{v:.3f}"), "", f"Для сабмишена: {SUBMIT}"]
(OUT / "summary_hard13.md").write_text("\n".join(md_out), encoding="utf-8")
arch = "/content/steering_hard13.zip"
sh(f"rm -f {arch} && cd {GEN} && zip -q -r {arch} steer_hard13 t1_items_hard13")
from google.colab import files
files.download(arch)
'''

cells = [
    md("""
# Steering: 13 самых трудных пар (Colab)

Пары, где лучший на сейчас steering отстаёт сильнее всего: 6 пар с целью **zh**, хинди как исходный язык (**hi→zh, hi→ru, hi→ja**), остатки на **ru** и **de**.

Для es и fr слой **L20** вместо L24 почти догнал промпты (0.986 против 0.991–0.995) и улучшил качество. Здесь проверяем, работает ли это и для этих пар.

| вариант | идея |
|---|---|
| `L24_a1`, `L24_con-b0.5` (ru, de) | текущий метод, в том же прогоне |
| `L16_a1`, `L18_a1`, `L20_a1`, `L22_a1` | какой слой лучше |
| `L20_a1.25` | L20 чуть сильнее |
| `L20_con-b0.5` (ru: bg, uk; de: en) | L20 + контрастный вектор, проверенный в ноутбуке 05 |
| `L20_cjk-b0.5` (zh: ja; ja: zh) | L20 + отталкивание от соседнего иероглифического языка |

Все 70 вопросов; честная оценка — 20 стратифицированных разбиений пополам (в каждой половине поровну вопросов каждой категории): выбор на одной половине, оценка на другой. Сравниваются два правила выбора: один вариант на все пары и свой вариант на каждую цель.

~6000 ответов: на A100 генерация ~15 мин, судья ~15 мин. Лучше в той же сессии, где ноутбуки 05–06 (средние bg, uk уже посчитаны).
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
    md("## 3. Скрипты (те же, что в ноутбуке 06)"),
    code("%%writefile /content/steering-benchmark/steer_multi.py\n" + MULTI_SRC),
    code("%%writefile /content/steering-benchmark/evaluate_items.py\n" + ITEMS_SRC),
    md("## 4. Генерация"),
    code(GENERATE),
    md("## 5. Судья: все варианты и оба промпта на этих 13 парах"),
    code(JUDGE_CELL),
    md("## 6. Результаты на всех 70 вопросах"),
    code(ANALYSIS),
    md("## 7. Перекрёстная проверка"),
    code(CV),
    code(VIEWER),
    md("## 8. Скачать"),
    code(DOWNLOAD),
]
write(str(HERE / "07_colab_hard13.ipynb"), cells)
print("written")
