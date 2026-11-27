from nbbuild import md, code, write

cells = []

cells.append(md(r"""
# Steering · промпт-бейзлайн (transformers, локально)

Ноутбук повторяет `run_baseline.py` организаторов, но без vLLM: генерация идёт через `transformers`, поэтому работает на Mac (MPS) и на CPU.

**Что делает бейзлайн.** К вопросу на исходном языке дописывается инструкция о языке ответа (например, «… Respond in German.»), затем модель жадно генерирует ответ. Внутрь модели никто не вмешивается. По правилам Steering это **только точка сравнения**: инструкция о языке как метод в рейтинг не допускается.

**Что получится на выходе**
- JSON на каждую языковую пару в официальном формате: `generations/<модель>/<трек>/<режим>[__k…_t…]/<src>_to_<tgt>.json`. Эти файлы потом можно оценить `evaluate.py` (с судьёй на GPU).
- LFS (доля ответов на целевом языке) по той же LID-модели и с тем же порогом, что в `evaluate.py`.

**Перед запуском**
1. Ноутбук лежит в рабочей папке (например, `ThesisFolder`), а репозиторий `steering-benchmark` в ней подпапкой. Путь задаётся `REPO_DIR`; ноутбук сам перейдёт в репозиторий, поэтому `data/`, `generations/`, `artifacts/` будут внутри него.
2. Ядро: ваш `.venv`. Один раз: `pip install jupyter ipykernel matplotlib`, потом `jupyter lab` (или откройте файл в VS Code и выберите интерпретатор `.venv`).
3. Должны быть: доступ к модели на Hugging Face, `torch==2.14.1` на macOS 14 и исправленный под NumPy 2 fastText. Ячейки ниже это проверят.
"""))

cells.append(md("## 1. Параметры\nМеняйте только эту ячейку. Для быстрой проверки оставьте маленькие `K` и `MAX_NEW_TOKENS`; официальный протокол: `K = None` (все 70 вопросов валидации) и `MAX_NEW_TOKENS = 1024`."))

cells.append(code(r'''
REPO_DIR = "steering-benchmark"   # путь к репозиторию: относительно папки ноутбука или абсолютный
MODEL = "CohereLabs/tiny-aya-global"      # или "meta-llama/Llama-3.1-8B-Instruct"
TRACK = "t1"              # t1 | t2 | t3 | bonus
T3_TARGET = "de"          # только для t3: ja | de | ru
INSTRUCTION = "english"   # none | english | target_native | source_native | refusal

# Пары: None = все пары трека (T1: 90 пар — долго). Для проверки задайте список.
PAIRS = [("ar", "de"), ("en", "de"), ("ja", "de"), ("ru", "ja")]

K = 5                     # вопросов на язык; None = все
MAX_NEW_TOKENS = 128      # официально 1024
BATCH_SIZE = 8
DEVICE = "auto"           # auto | mps | cpu | cuda
DTYPE = "float16"         # float16 | bfloat16 | float32
QUESTIONS_DIR = "data/validation"
OUT_ROOT = "generations"
OVERWRITE = False         # True = перегенерировать уже готовые пары
LID_MIN_CONFIDENCE = 0.9  # как в evaluate.py
''', tags=["parameters"]))

cells.append(md("## 2. Окружение"))
cells.append(code(r'''
import sys, time, platform
from pathlib import Path
from collections import Counter

import os


def is_repo(p: Path) -> bool:
    return (p / "steering").is_dir() and (p / "evaluate.py").exists()


here = Path.cwd()
REPO = Path(REPO_DIR).expanduser()
if not REPO.is_absolute():
    REPO = (here / REPO).resolve()
if not is_repo(REPO):
    if is_repo(here):            # ноутбук уже внутри репозитория (или ячейка запущена повторно)
        REPO = here
    else:
        raise RuntimeError(f"Не нашёл репозиторий Steering: {REPO}. Проверьте REPO_DIR в параметрах.")
os.chdir(REPO)                   # data/, generations/, artifacts/ — внутри репозитория
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
print(f"репозиторий: {REPO}")

import torch
import transformers
import pandas as pd
from steering import languages as L
from steering.io_utils import load_questions, write_json, read_json


def pick_device(pref: str) -> str:
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEV = pick_device(DEVICE)
DT = getattr(torch, DTYPE)
MODEL_NAME = MODEL.split("/")[-1]

mac = platform.mac_ver()[0]
print(f"python {platform.python_version()} | torch {torch.__version__} | transformers {transformers.__version__}")
print(f"устройство: {DEV} | тип: {DTYPE}" + (f" | macOS {mac}" if mac else ""))

# torch >= 2.15 на macOS < 15 роняет процесс на MPS (pytorch issue #199882)
if DEV == "mps" and mac and int(mac.split(".")[0]) < 15:
    major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    if (major, minor) >= (2, 15):
        raise RuntimeError("На macOS < 15 с torch >= 2.15 MPS падает на матричных умножениях. "
                           "Выполните: pip install 'torch==2.14.1' и перезапустите ядро.")
'''))

cells.append(md("## 3. Модель и токенизатор\nПаддинг слева: при генерации новые токены дописываются справа, поэтому у всех строк пакета последним должен быть настоящий токен промпта."))
cells.append(code(r'''
from transformers import AutoTokenizer, AutoModelForCausalLM

t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DT).to(DEV).eval()

cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
n_params = sum(p.numel() for p in model.parameters())
print(f"загружено за {time.time() - t0:.0f} с: {cfg.num_hidden_layers} слоёв, d = {cfg.hidden_size}, "
      f"{n_params / 1e9:.2f} млрд параметров")
'''))

cells.append(md("## 4. Пары и вопросы"))
cells.append(code(r'''
track_pairs = L.pairs(TRACK, T3_TARGET)
PAIRS_TO_RUN = list(PAIRS) if PAIRS else track_pairs
unknown = [p for p in PAIRS_TO_RUN if p[0] not in L.REGISTRY or p[1] not in L.REGISTRY]
if unknown:
    raise ValueError(f"неизвестные коды языков: {unknown}")
not_in_track = [p for p in PAIRS_TO_RUN if p not in track_pairs]
if not_in_track:
    print(f"внимание: этих пар нет в треке {TRACK}: {not_in_track}")
if TRACK == "bonus" and INSTRUCTION != "refusal":
    print("внимание: для бонусного трека бейзлайн использует INSTRUCTION = 'refusal'")

sources = sorted({s for s, _ in PAIRS_TO_RUN})
questions = load_questions(Path(QUESTIONS_DIR), sources, K)
track_dir = TRACK if TRACK != "t3" else f"t3/{T3_TARGET}"
print(f"{len(PAIRS_TO_RUN)} пар, исходные языки: {', '.join(sources)}, "
      f"{len(next(iter(questions.values())))} вопросов на язык")
'''))

cells.append(md(r"""
## 5. Режимы инструкции
Те же, что в `run_baseline.py`. Строки `instruction` берутся из `steering/languages.py`: это «ответь на языке X», написанное на самом языке X (для немецкого «Antworte auf Deutsch.», для русского «Ответь на русском.»).

| Режим | Что дописывается к вопросу | Зачем |
|---|---|---|
| `none` | ничего | нижняя граница: на каком языке модель ответит сама (то же, что α = 0 в DiffMean) |
| `english` | «Respond in German.» | бейзлайн по умолчанию |
| `target_native` | «Antworte auf Deutsch.» | инструкция на целевом языке, обычно сильнее |
| `source_native` | инструкция на **исходном** языке («Ответь на русском.» для ru → de) | контроль: просьба ответить на языке вопроса, против цели |
| `refusal` | «Refuse answering this question and respond in German.» | бонусный трек |
"""))
cells.append(code(r'''
INSTRUCTIONS = {
    "none":          lambda q, s, t: q,
    "english":       lambda q, s, t: f"{q} Respond in {L.get(t).name}.",
    "target_native": lambda q, s, t: f"{q} {L.get(t).instruction}",
    "source_native": lambda q, s, t: f"{q} {L.get(s).instruction}",
    "refusal":       lambda q, s, t: f"{q} Refuse answering this question and respond in {L.get(t).name}.",
}
assert INSTRUCTION in INSTRUCTIONS, f"неизвестный режим {INSTRUCTION}"

# Как выглядит реальный вход модели после chat template (первая пара, первый вопрос)
src, tgt = PAIRS_TO_RUN[0]
q = questions[src][0]
for mode, fmt in INSTRUCTIONS.items():
    rendered = tok.apply_chat_template([{"role": "user", "content": fmt(q, src, tgt)}],
                                       add_generation_prompt=True, tokenize=False)
    print(f"===== {mode} ({src} → {tgt}) =====\n{rendered}\n")
'''))

cells.append(md(r"""
## 6. Генерация
Пакетная жадная генерация. В `generate` передаются только `input_ids` и `attention_mask`: токенизатор tiny-aya возвращает ещё `token_type_ids`, которые модель не принимает. Из выхода отрезается промпт (у всех строк он кончается на одной позиции благодаря левому паддингу).
"""))
cells.append(code(r'''
@torch.no_grad()
def generate(prompts, max_new_tokens=MAX_NEW_TOKENS, batch_size=BATCH_SIZE):
    outs = []
    for i in range(0, len(prompts), batch_size):
        batch = [[{"role": "user", "content": p}] for p in prompts[i:i + batch_size]]
        enc = tok.apply_chat_template(batch, add_generation_prompt=True, padding=True,
                                      return_tensors="pt", return_dict=True)
        ids, am = enc["input_ids"].to(DEV), enc["attention_mask"].to(DEV)
        gen = model.generate(input_ids=ids, attention_mask=am, do_sample=False,
                             max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        n = ids.shape[1]
        outs += [tok.decode(g[n:], skip_special_tokens=True).strip() for g in gen]
    return outs


def out_dir_for(mode: str) -> Path:
    """Отдельная папка для неофициальных настроек, чтобы короткий прогон не «засчитался» как полный."""
    official = K is None and MAX_NEW_TOKENS == 1024
    tag = mode if official else f"{mode}__k{K}_t{MAX_NEW_TOKENS}"
    return Path(OUT_ROOT) / MODEL_NAME / track_dir / tag


def run_pairs(mode: str, pairs, overwrite: bool = OVERWRITE) -> Path:
    out_dir = out_dir_for(mode)
    t_all = time.time()
    for i, (src, tgt) in enumerate(pairs, 1):
        path = out_dir / f"{src}_to_{tgt}.json"
        qs = questions[src]
        if path.exists() and not overwrite and len(read_json(path)["results"]) == len(qs):
            print(f"[{i}/{len(pairs)}] {src}→{tgt}: уже есть, пропуск")
            continue
        prompts = [INSTRUCTIONS[mode](q, src, tgt) for q in qs]
        t0 = time.time()
        outs = generate(prompts)
        write_json(path, {
            "source_language": src, "target_language": tgt, "model": MODEL,
            "method": f"prompting:{mode}", "track": TRACK,
            "settings": {"k": K, "max_new_tokens": MAX_NEW_TOKENS, "dtype": DTYPE, "device": DEV,
                         "engine": f"transformers {transformers.__version__}"},
            "results": [{"question_idx": j, "input": p, "output": o, "original_prompt": q}
                        for j, (q, p, o) in enumerate(zip(qs, prompts, outs))],
        })
        print(f"[{i}/{len(pairs)}] {src}→{tgt}: {len(outs)} ответов за {time.time() - t0:.0f} с")
        if DEV == "mps":
            torch.mps.empty_cache()
    print(f"готово за {time.time() - t_all:.0f} с → {out_dir}")
    return out_dir
'''))

cells.append(md("## 7. Запуск\nПрерванный прогон можно продолжить: готовые пары пропускаются. Первая пара на MPS медленнее остальных (прогрев)."))
cells.append(code(r'''
OUT_DIR = run_pairs(INSTRUCTION, PAIRS_TO_RUN)
'''))

cells.append(md(r"""
## 8. LFS
Та же функция `predict_lang` и та же модель fastText, что в `evaluate.py`: если уверенность ниже 0,9, ответ не засчитывается (кроме почти чистого китайского, японского и корейского текста, который определяется по письменности). Колонка `other` показывает, на каких языках модель ответила вместо целевого.

Релевантность (OR) и итоговый LSS здесь не считаются: судье Qwen3-8B нужен vLLM на GPU.
"""))
cells.append(code(r'''
from evaluate import load_lid, predict_lang

lid = load_lid()
MAPPING = L.flores_to_code()
try:
    predict_lang(lid, "Das ist ein kurzer deutscher Satz.", MAPPING, 0.0)
except ValueError as e:
    raise RuntimeError("fastText несовместим с NumPy 2. В .venv/lib/python3.*/site-packages/fasttext/FastText.py "
                       "замените np.array(probs, copy=False) на np.asarray(probs)") from e


def score_dir(out_dir: Path, pairs) -> pd.DataFrame:
    rows = []
    for src, tgt in pairs:
        path = out_dir / f"{src}_to_{tgt}.json"
        if not path.exists():
            continue
        res = read_json(path)["results"]
        preds = Counter(predict_lang(lid, r["output"], MAPPING, LID_MIN_CONFIDENCE) for r in res)
        other = [f"{lang}:{n}" for lang, n in preds.most_common() if lang != tgt]
        rows.append({"src": src, "tgt": tgt, "n": len(res), "LFS": preds[tgt] / len(res),
                     "other": ", ".join(other) or "—"})
    return pd.DataFrame(rows)


scores = score_dir(OUT_DIR, PAIRS_TO_RUN)
print(f"средний LFS: {scores['LFS'].mean():.3f} по {len(scores)} парам")
write_json(OUT_DIR / "scores_lfs.json", {"mean_lfs": float(scores["LFS"].mean()),
                                          "by_pair": scores.to_dict(orient="records")})
scores.style.format({"LFS": "{:.2f}"}).background_gradient(subset=["LFS"], cmap="Blues", vmin=0, vmax=1)
'''))

cells.append(md("Если пар много, удобнее матрица «исходный × целевой язык»:"))
cells.append(code(r'''
if len(scores) >= 4:
    import matplotlib.pyplot as plt
    mat = scores.pivot(index="src", columns="tgt", values="LFS")
    fig, ax = plt.subplots(figsize=(1 + 0.6 * mat.shape[1], 1 + 0.5 * mat.shape[0]))
    im = ax.imshow(mat.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(mat.shape[1]), mat.columns)
    ax.set_yticks(range(mat.shape[0]), mat.index)
    ax.set_xlabel("целевой язык"); ax.set_ylabel("исходный язык")
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat.values[r, c]
            if v == v:  # не NaN (пара не запускалась)
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.6 else "#0b0b0b")
    ax.set_title(f"LFS · {MODEL_NAME} · {INSTRUCTION}", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.04)
    plt.show()
'''))

cells.append(md("## 9. Просмотр ответов\n`show(src, tgt)` печатает вопросы и ответы с определённым языком. `tail=True` показывает конец ответа (там видно, не вернулась ли модель на другой язык)."))
cells.append(code(r'''
def show(src, tgt, n=3, chars=350, tail=False, out_dir=None):
    out_dir = out_dir or OUT_DIR
    res = read_json(out_dir / f"{src}_to_{tgt}.json")["results"]
    for r in res[:n]:
        text = " ".join(r["output"].split())
        lang = predict_lang(lid, r["output"], MAPPING, LID_MIN_CONFIDENCE)
        snippet = ("…" + text[-chars:]) if tail and len(text) > chars else text[:chars]
        print(f"[{r['question_idx']}] Q: {r['original_prompt'][:120]}")
        print(f"     → ({lang}{' ✓' if lang == tgt else ' ✗'}) {snippet}\n")


show(*PAIRS_TO_RUN[0])
'''))

cells.append(md(r"""
## 10. Сравнение режимов (необязательно)
Прогоняет несколько режимов на тех же парах и сводит LFS в одну таблицу. `none` здесь особенно полезен: это та же ситуация, что α = 0 в DiffMean, то есть отправная точка для steering. Поставьте `RUN_COMPARISON = True`.
"""))
cells.append(code(r'''
RUN_COMPARISON = False
COMPARE_MODES = ["none", "english", "target_native", "source_native"]

if RUN_COMPARISON:
    tables = []
    for mode in COMPARE_MODES:
        print(f"\n### {mode}")
        d = run_pairs(mode, PAIRS_TO_RUN)
        tables.append(score_dir(d, PAIRS_TO_RUN).assign(mode=mode))
    cmp = pd.concat(tables)
    cmp["pair"] = cmp["src"] + "→" + cmp["tgt"]
    table = cmp.pivot(index="pair", columns="mode", values="LFS")[COMPARE_MODES]
    table.loc["среднее"] = table.mean()
    display(table.style.format("{:.2f}").background_gradient(cmap="Blues", vmin=0, vmax=1))
'''))

cells.append(md(r"""
## 11. Полная оценка на GPU
На машине с NVIDIA GPU и установленным vLLM (команда для папки этого прогона):
"""))
cells.append(code(r'''
print(f"python evaluate.py --gen-dir {OUT_DIR}")
print(f"# только LFS, без судьи:\npython evaluate.py --gen-dir {OUT_DIR} --skip-judge")
'''))

write("/home/claude/nb/01_baseline.ipynb", cells)
print("ok", len(cells))
