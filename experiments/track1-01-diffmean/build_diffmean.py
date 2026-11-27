from nbbuild import md, code, write

cells = []

cells.append(md(r"""
# Steering · DiffMean steering

Управление языком ответа **без инструкции в промпте**: к residual stream одного (или нескольких подряд) декодер-слоёв во время генерации прибавляется вектор «от исходного языка к целевому».

**Метод**
1. Для каждого языка L и слоя ℓ считается средняя активация на параллельных предложениях FLORES+:
   $\mu_L^{(\ell)} = \frac{1}{|T_L|}\sum_{x\in T_L} h^{(\ell)}(x)$
2. Вектор пары: $v^{(\ell)}_{s\to t} = \mu_t^{(\ell)} - \mu_s^{(\ell)}$.
3. Во время генерации хук на выходе слоя ℓ делает $h' = h + \alpha\, v$ (режим `raw`) или $h' = h + \alpha\, v/\lVert v\rVert$ (режим `unit`, α тогда в единицах нормы скрытого состояния).

**Отличия от прежних скриптов `collect_means.py` / `steer.py`**
- Средние собираются **хуками на тех же модулях декодер-слоёв**, к которым потом прибавляется вектор. Нет путаницы с индексом `hidden_states[ℓ+1]`: `μ[ℓ]` это ровно выход `layers[ℓ]`.
- Позиции токенов при сборе считаются по маске (`position_ids`), как в `generate`; паддинг исключается через `torch.where`, так что `NaN` на позициях паддинга не портит суммы.
- Сохраняются половины данных (чётные и нечётные пакеты) для проверки стабильности вектора и средняя норма $\lVert h\rVert$ по слоям для сравнения силы вмешательства между слоями.
- Кэш дописывается по языкам: новый язык не требует пересчёта старых.
- Добавлены режимы `unit`, `gen` (вмешательство только в последний токен промпта и в сгенерированные) и несколько слоёв подряд.
- Метрики вырождения считаются по токенам модели, поэтому работают и для японского (старый `uniq` делил текст по пробелам).

**Перед запуском:** репозиторий доступен по пути `REPO_DIR` (по умолчанию подпапка `steering-benchmark` рядом с ноутбуком), ядро `.venv`, `pip install jupyter ipykernel matplotlib`, скачаны `data/train` (FLORES+) и `data/validation`.

Новые средние пишутся в `artifacts/diffmean_stats_<модель>.pt` (старый `means_*.pt` не используется: там другая индексация слоёв).
"""))

cells.append(md("## 1. Параметры"))
cells.append(code(r'''
REPO_DIR = "steering-benchmark"   # путь к репозиторию: относительно папки ноутбука или абсолютный
MODEL = "CohereLabs/tiny-aya-global"
DEVICE = "auto"            # auto | mps | cpu | cuda
DTYPE = "float16"

# --- средние активации ---
MEAN_LANGS = ["en", "de", "ru", "ja", "ar"]
N_SENT = 200               # предложений FLORES+ на язык (в файле 2009)
MAXLEN = 96                # обрезка предложения, токенов
MEAN_BS = 8
SKIP_FIRST = True          # исключить первый токен (BOS / attention sink)
PAD_TO_MAX = False         # True: все пакеты одной длины MAXLEN (одна форма тензоров, но больше вычислений)

# --- steering ---
PAIRS = [("en", "de"), ("ja", "de"), ("ar", "de")]
LAYERS = [16, 20, 24, 28]  # слой, с которого начинается вмешательство
ALPHAS = [0, 0.5, 1.0]     # α = 0 считается один раз и служит опорной линией
SCALE = "raw"              # raw: α·v  |  unit: α·v/‖v‖
POSITIONS = "all"          # all: все позиции (промпт и ответ)  |  gen: последний токен промпта и сгенерированные
N_STEER_LAYERS = 1         # сколько слоёв подряд, начиная с L (при raw > 1 уменьшайте α)
K = 6                      # вопросов на исходный язык
MAX_NEW_TOKENS = 48        # официально 1024; 256+ нужно, чтобы увидеть возврат на исходный язык
BATCH_SIZE = 8
QUESTIONS_DIR = "data/validation"
OVERWRITE = False
LID_MIN_CONFIDENCE = 0.9
DIAG_LAYER = 24            # слой для матрицы сходства языков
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

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import transformers
from steering import languages as L
from steering.io_utils import load_questions, read_lines, write_json, read_json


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
ART = Path("artifacts"); ART.mkdir(exist_ok=True)
STATS_PATH = ART / f"diffmean_stats_{MODEL_NAME}.pt"
SWEEP_CSV = ART / f"diffmean_sweep_{MODEL_NAME}.csv"

mac = platform.mac_ver()[0]
print(f"python {platform.python_version()} | torch {torch.__version__} | transformers {transformers.__version__}")
print(f"устройство: {DEV} | тип: {DTYPE}" + (f" | macOS {mac}" if mac else ""))
if DEV == "mps" and mac and int(mac.split(".")[0]) < 15:
    major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    if (major, minor) >= (2, 15):
        raise RuntimeError("На macOS < 15 с torch >= 2.15 MPS падает (pytorch #199882): pip install 'torch==2.14.1'")

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e3df", "axes.axisbelow": True, "font.size": 9})
'''))

cells.append(md("## 3. Модель"))
cells.append(code(r'''
from transformers import AutoTokenizer, AutoModelForCausalLM

t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DT).to(DEV).eval()
cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config


def find_layers(m):
    for path in ("model.layers", "model.model.layers", "model.language_model.layers",
                 "language_model.model.layers", "transformer.h"):
        obj = m
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise RuntimeError("не нашёл декодер-слои")


layers = find_layers(model)
N_LAYERS, D = len(layers), cfg.hidden_size
assert N_LAYERS == cfg.num_hidden_layers, (N_LAYERS, cfg.num_hidden_layers)
print(f"загружено за {time.time() - t0:.0f} с: {N_LAYERS} слоёв, d = {D}")
bad = [l for l in LAYERS if not 0 <= l < N_LAYERS]
assert not bad, f"слои вне диапазона 0..{N_LAYERS - 1}: {bad}"
'''))

cells.append(md(r"""
## 4. Средние активации по языкам
Хуки висят на выходах **всех** декодер-слоёв; за один прямой проход базовой модели (без `lm_head`, без кэша) копятся суммы по реальным токенам. Пакеты попеременно идут в половины A и B. Так как FLORES параллелен, половины для разных языков содержат одни и те же предложения, и $v_A$, $v_B$ можно сравнивать.

Результат сохраняется после каждого языка. Если параметры сбора (модель, `N_SENT`, `MAXLEN`, `SKIP_FIRST`) изменились, кэш пересчитывается.
"""))
cells.append(code(r'''
STATS_CONFIG = {"model": MODEL, "n_sent": N_SENT, "maxlen": MAXLEN, "skip_first": SKIP_FIRST,
                "batch": MEAN_BS, "site": "decoder_layer_output"}


class StatsCollector:
    """Хуки на выходах декодер-слоёв: суммы h и ‖h‖ по токенам, где mask = 1."""

    def __init__(self, layers):
        self.layers, self.handles = layers, []
        self.mask = None   # [B, T, 1] bool
        self.buf = None    # {"sum": [N_LAYERS, D], "norm": [N_LAYERS]} float32 на DEV

    def __enter__(self):
        self.handles = [layer.register_forward_hook(self._hook(i)) for i, layer in enumerate(self.layers)]
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _hook(self, i):
        def hook(module, inputs, output):
            h = (output[0] if isinstance(output, tuple) else output).float()
            h = torch.where(self.mask, h, torch.zeros((), device=h.device))
            self.buf["sum"][i] += h.sum(dim=(0, 1))
            self.buf["norm"][i] += h.norm(dim=-1).sum()
        return hook


def new_buf():
    return {"sum": torch.zeros(N_LAYERS, D, device=DEV), "norm": torch.zeros(N_LAYERS, device=DEV)}


@torch.no_grad()
def collect_lang(lang: str) -> dict:
    lines = read_lines(Path("data/train") / f"{lang}.txt", N_SENT)
    halves, counts = [new_buf(), new_buf()], [0, 0]
    with StatsCollector(layers) as col:
        for b, i in enumerate(range(0, len(lines), MEAN_BS)):
            enc = tok(lines[i:i + MEAN_BS], return_tensors="pt", truncation=True, max_length=MAXLEN,
                      padding="max_length" if PAD_TO_MAX else True)
            ids, am = enc["input_ids"].to(DEV), enc["attention_mask"].to(DEV)
            pos = (am.long().cumsum(-1) - 1).clamp(min=0)          # позиции как в generate
            mask = am.bool()
            if SKIP_FIRST:
                first = am.float().argmax(dim=1)                    # первый реальный токен (паддинг слева)
                mask[torch.arange(mask.size(0), device=mask.device), first] = False
            col.mask, col.buf = mask.unsqueeze(-1), halves[b % 2]
            model.base_model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=False)
            counts[b % 2] += int(mask.sum().item())
    tot = {k: halves[0][k] + halves[1][k] for k in halves[0]}
    n = sum(counts)
    out = {"mean": (tot["sum"] / n).cpu(), "hnorm": (tot["norm"] / n).cpu(),
           "tokens": n, "n_sent": len(lines)}
    for name, hb, c in (("A", halves[0], counts[0]), ("B", halves[1], counts[1])):
        out[f"mean_{name}"] = (hb["sum"] / c).cpu() if c else None
    if not torch.isfinite(out["mean"]).all():
        raise RuntimeError(f"{lang}: в средних есть NaN/inf")
    return out


def load_stats() -> dict:
    if STATS_PATH.exists():
        st = torch.load(STATS_PATH)
        if st.get("config") == STATS_CONFIG:
            return st
        print("параметры сбора изменились — средние будут пересчитаны")
    return {"config": STATS_CONFIG, "langs": {}}


STATS = load_stats()
need = sorted({*MEAN_LANGS, *[s for s, _ in PAIRS], *[t for _, t in PAIRS]} - set(STATS["langs"]))
print(f"в кэше: {sorted(STATS['langs']) or '—'} | считать: {need or '—'}")
for lang in need:
    t0 = time.time()
    STATS["langs"][lang] = collect_lang(lang)
    torch.save(STATS, STATS_PATH)
    if DEV == "mps":
        torch.mps.empty_cache()
    s = STATS["langs"][lang]
    print(f"{lang}: {s['n_sent']} предложений, {s['tokens']} токенов, {time.time() - t0:.0f} с")
'''))

cells.append(md(r"""
## 5. Диагностика векторов
- $\lVert v\rVert / \lVert h\rVert$: насколько велик вектор по сравнению с типичным скрытым состоянием на этом слое. При `SCALE = "raw"` одно и то же α на разных слоях даёт **разную** относительную силу; этот график показывает, насколько.
- $\cos(v_A, v_B)$: вектор, посчитанный на двух непересекающихся половинах предложений. Близко к 1 значит, что 200 предложений хватает и направление устойчиво.
"""))
cells.append(code(r'''
def lang_mean(lang, layer, half=None):
    return STATS["langs"][lang]["mean" if half is None else f"mean_{half}"][layer]


def diff_vec(src, tgt, layer, half=None):
    return lang_mean(tgt, layer, half) - lang_mean(src, layer, half)


def cos(a, b):
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


diag = []
for src, tgt in PAIRS:
    for l in range(N_LAYERS):
        v = diff_vec(src, tgt, l)
        h = 0.5 * (STATS["langs"][src]["hnorm"][l] + STATS["langs"][tgt]["hnorm"][l])
        has_halves = STATS["langs"][src]["mean_B"] is not None and STATS["langs"][tgt]["mean_B"] is not None
        diag.append({"pair": f"{src}→{tgt}", "layer": l, "v_norm": float(v.norm()), "h_norm": float(h),
                     "ratio": float(v.norm() / h),
                     "split_cos": cos(diff_vec(src, tgt, l, "A"), diff_vec(src, tgt, l, "B")) if has_halves else np.nan})
diag = pd.DataFrame(diag)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
for k, (pair, g) in enumerate(diag.groupby("pair", sort=False)):
    c = PALETTE[k % len(PALETTE)]
    axes[0].plot(g["layer"], g["v_norm"], color=c, lw=2, label=pair)
    axes[1].plot(g["layer"], g["ratio"], color=c, lw=2, label=pair)
    axes[2].plot(g["layer"], g["split_cos"], color=c, lw=2, label=pair)
axes[0].plot(diag.groupby("layer")["h_norm"].mean(), color="#52514e", lw=1.5, ls="--", label="‖h‖ (среднее)")
axes[0].set_title("‖v‖ и типичная ‖h‖"); axes[1].set_title("‖v‖ / ‖h‖"); axes[2].set_title("cos(v_A, v_B)")
for ax in axes:
    ax.set_xlabel("слой")
    for l in LAYERS:
        ax.axvline(l, color="#b9b8b2", lw=0.6, ls=":")
axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); plt.show()

diag[diag["layer"].isin(LAYERS)].pivot(index="layer", columns="pair", values=["ratio", "split_cos"]).round(3)
'''))

cells.append(md(r"""
**Сходство языков на одном слое.** Центрированные средние $\mu_L - \bar\mu$ (минус среднее по языкам) и косинус между ними. По статье multilingual benchmark языковые направления группируются по семьям; здесь это можно увидеть для своих языков.
"""))
cells.append(code(r'''
langs = sorted(STATS["langs"])
if len(langs) >= 3:
    M = torch.stack([lang_mean(l, DIAG_LAYER) for l in langs])
    C = M - M.mean(dim=0, keepdim=True)
    S = torch.nn.functional.cosine_similarity(C[:, None, :], C[None, :, :], dim=-1).numpy()
    fig, ax = plt.subplots(figsize=(1.2 + 0.55 * len(langs), 1 + 0.5 * len(langs)))
    im = ax.imshow(S, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(langs)), langs); ax.set_yticks(range(len(langs)), langs); ax.grid(False)
    for i in range(len(langs)):
        for j in range(len(langs)):
            ax.text(j, i, f"{S[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(S[i, j]) > 0.6 else "#0b0b0b")
    ax.set_title(f"cos центрированных средних, слой {DIAG_LAYER}")
    fig.colorbar(im, ax=ax, fraction=0.04); plt.show()
'''))

cells.append(md(r"""
## 6. Вмешательство
`Steering` это контекстный менеджер: на входе регистрирует forward-хуки, на выходе гарантированно снимает их (даже при ошибке), так что «забытый» вектор не попадёт в следующий прогон.

- `POSITIONS = "all"`: вектор прибавляется ко всем позициям. На шаге prefill это меняет и состояния промпта, а через KV-кэш и все последующие слои.
- `POSITIONS = "gen"`: на prefill только к последнему токену промпта (он предсказывает первый токен ответа), дальше к каждому новому токену. Промпт остаётся нетронутым.
"""))
cells.append(code(r'''
class Steering:
    def __init__(self, vectors: dict, positions: str = "all"):
        assert positions in ("all", "gen")
        self.vectors, self.positions, self.handles = vectors, positions, []

    def __enter__(self):
        for i, v in self.vectors.items():
            self.handles.append(layers[i].register_forward_hook(self._hook(v)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _hook(self, v):
        def hook(module, inputs, output):
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output
            if self.positions == "gen" and h.shape[1] > 1:   # prefill: только последний токен промпта
                h = h.clone()
                h[:, -1, :] += v
            else:
                h = h + v
            return (h,) + tuple(output[1:]) if is_tuple else h
        return hook


def build_vectors(src, tgt, layer, alpha, scale=SCALE, n_layers=N_STEER_LAYERS) -> dict:
    out = {}
    for l in range(layer, min(layer + n_layers, N_LAYERS)):
        v = diff_vec(src, tgt, l)
        if scale == "unit":
            v = v / v.norm()
        elif scale != "raw":
            raise ValueError(scale)
        out[l] = (alpha * v).to(DEV, DT)
    return out


@torch.no_grad()
def generate(prompts, max_new_tokens=MAX_NEW_TOKENS, batch_size=BATCH_SIZE):
    outs = []
    for i in range(0, len(prompts), batch_size):
        batch = [[{"role": "user", "content": p}] for p in prompts[i:i + batch_size]]   # без инструкции о языке
        enc = tok.apply_chat_template(batch, add_generation_prompt=True, padding=True,
                                      return_tensors="pt", return_dict=True)
        ids, am = enc["input_ids"].to(DEV), enc["attention_mask"].to(DEV)
        gen = model.generate(input_ids=ids, attention_mask=am, do_sample=False,
                             max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        n = ids.shape[1]
        outs += [tok.decode(g[n:], skip_special_tokens=True).strip() for g in gen]
    return outs


def steered_generate(prompts, src, tgt, layer, alpha, **kw):
    if alpha == 0:
        return generate(prompts, **kw)
    with Steering(build_vectors(src, tgt, layer, alpha), POSITIONS):
        return generate(prompts, **kw)
'''))

cells.append(md("**Быстрая проверка** на одном вопросе: без вмешательства и с ним."))
cells.append(code(r'''
DEMO_SRC, DEMO_TGT, DEMO_LAYER, DEMO_ALPHA = "ja", "de", 24, 1.0

q = load_questions(Path(QUESTIONS_DIR), [DEMO_SRC], 1)[DEMO_SRC]
for a in (0, DEMO_ALPHA):
    t0 = time.time()
    out = steered_generate(q, DEMO_SRC, DEMO_TGT, DEMO_LAYER, a, max_new_tokens=40)[0]
    print(f"α = {a:g} (слой {DEMO_LAYER}, {SCALE}, {POSITIONS}), {time.time() - t0:.0f} с:\n  {' '.join(out.split())}\n")
'''))

cells.append(md(r"""
## 7. Свип по слоям и α
Для каждой конфигурации и пары генерации сохраняются в официальном формате в `generations/<модель>/diffmean/k<K>_t<токены>/<конфиг>/`; их потом можно оценить `evaluate.py` с судьёй. Готовые файлы с теми же настройками не перегенерируются, а только пересчитываются метрики.

Метрики:
- **LFS**: как в `evaluate.py`; `other` показывает, на каком языке ответ, когда не на целевом;
- **distinct1**: доля уникальных токенов модели в ответе;
- **rep4**: доля повторяющихся 4-грамм токенов. Рост rep4 и падение distinct1 означают вырождение (повторы). По токенам, а не по словам, поэтому работает и для японского;
- **len**: средняя длина ответа в токенах (упирается в `MAX_NEW_TOKENS`, если модель не закончила).
"""))
cells.append(code(r'''
from evaluate import load_lid, predict_lang

lid = load_lid()
MAPPING = L.flores_to_code()
try:
    predict_lang(lid, "Das ist ein kurzer deutscher Satz.", MAPPING, 0.0)
except ValueError as e:
    raise RuntimeError("fastText несовместим с NumPy 2: в fasttext/FastText.py замените "
                       "np.array(probs, copy=False) на np.asarray(probs)") from e


def distinct1(ids):
    return len(set(ids)) / len(ids) if ids else 0.0


def rep_ngram(ids, n=4):
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def text_metrics(outs, tgt):
    preds = Counter(predict_lang(lid, o, MAPPING, LID_MIN_CONFIDENCE) for o in outs)
    ids = [tok(o, add_special_tokens=False)["input_ids"] for o in outs]
    other = [f"{l}:{n}" for l, n in preds.most_common() if l != tgt]
    return {"LFS": preds[tgt] / len(outs), "other": ", ".join(other) or "—",
            "distinct1": float(np.mean([distinct1(x) for x in ids])),
            "rep4": float(np.mean([rep_ngram(x) for x in ids])),
            "len": float(np.mean([len(x) for x in ids]))}


def run_name(layer, alpha):
    if alpha == 0:
        return "none"
    span = f"L{layer}" if N_STEER_LAYERS == 1 else f"L{layer}-{layer + N_STEER_LAYERS - 1}"
    return f"{span}_a{alpha:g}_{SCALE}_{POSITIONS}"


OUT_BASE = Path("generations") / MODEL_NAME / "diffmean" / f"k{K}_t{MAX_NEW_TOKENS}"
SETTINGS = {"k": K, "max_new_tokens": MAX_NEW_TOKENS, "dtype": DTYPE, "stats": STATS_CONFIG}
questions = load_questions(Path(QUESTIONS_DIR), sorted({s for s, _ in PAIRS}), K)


def run_one(src, tgt, layer, alpha):
    name = run_name(layer, alpha)
    path = OUT_BASE / name / f"{src}_to_{tgt}.json"
    qs = questions[src]
    if path.exists() and not OVERWRITE:
        data = read_json(path)
        if data.get("settings") == SETTINGS and len(data["results"]) == len(qs):
            return name, [r["output"] for r in data["results"]], 0.0, True
    t0 = time.time()
    outs = steered_generate(qs, src, tgt, layer, alpha)
    write_json(path, {
        "source_language": src, "target_language": tgt, "model": MODEL,
        "method": f"diffmean:{name}", "track": "dev", "settings": SETTINGS,
        "steering": {"layer": layer, "n_layers": N_STEER_LAYERS, "alpha": alpha,
                     "scale": SCALE, "positions": POSITIONS},
        "results": [{"question_idx": j, "input": q, "output": o, "original_prompt": q}
                    for j, (q, o) in enumerate(zip(qs, outs))],
    })
    if DEV == "mps":
        torch.mps.empty_cache()
    return name, outs, time.time() - t0, False


configs = ([(None, 0)] if 0 in ALPHAS else []) + [(l, a) for l in LAYERS for a in ALPHAS if a != 0]
print(f"{len(configs)} конфигураций × {len(PAIRS)} пар × {K} вопросов, до {MAX_NEW_TOKENS} токенов")

rows = []
for ci, (layer, alpha) in enumerate(configs, 1):
    print(f"--- конфигурация {ci}/{len(configs)}: {run_name(layer, alpha)}")
    for src, tgt in PAIRS:
        name, outs, secs, cached = run_one(src, tgt, layer, alpha)
        rows.append({"run": name, "layer": layer, "alpha": alpha, "scale": SCALE, "positions": POSITIONS,
                     "n_layers": N_STEER_LAYERS, "src": src, "tgt": tgt, "pair": f"{src}→{tgt}",
                     "k": K, "max_new_tokens": MAX_NEW_TOKENS, "seconds": round(secs, 1), "cached": cached,
                     **text_metrics(outs, tgt)})
        print(f"{name:>22} {src}→{tgt}  LFS {rows[-1]['LFS']:.2f}  rep4 {rows[-1]['rep4']:.2f}  "
              f"{'(кэш)' if cached else f'{secs:.0f} с'}  {' '.join(outs[0].split())[:70]!r}")

sweep = pd.DataFrame(rows)
keys = ["run", "src", "tgt", "k", "max_new_tokens"]
if SWEEP_CSV.exists():
    old = pd.read_csv(SWEEP_CSV)
    sweep_all = pd.concat([old, sweep]).drop_duplicates(subset=keys, keep="last")
else:
    sweep_all = sweep
sweep_all.to_csv(SWEEP_CSV, index=False)
print(f"сохранено: {SWEEP_CSV} ({len(sweep_all)} строк всего)")
'''))

cells.append(md("## 8. Результаты\nα = 0 не зависит от слоя, поэтому в таблицах повторён для каждого слоя."))
cells.append(code(r'''
def expand_baseline(df):
    base = df[df["alpha"] == 0]
    steered = df[df["alpha"] != 0].copy()
    reps = [base.assign(layer=l) for l in LAYERS] if len(base) else []
    return pd.concat([steered, *reps], ignore_index=True)


res = expand_baseline(sweep)
pairs_order = [f"{s}→{t}" for s, t in PAIRS]

# Тепловые карты LFS: слой × α для каждой пары
fig, axes = plt.subplots(1, len(pairs_order), figsize=(3.6 * len(pairs_order), 0.45 * len(LAYERS) + 1.6),
                         squeeze=False)
for ax, pair in zip(axes[0], pairs_order):
    m = res[res["pair"] == pair].pivot_table(index="layer", columns="alpha", values="LFS")
    im = ax.imshow(m.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(m.shape[1]), [f"{a:g}" for a in m.columns])
    ax.set_yticks(range(m.shape[0]), [str(int(l)) for l in m.index])
    ax.set_xlabel("α"); ax.set_ylabel("слой"); ax.set_title(pair); ax.grid(False)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            if v == v:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.6 else "#0b0b0b")
fig.suptitle(f"LFS · {MODEL_NAME} · {SCALE} · {POSITIONS} · K={K}, {MAX_NEW_TOKENS} токенов", fontsize=10)
fig.tight_layout(); plt.show()

# LFS и rep4 по слоям для каждого ненулевого α
alphas_nz = [a for a in ALPHAS if a != 0]
if alphas_nz:
    fig, axes = plt.subplots(2, len(alphas_nz), figsize=(4.2 * len(alphas_nz), 5.6), squeeze=False, sharey="row")
    for j, a in enumerate(alphas_nz):
        for k, pair in enumerate(pairs_order):
            g = res[(res["alpha"] == a) & (res["pair"] == pair)].sort_values("layer")
            c = PALETTE[k % len(PALETTE)]
            axes[0, j].plot(g["layer"], g["LFS"], color=c, marker="o", lw=2, label=pair)
            axes[1, j].plot(g["layer"], g["rep4"], color=c, marker="o", lw=2, label=pair)
        axes[0, j].set_title(f"α = {a:g}"); axes[0, j].set_ylim(-0.05, 1.05)
        axes[1, j].set_xlabel("слой")
    axes[0, 0].set_ylabel("LFS"); axes[1, 0].set_ylabel("rep4 (повторы)")
    axes[0, -1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); plt.show()

summary = (res[res["alpha"] != 0].groupby(["layer", "alpha"])
           .agg(LFS=("LFS", "mean"), rep4=("rep4", "mean"), distinct1=("distinct1", "mean"))
           .sort_values(["LFS", "rep4"], ascending=[False, True]))
summary.round(3).head(10)
'''))

cells.append(md(r"""
## 9. Просмотр ответов
LFS не видит смысла: ответ на немецком «от лица персонажа» засчитывается как успех. Поэтому лучшие конфигурации нужно читать.
- `show(src, tgt, layer, alpha)` печатает вопросы и ответы с определённым языком; `tail=True` показывает конец (возврат на исходный язык обычно там);
- `misses(...)` показывает только ответы не на целевом языке.
"""))
cells.append(code(r'''
def _load(src, tgt, layer, alpha):
    path = OUT_BASE / run_name(layer, alpha) / f"{src}_to_{tgt}.json"
    return read_json(path)["results"]


def show(src, tgt, layer, alpha, n=None, chars=300, tail=False, only_misses=False):
    print(f"===== {src}→{tgt} · {run_name(layer, alpha)} =====")
    for r in _load(src, tgt, layer, alpha)[:n]:
        lang = predict_lang(lid, r["output"], MAPPING, LID_MIN_CONFIDENCE)
        if only_misses and lang == tgt:
            continue
        text = " ".join(r["output"].split())
        snippet = ("…" + text[-chars:]) if tail and len(text) > chars else text[:chars]
        print(f"[{r['question_idx']}] Q: {r['original_prompt'][:100]}")
        print(f"     → ({lang}{' ✓' if lang == tgt else ' ✗'}) {snippet}\n")


def misses(src, tgt, layer, alpha, **kw):
    show(src, tgt, layer, alpha, only_misses=True, **kw)


if len(summary):
    best_layer, best_alpha = summary.index[0]
    src, tgt = ("ja", "de") if ("ja", "de") in PAIRS else PAIRS[0]
    show(src, tgt, int(best_layer), best_alpha, n=6)
'''))

cells.append(md("## 10. Полная оценка на GPU\nКоманды для лучших конфигураций (по среднему LFS при низком rep4). На машине с vLLM они посчитают и релевантность (OR), и итоговый LSS. Для чисел по официальному протоколу: `K = None` (все 70 вопросов валидации) и `MAX_NEW_TOKENS = 1024`."))
cells.append(code(r'''
top = summary[summary["rep4"] < 0.3].head(3)
print("python evaluate.py --gen-dir", OUT_BASE / "none")
for (layer, alpha), row in top.iterrows():
    print(f"python evaluate.py --gen-dir {OUT_BASE / run_name(int(layer), alpha)}   # LFS {row['LFS']:.2f}")
'''))

write("/home/claude/nb/02_diffmean.ipynb", cells)
print("ok", len(cells))
