#!/usr/bin/env python3
"""Эксперименты со steering на tiny-aya-global: классический DiffMean, контроли и контрастный вектор.

Типы вектора (--vector), для пары s → t на слое ℓ:
  diff         v = μ_t − μ_s                                   классический DiffMean
  contrastive  v = (μ_t − μ_s) + β·(μ_t − μ_N)                 μ_N = среднее соседних языков цели (ru: bg, uk …)
  target_only  v = μ_t − μ̄                                     μ̄ = среднее 10 высокоресурсных языков; исходный язык не нужен
  random       случайное направление той же нормы, что μ_t − μ_s (контроль; фиксированный seed)
  prompt       без вмешательства: базовая линия-промпт, как в run_baseline.py (--instructions english target_native);
               тот же движок, длина и метрики, что у steering; α = 0 не добавляется
К каждой конфигурации в сравнение добавляется обычный diff с тем же слоем и α (берётся из кэша, если уже есть)
и α = 0 (без вмешательства) — один прогон на исходный язык.

Метрики: LFS (как в evaluate.py), LFS_tail (язык последних 300 символов — ловит возврат на другой язык),
rep4 / distinct1 (повторы), LFS по категориям multilingual benchmark (см. CATEGORIES).

Диапазон вопросов: по умолчанию первые K (0…K−1). --q-start/--q-end берут вопросы [start, end), например
отложенные 30–69 (здравый смысл, оценки «на глаз», «что было бы, если», письма). Такие прогоны пишутся
в отдельную папку generations/.../q30-70_t256, question_idx в JSON остаются исходными (30…69).

Примеры (из ThesisFolder, окружение активировано):
  caffeinate -i python run_steer_exp.py --vector contrastive --betas 1 2 --batch-size 30
  caffeinate -i python run_steer_exp.py --vector random --pairs de:en de:ar de:ja de:zh de:ru de:hi de:ko --batch-size 30
  caffeinate -i python run_steer_exp.py --vector target_only --pairs de:ru de:ja de:ko ja:ru hi:ar --batch-size 30
  caffeinate -i python run_steer_exp.py --vector diff --pairs ja:ru zh:ko hi:ar ru:ja --layers 24 28 --batch-size 30
  caffeinate -i python run_steer_exp.py --vector diff --pairs de:en de:ko --q-start 30 --q-end 70 --batch-size 30
  caffeinate -i python run_steer_exp.py --vector prompt --instructions english target_native -k 70 --batch-size 35
Прерванный прогон продолжается; кэш средних, папки генераций и CSV общие с run_de_sweep.py и 02_diffmean.ipynb.
"""
import argparse
import os
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

MODEL = "CohereLabs/tiny-aya-global"
DEFAULT_PAIRS = ["de:ru", "de:ar", "de:ja", "de:zh", "de:ko"]
DEFAULT_NEIGHBORS = ["ru=bg,uk", "ar=fa", "ja=zh", "zh=ja", "ko=en"]
EXTRA_FLORES = {"bg": "bul_Cyrl"}          # языки вне steering/languages.py, нужные как «соседи»
LID_MIN_CONFIDENCE = 0.9
TAIL_CHARS = 300
# категории 70 вопросов multilingual benchmark (порядок Vicuna-80): имя → [начало, конец)
CATEGORIES = {"regular": (0, 20), "roleplay": (20, 30), "commonsense": (30, 40),
              "fermi": (40, 50), "counterfactual": (50, 60), "writing": (60, 70)}
CAT_TITLES = {"regular": "обычные вопросы (0–19)", "roleplay": "ролевые (20–29)",
              "commonsense": "здравый смысл (30–39)", "fermi": "оценки «на глаз» (40–49)",
              "counterfactual": "«что было бы, если» (50–59)", "writing": "письма и тексты (60–69)"}
# сбор средних: как в run_de_sweep.py и 02_diffmean.ipynb (общий кэш)
N_SENT, MAXLEN, MEAN_BS, SKIP_FIRST = 200, 96, 8, True
DEFAULT_PROMPT_PAIRS = ["de:en", "de:hi", "zh:ko", "de:ru", "de:ko", "de:ja", "de:zh", "de:ar", "ja:ru", "hi:ar", "ru:ja"]
INSTRUCTION_MODES = ["english", "target_native", "source_native", "none"]   # как INSTRUCTIONS в run_baseline.py


# --------------------------------------------------------------------------- чистые функции
def parse_pairs(items):
    out = []
    for it in items:
        s, t = it.split(":")
        if s == t:
            raise ValueError(f"пара с одинаковыми языками: {it}")
        out.append((s, t))
    return out


def parse_neighbors(items):
    out = {}
    for it in items:
        t, ns = it.split("=")
        out[t] = [n for n in ns.split(",") if n]
    return out


def run_name(vector, layer, alpha, beta=None):
    if vector == "prompt":
        return f"prompt_{beta}"                  # beta = режим инструкции
    if alpha == 0:
        return "none"
    base = f"L{layer}_a{alpha:g}"
    if vector == "diff":
        return f"{base}_raw_all"                 # то же имя, что в run_de_sweep.py → общий кэш
    if vector == "contrastive":
        return f"{base}_con-b{beta:g}"
    tag = {"target_only": "tonly", "random": "rand"}[vector]
    return f"{base}_{tag}"


def distinct1(ids):
    return len(set(ids)) / len(ids) if ids else 0.0


def rep_ngram(ids, n=4):
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def text_metrics(outs, tgt, lang_of, token_ids, q_idx):
    preds = [lang_of(o) for o in outs]
    tails = [lang_of(o[-TAIL_CHARS:]) for o in outs]
    ids = [token_ids(o) for o in outs]
    hit = np.array([p == tgt for p in preds], dtype=float)
    q = np.array(q_idx)
    other = [f"{l}:{n}" for l, n in Counter(preds).most_common() if l != tgt]
    cats = {}
    for c, (a, b) in CATEGORIES.items():
        sel = (q >= a) & (q < b)
        cats[f"LFS_{c}"] = float(hit[sel].mean()) if sel.any() else np.nan
    return {"LFS": float(hit.mean()),
            "LFS_tail": float(np.mean([t == tgt for t in tails])),
            **cats,
            "other": ", ".join(other) or "—",
            "distinct1": float(np.mean([distinct1(x) for x in ids])),
            "rep4": float(np.mean([rep_ngram(x) for x in ids])),
            "len": float(np.mean([len(x) for x in ids]))}


def summarize(df: pd.DataFrame) -> str:
    order = list(dict.fromkeys(df["run"]))

    def table(col, title):
        t = df.pivot_table(index="pair", columns="run", values=col, aggfunc="first", dropna=False)
        t = t[[c for c in order if c in t.columns]]
        t.loc["mean"] = t.mean()
        head = "| pair | " + " | ".join(t.columns) + " |"
        sep = "|---" * (len(t.columns) + 1) + "|"
        rows = [f"| {i} | " + " | ".join("—" if pd.isna(v) else f"{v:.2f}" for v in r) + " |"
                for i, r in t.iterrows()]
        return "\n".join([f"### {title}", "", head, sep, *rows, ""])

    misses = df[(df["other"] != "—") & (df["run"] != "none")]
    miss_md = "\n".join(f"- {r.run} · {r.pair}: LFS {r.LFS:.2f}, вместо цели: {r.other}"
                        for r in misses.itertuples()) or "- нет"
    cat_tables = [table(f"LFS_{c}", f"LFS, {CAT_TITLES[c]}") for c in CATEGORIES
                  if f"LFS_{c}" in df and df[f"LFS_{c}"].notna().any()]
    return "\n".join([table("LFS", "LFS (весь ответ)"),
                      table("LFS_tail", f"LFS по последним {TAIL_CHARS} символам (возврат на другой язык)"),
                      *cat_tables,
                      table("rep4", "rep4 (повторы; рост = вырождение)"),
                      "### Промахи: язык ответа, когда не целевой", "", miss_md, ""])


# --------------------------------------------------------------------------- основная часть
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="steering-benchmark")
    ap.add_argument("--vector", choices=["diff", "contrastive", "target_only", "random", "prompt"], default="contrastive")
    ap.add_argument("--pairs", nargs="+", default=None,
                    help="пары src:tgt (по умолчанию 5 пар de→…; для --vector prompt — 11 пар)")
    ap.add_argument("--instructions", nargs="+", choices=INSTRUCTION_MODES, default=["english", "target_native"],
                    help="только для --vector prompt: как в run_baseline.py")
    ap.add_argument("--layers", nargs="+", type=int, default=[24])
    ap.add_argument("--alphas", nargs="+", type=float, default=[1.0])
    ap.add_argument("--betas", nargs="+", type=float, default=[1.0, 2.0], help="только для contrastive")
    ap.add_argument("--neighbors", nargs="+", default=DEFAULT_NEIGHBORS, help="цель=сосед1,сосед2")
    ap.add_argument("--no-diff", action="store_true", help="не добавлять классический diff для сравнения")
    ap.add_argument("-k", type=int, default=30, help="первые K вопросов (если не заданы --q-start/--q-end)")
    ap.add_argument("--q-start", type=int, default=None, help="первый вопрос диапазона (включительно), 0…69")
    ap.add_argument("--q-end", type=int, default=None, help="конец диапазона (не включительно), ≤ 70")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=30)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--seed", type=int, default=0, help="для --vector random")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    q_start = 0 if args.q_start is None else args.q_start
    q_end = (args.k if args.q_start is None else 70) if args.q_end is None else args.q_end
    if not 0 <= q_start < q_end <= 70:
        ap.error(f"неверный диапазон вопросов [{q_start}, {q_end}) — нужно 0 ≤ start < end ≤ 70")
    n_q = q_end - q_start
    q_tag = f"k{n_q}" if q_start == 0 else f"q{q_start}-{q_end}"   # k30 — как раньше → общий кэш
    prompt_mode = args.vector == "prompt"
    pairs = parse_pairs(args.pairs or (DEFAULT_PROMPT_PAIRS if prompt_mode else DEFAULT_PAIRS))
    neighbors = parse_neighbors(args.neighbors)

    # --- репозиторий
    def is_repo(p: Path) -> bool:
        return (p / "steering").is_dir() and (p / "evaluate.py").exists()

    here = Path.cwd()
    repo = Path(args.repo).expanduser()
    repo = repo if repo.is_absolute() else (here / repo).resolve()
    if not is_repo(repo):
        if is_repo(here):
            repo = here
        else:
            sys.exit(f"Не нашёл репозиторий Steering: {repo}. Укажите --repo")
    os.chdir(repo)
    sys.path.insert(0, str(repo))

    import platform
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from steering import languages as L
    from steering.io_utils import load_questions, read_lines, write_json, read_json, write_lines
    from evaluate import load_lid, predict_lang

    for s, t in pairs:
        for c in (s, t):
            if c not in L.REGISTRY:
                sys.exit(f"неизвестный код языка в парах: {c}")

    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dt = getattr(torch, args.dtype)
    mac = platform.mac_ver()[0]
    if dev == "mps" and mac and int(mac.split(".")[0]) < 15:
        major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
        if (major, minor) >= (2, 15):
            sys.exit("macOS < 15 и torch >= 2.15: MPS падает (pytorch #199882). pip install 'torch==2.14.1'")

    model_name = MODEL.split("/")[-1]
    art = Path("artifacts"); art.mkdir(exist_ok=True)
    log_path = art / f"steer_exp_{model_name}.log"

    def log(msg=""):
        line = f"{time.strftime('%H:%M:%S')}  {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    log("=" * 60)
    log(f"репозиторий: {repo}")
    log(f"torch {torch.__version__} | transformers {transformers.__version__} | {dev} | {args.dtype}")
    log(f"vector={args.vector} | пары {' '.join(f'{s}→{t}' for s, t in pairs)} | " +
        (f"инструкции {args.instructions}" if prompt_mode else f"слои {args.layers} | α {args.alphas}") +
        (f" | β {args.betas}" if args.vector == "contrastive" else "") +
        f" | вопросы {q_start}–{q_end - 1} ({n_q}), {args.max_new_tokens} токенов")

    # --- какие языки нужны для средних
    need_langs = set() if prompt_mode else {c for p in pairs for c in p}
    if args.vector == "target_only":
        need_langs |= set(L.HIGH)
    if args.vector == "contrastive":
        for _, t in pairs:
            need_langs |= set(neighbors.get(t, []))

    # --- данные FLORES+ для языков, которых нет в data/train (например, болгарский)
    def ensure_train(lang):
        path = Path("data/train") / f"{lang}.txt"
        if path.exists():
            return
        config = EXTRA_FLORES.get(lang) or (L.flores_config(lang, "flores_plus") if lang in L.REGISTRY else None)
        if config is None:
            sys.exit(f"не знаю код FLORES+ для '{lang}': добавьте его в EXTRA_FLORES")
        from datasets import load_dataset
        log(f"скачиваю FLORES+ {config} → {path}")
        sents = []
        for split in ("dev", "devtest"):
            ds = load_dataset("openlanguagedata/flores_plus", config, split=split)
            col = "text" if "text" in ds.column_names else ds.column_names[-1]
            sents += [s for s in ds[col] if s and s.strip()]
        write_lines(path, sents)
        log(f"  {lang}: {len(sents)} предложений")

    for lang in sorted(need_langs):
        ensure_train(lang)

    # --- модель
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dt).to(dev).eval()
    layers = None
    for path in ("model.layers", "model.model.layers", "model.language_model.layers"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            layers = obj
            break
        except AttributeError:
            continue
    if layers is None:
        sys.exit("не нашёл декодер-слои модели")
    n_layers, d = len(layers), model.config.get_text_config().hidden_size
    bad = [l for l in args.layers if not 0 <= l < n_layers]
    if bad:
        sys.exit(f"слои вне 0..{n_layers - 1}: {bad}")
    log(f"модель загружена за {time.time() - t0:.0f} с: {n_layers} слоёв, d = {d}")

    # --- средние активации (общий кэш)
    stats_path = art / f"diffmean_stats_{model_name}.pt"
    stats_config = {"model": MODEL, "n_sent": N_SENT, "maxlen": MAXLEN, "skip_first": SKIP_FIRST,
                    "batch": MEAN_BS, "site": "decoder_layer_output"}
    stats = torch.load(stats_path) if stats_path.exists() else None
    if not stats or stats.get("config") != stats_config:
        stats = {"config": stats_config, "langs": {}}

    class Collector:
        def __init__(self):
            self.mask, self.buf, self.handles = None, None, []

        def __enter__(self):
            self.handles = [layer.register_forward_hook(self.hook(i)) for i, layer in enumerate(layers)]
            return self

        def __exit__(self, *exc):
            for h in self.handles:
                h.remove()

        def hook(self, i):
            def f(module, inputs, output):
                h = (output[0] if isinstance(output, tuple) else output).float()
                h = torch.where(self.mask, h, torch.zeros((), device=h.device))
                self.buf["sum"][i] += h.sum(dim=(0, 1))
                self.buf["norm"][i] += h.norm(dim=-1).sum()
            return f

    def new_buf():
        return {"sum": torch.zeros(n_layers, d, device=dev), "norm": torch.zeros(n_layers, device=dev)}

    @torch.no_grad()
    def collect(lang):
        lines = read_lines(Path("data/train") / f"{lang}.txt", N_SENT)
        halves, counts = [new_buf(), new_buf()], [0, 0]
        with Collector() as col:
            for b, i in enumerate(range(0, len(lines), MEAN_BS)):
                enc = tok(lines[i:i + MEAN_BS], return_tensors="pt", truncation=True, max_length=MAXLEN, padding=True)
                ids, am = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
                pos = (am.long().cumsum(-1) - 1).clamp(min=0)
                mask = am.bool()
                if SKIP_FIRST:
                    first = am.float().argmax(dim=1)
                    mask[torch.arange(mask.size(0), device=mask.device), first] = False
                col.mask, col.buf = mask.unsqueeze(-1), halves[b % 2]
                model.base_model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=False)
                counts[b % 2] += int(mask.sum().item())
        tot = {k: halves[0][k] + halves[1][k] for k in halves[0]}
        n = sum(counts)
        out = {"mean": (tot["sum"] / n).cpu(), "hnorm": (tot["norm"] / n).cpu(), "tokens": n, "n_sent": len(lines)}
        for name, hb, c in (("A", halves[0], counts[0]), ("B", halves[1], counts[1])):
            out[f"mean_{name}"] = (hb["sum"] / c).cpu() if c else None
        if not torch.isfinite(out["mean"]).all():
            raise RuntimeError(f"{lang}: NaN/inf в средних")
        return out

    todo = sorted(need_langs - set(stats["langs"]))
    if not prompt_mode:
        log(f"средние в кэше: {sorted(stats['langs']) or '—'} | считать: {todo or '—'}")
    for lang in todo:
        t0 = time.time()
        stats["langs"][lang] = collect(lang)
        torch.save(stats, stats_path)
        if dev == "mps":
            torch.mps.empty_cache()
        log(f"  {lang}: {stats['langs'][lang]['tokens']} токенов, {time.time() - t0:.0f} с")

    def mu(lang, l):
        return stats["langs"][lang]["mean"][l]

    # --- построение векторов
    def base_diff(s, t, l):
        return mu(t, l) - mu(s, l)

    def vector(kind, s, t, l, alpha, beta=None):
        v = base_diff(s, t, l)
        if kind == "contrastive":
            ns = neighbors.get(t, [])
            v = v + beta * (mu(t, l) - torch.stack([mu(n, l) for n in ns]).mean(0))
        elif kind == "target_only":
            v = mu(t, l) - torch.stack([mu(c, l) for c in L.HIGH]).mean(0)
        elif kind == "random":
            seed = args.seed + zlib.crc32(f"{s}>{t}@{l}".encode())
            g = torch.Generator().manual_seed(seed)
            r = torch.randn(v.shape, generator=g)
            v = r / r.norm() * v.norm()
        return (alpha * v).to(dev, dt)

    for s, t in ([] if prompt_mode else pairs):
        for l in args.layers:
            dv = base_diff(s, t, l)
            msg = f"  {s}→{t} L{l}: ‖v‖/‖h‖ = {float(dv.norm()) / float(stats['langs'][s]['hnorm'][l]):.2f}"
            if args.vector == "contrastive" and neighbors.get(t):
                cv = mu(t, l) - torch.stack([mu(n, l) for n in neighbors[t]]).mean(0)
                cos = float(torch.nn.functional.cosine_similarity(dv, cv, dim=0))
                msg += (f" | соседи {','.join(neighbors[t])}: ‖μ_t−μ_N‖/‖v‖ = {float(cv.norm()) / float(dv.norm()):.2f},"
                        f" cos(v, μ_t−μ_N) = {cos:.2f}")
            if args.vector == "target_only":
                tv = mu(t, l) - torch.stack([mu(c, l) for c in L.HIGH]).mean(0)
                msg += f" | cos(v, μ_t−μ̄) = {float(torch.nn.functional.cosine_similarity(dv, tv, dim=0)):.2f}"
            log(msg)

    class Steering:
        def __init__(self, vec, layer):
            self.vec, self.layer, self.h = vec, layer, None

        def __enter__(self):
            def f(module, inputs, output):
                if isinstance(output, tuple):
                    return (output[0] + self.vec,) + tuple(output[1:])
                return output + self.vec
            self.h = layers[self.layer].register_forward_hook(f)
            return self

        def __exit__(self, *exc):
            self.h.remove()

    @torch.no_grad()
    def generate(prompts):
        outs = []
        for i in range(0, len(prompts), args.batch_size):
            batch = [[{"role": "user", "content": p}] for p in prompts[i:i + args.batch_size]]
            enc = tok.apply_chat_template(batch, add_generation_prompt=True, padding=True,
                                          return_tensors="pt", return_dict=True)
            ids, am = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
            gen = model.generate(input_ids=ids, attention_mask=am, do_sample=False,
                                 max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id)
            n = ids.shape[1]
            outs += [tok.decode(g[n:], skip_special_tokens=True).strip() for g in gen]
        return outs

    lid, mapping = load_lid(), L.flores_to_code()
    try:
        predict_lang(lid, "Das ist ein kurzer deutscher Satz.", mapping, 0.0)
    except ValueError:
        sys.exit("fastText несовместим с NumPy 2: в fasttext/FastText.py замените "
                 "np.array(probs, copy=False) на np.asarray(probs)")

    def lang_of(text):
        return predict_lang(lid, text, mapping, LID_MIN_CONFIDENCE)

    def token_ids(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    sources = sorted({s for s, _ in pairs})
    questions = {s: qs[q_start:q_end] for s, qs in load_questions(Path("data/validation"), sources, q_end).items()}
    short = {s: len(qs) for s, qs in questions.items() if len(qs) != n_q}
    if short:
        sys.exit(f"в data/validation меньше вопросов, чем нужно для [{q_start}, {q_end}): {short}")
    out_base = Path("generations") / model_name / "diffmean" / f"{q_tag}_t{args.max_new_tokens}"
    settings = {"k": n_q, "max_new_tokens": args.max_new_tokens, "dtype": args.dtype, "stats": stats_config}
    if q_start:
        settings["q_range"] = [q_start, q_end]      # без этого поля для 0…K−1 → старый кэш остаётся валидным

    # --- список прогонов: (vector, layer, alpha, beta); для prompt beta = режим инструкции
    instr = {"english": lambda q, s, t: f"{q} Respond in {L.get(t).name}.",        # = run_baseline.INSTRUCTIONS
             "target_native": lambda q, s, t: f"{q} {L.get(t).instruction}",
             "source_native": lambda q, s, t: f"{q} {L.get(s).instruction}",
             "none": lambda q, s, t: q}
    if prompt_mode:
        args.alphas = []                           # без steering и без отдельного α = 0
    runs = [] if prompt_mode else [("none", None, 0.0, None)]
    runs += [("prompt", None, 0.0, mode) for mode in (args.instructions if prompt_mode else [])]
    for a in args.alphas:
        for l in args.layers:
            if args.vector != "diff" and not args.no_diff:
                runs.append(("diff", l, a, None))
            if args.vector == "contrastive":
                runs += [("contrastive", l, a, b) for b in args.betas]
            else:
                runs.append((args.vector, l, a, None))
    jobs = [(r, p) for r in runs for p in pairs
            if not (r[0] == "contrastive" and not neighbors.get(p[1]))]
    skipped = sorted({p[1] for r in runs for p in pairs if r[0] == "contrastive" and not neighbors.get(p[1])})
    if skipped:
        log(f"контрастный вектор пропущен для целей без соседей: {skipped}")
    log(f"{len(jobs)} прогонов по {n_q} вопросов" +
        ("" if prompt_mode else " (α = 0 генерируется один раз на исходный язык)"))

    rows, t_gen, none_cache = [], [], {}
    for done, ((kind, layer, alpha, beta), (s, t)) in enumerate(jobs, 1):
        name = run_name(kind, layer, alpha, beta)
        path = out_base / name / f"{s}_to_{t}.json"
        qs = questions[s]
        cached, generated = False, False
        if path.exists() and not args.overwrite:
            data = read_json(path)
            if data.get("settings") == settings and len(data["results"]) == len(qs):
                outs, cached = [r["output"] for r in data["results"]], True
                if kind == "none":
                    none_cache.setdefault(s, outs)
        if not cached:
            t0 = time.time()
            if kind == "prompt":
                outs = generate([instr[beta](q, s, t) for q in qs])
                generated = True
            elif kind == "none":
                if s not in none_cache:
                    none_cache[s] = generate(qs)
                    generated = True
                outs = none_cache[s]
            else:
                with Steering(vector(kind, s, t, layer, alpha, beta), layer):
                    outs = generate(qs)
                generated = True
            write_json(path, {
                "source_language": s, "target_language": t, "model": MODEL,
                "method": f"prompting:{beta}" if kind == "prompt" else f"steer:{name}",
                "track": "dev", "settings": settings,
                "steering": None if kind == "prompt" else {
                    "vector": kind, "layer": layer, "alpha": alpha, "beta": beta,
                    "neighbors": neighbors.get(t) if kind == "contrastive" else None,
                    "seed": args.seed if kind == "random" else None},
                "results": [{"question_idx": q_start + j,
                             "input": instr[beta](q, s, t) if kind == "prompt" else q,
                             "output": o, "original_prompt": q}
                            for j, (q, o) in enumerate(zip(qs, outs))],
            })
            if dev == "mps":
                torch.mps.empty_cache()
            if generated:
                t_gen.append(time.time() - t0)
        m = text_metrics(outs, t, lang_of, token_ids, list(range(q_start, q_start + len(outs))))
        rows.append({"run": name, "vector": kind, "layer": layer, "alpha": alpha, "beta": beta,
                     "src": s, "tgt": t, "pair": f"{s}→{t}", "k": n_q, "q_range": f"{q_start}-{q_end}",
                     "max_new_tokens": args.max_new_tokens, "cached": cached, **m})
        left = sum(1 for (r, p) in jobs[done:] if r[0] != "none")
        eta = f", осталось ~{np.mean(t_gen) * left / 60:.0f} мин" if t_gen and left else ""
        how = "кэш" if cached else (f"{t_gen[-1]:.0f} с" if generated else "α=0, тот же текст")
        cat_str = " ".join(f"{c[:5]} {m[f'LFS_{c}']:.2f}" for c in CATEGORIES if not np.isnan(m[f"LFS_{c}"]))
        log(f"[{done}/{len(jobs)}] {name:>22} {s}→{t}: LFS {m['LFS']:.2f} (хвост {m['LFS_tail']:.2f}; "
            f"{cat_str}) | rep4 {m['rep4']:.2f} | не цель: {m['other']} | {how}{eta}")

    df = pd.DataFrame(rows)
    csv_path = art / f"diffmean_sweep_{model_name}.csv"
    keys = ["run", "src", "tgt", "q_range", "max_new_tokens"]
    df_all = pd.concat([pd.read_csv(csv_path), df]) if csv_path.exists() else df
    if "q_range" not in df_all:
        df_all["q_range"] = np.nan
    old = df_all["q_range"].isna()                 # старые строки: вопросы 0…k−1
    df_all.loc[old, "q_range"] = "0-" + df_all.loc[old, "k"].astype(int).astype(str)
    df_all.drop_duplicates(subset=keys, keep="last").to_csv(csv_path, index=False)

    report = summarize(df)
    stamp = time.strftime("%Y%m%d-%H%M")
    md_path = art / f"steer_exp_{args.vector}_{stamp}.md"
    md_path.write_text(f"# {'Prompt baseline' if prompt_mode else 'Steering'} · {args.vector} · {model_name}\n\n"
                       f"questions {q_start}–{q_end - 1} (n = {n_q}), {args.max_new_tokens} tokens, "
                       + (f"instructions {args.instructions}" if prompt_mode else f"layers {args.layers}, α {args.alphas}")
                       + (f", β {args.betas}, neighbors {neighbors}" if args.vector == "contrastive" else "")
                       + "\n\n" + report, encoding="utf-8")
    print("\n" + report)
    log(f"готово. сводка: {md_path} | CSV: {csv_path} | генерации: {out_base}")


if __name__ == "__main__":
    main()
