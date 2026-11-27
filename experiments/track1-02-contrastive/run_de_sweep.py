#!/usr/bin/env python3
"""DiffMean-эксперимент на tiny-aya-global: de → en, ar, ja, zh, ru, hi, ko.

Сетка (по умолчанию): слои 24 и 28 по отдельности, α ∈ {0.75, 1.0}, плюс α = 0 (без вмешательства).
30 вопросов валидации multilingual benchmark на de, до 256 новых токенов, жадная генерация, без инструкции о языке.

Запуск из ThesisFolder (репозиторий steering-benchmark рядом) или из корня репозитория:
    source .venv/bin/activate
    caffeinate -i python run_de_sweep.py            # caffeinate не даёт Mac уснуть

Прерванный прогон продолжается: готовые файлы с теми же настройками не перегенерируются.
Совместим с 02_diffmean.ipynb: тот же кэш средних, те же папки и тот же CSV.
"""
import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- параметры
MODEL = "CohereLabs/tiny-aya-global"
SOURCE = "de"
TARGETS = ["en", "ar", "ja", "zh", "ru", "hi", "ko"]
LAYERS = [24, 28]                 # декодер-слои, нумерация с 0 (всего 36)
ALPHAS = [1.0, 0.75]              # α = 0 добавляется автоматически
K = 30                            # вопросов из data/validation/de.txt
MAX_NEW_TOKENS = 256
BATCH_SIZE = 8
SCALE, POSITIONS, N_STEER_LAYERS = "raw", "all", 1
LID_MIN_CONFIDENCE = 0.9

# сбор средних: должен совпадать с 02_diffmean.ipynb, чтобы кэш был общим
N_SENT, MAXLEN, MEAN_BS, SKIP_FIRST, PAD_TO_MAX = 200, 96, 8, True, False


# --------------------------------------------------------------------------- чистые функции (без torch)
def run_name(layer, alpha, scale=SCALE, positions=POSITIONS, n_layers=N_STEER_LAYERS):
    if alpha == 0:
        return "none"
    span = f"L{layer}" if n_layers == 1 else f"L{layer}-{layer + n_layers - 1}"
    return f"{span}_a{alpha:g}_{scale}_{positions}"


def distinct1(ids):
    return len(set(ids)) / len(ids) if ids else 0.0


def rep_ngram(ids, n=4):
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def text_metrics(outs, tgt, lang_of, token_ids):
    """lang_of(text) -> код языка; token_ids(text) -> список id токенов."""
    preds = Counter(lang_of(o) for o in outs)
    ids = [token_ids(o) for o in outs]
    other = [f"{l}:{n}" for l, n in preds.most_common() if l != tgt]
    return {"LFS": preds[tgt] / len(outs), "other": ", ".join(other) or "—",
            "distinct1": float(np.mean([distinct1(x) for x in ids])),
            "rep4": float(np.mean([rep_ngram(x) for x in ids])),
            "len": float(np.mean([len(x) for x in ids]))}


def configs(layers, alphas):
    """Сначала опорная линия, потом самые важные конфигурации: при прерывании главное уже посчитано."""
    out = [(None, 0.0)]
    for a in sorted({a for a in alphas if a != 0}, reverse=True):
        for l in layers:
            out.append((l, a))
    return out


def summarize(df: pd.DataFrame) -> str:
    """Markdown: LFS и rep4, строки — целевой язык, столбцы — конфигурация."""
    order = list(dict.fromkeys(df["run"]))
    lfs = df.pivot(index="tgt", columns="run", values="LFS")[order]
    rep = df.pivot(index="tgt", columns="run", values="rep4")[order]
    lfs.loc["mean"] = lfs.mean()
    rep.loc["mean"] = rep.mean()

    def md(t, title):
        head = "| target | " + " | ".join(t.columns) + " |"
        sep = "|---" * (len(t.columns) + 1) + "|"
        rows = [f"| {i} | " + " | ".join(f"{v:.2f}" for v in r) + " |" for i, r in t.iterrows()]
        return "\n".join([f"### {title}", "", head, sep, *rows, ""])

    misses = df[df["other"] != "—"][["run", "tgt", "LFS", "other"]]
    miss_md = "\n".join(f"- {r.run} · de→{r.tgt}: LFS {r.LFS:.2f}, вместо цели: {r.other}"
                        for r in misses.itertuples()) or "- нет"
    return "\n".join([md(lfs, "LFS (доля ответов на целевом языке)"),
                      md(rep, "rep4 (доля повторяющихся 4-грамм; рост = вырождение)"),
                      "### На каком языке ответы, когда не на целевом", "", miss_md, ""])


# --------------------------------------------------------------------------- работа с моделью
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="steering-benchmark", help="путь к репозиторию (по умолчанию подпапка рядом)")
    ap.add_argument("--targets", nargs="+", default=TARGETS)
    ap.add_argument("--layers", nargs="+", type=int, default=LAYERS)
    ap.add_argument("--alphas", nargs="+", type=float, default=ALPHAS)
    ap.add_argument("-k", type=int, default=K)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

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
    from steering.io_utils import load_questions, read_lines, write_json, read_json
    from evaluate import load_lid, predict_lang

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
    log_path = art / f"de_sweep_{model_name}.log"

    def log(msg=""):
        line = f"{time.strftime('%H:%M:%S')}  {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    for t in args.targets:
        if t not in L.REGISTRY or t == SOURCE:
            sys.exit(f"недопустимый целевой язык: {t}")

    log(f"репозиторий: {repo}")
    log(f"torch {torch.__version__} | transformers {transformers.__version__} | {dev} | {args.dtype}")
    log(f"de → {', '.join(args.targets)} | слои {args.layers} | α {args.alphas} (+0) | "
        f"K={args.k}, {args.max_new_tokens} токенов")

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

    # --- средние активации (тот же кэш, что в 02_diffmean.ipynb)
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
                enc = tok(lines[i:i + MEAN_BS], return_tensors="pt", truncation=True, max_length=MAXLEN,
                          padding="max_length" if PAD_TO_MAX else True)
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

    need = [l for l in [SOURCE, *args.targets] if l not in stats["langs"]]
    log(f"средние в кэше: {sorted(stats['langs']) or '—'} | считать: {need or '—'}")
    for lang in need:
        t0 = time.time()
        stats["langs"][lang] = collect(lang)
        torch.save(stats, stats_path)
        if dev == "mps":
            torch.mps.empty_cache()
        log(f"  {lang}: {stats['langs'][lang]['tokens']} токенов, {time.time() - t0:.0f} с")

    for t in args.targets:
        v = [stats["langs"][t]["mean"][l] - stats["langs"][SOURCE]["mean"][l] for l in args.layers]
        h = [float(stats["langs"][SOURCE]["hnorm"][l]) for l in args.layers]
        log("  ‖v‖/‖h‖ de→" + t + ": " + ", ".join(f"L{l} {float(x.norm()) / y:.2f}" for l, x, y in zip(args.layers, v, h)))

    # --- steering и генерация
    class Steering:
        def __init__(self, vectors):
            self.vectors, self.handles = vectors, []

        def __enter__(self):
            for i, v in self.vectors.items():
                self.handles.append(layers[i].register_forward_hook(self.hook(v)))
            return self

        def __exit__(self, *exc):
            for h in self.handles:
                h.remove()

        def hook(self, v):
            def f(module, inputs, output):
                if isinstance(output, tuple):
                    return (output[0] + v,) + tuple(output[1:])
                return output + v
            return f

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

    def vectors_for(tgt, layer, alpha):
        return {l: (alpha * (stats["langs"][tgt]["mean"][l] - stats["langs"][SOURCE]["mean"][l])).to(dev, dt)
                for l in range(layer, min(layer + N_STEER_LAYERS, n_layers))}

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

    questions = load_questions(Path("data/validation"), [SOURCE], args.k)[SOURCE]
    out_base = Path("generations") / model_name / "diffmean" / f"k{args.k}_t{args.max_new_tokens}"
    settings = {"k": args.k, "max_new_tokens": args.max_new_tokens, "dtype": args.dtype, "stats": stats_config}

    cfgs = configs(args.layers, args.alphas)
    # α = 0 не зависит от цели вектора, но LFS считается относительно цели — генерация одна на все цели
    total = len(cfgs) * len(args.targets)
    log(f"{len(cfgs)} конфигураций × {len(args.targets)} целей = {total} прогонов по {len(questions)} вопросов")

    rows, done, t_gen = [], 0, []
    none_outs = None
    for layer, alpha in cfgs:
        name = run_name(layer, alpha)
        log(f"--- {name}")
        for tgt in args.targets:
            done += 1
            path = out_base / name / f"{SOURCE}_to_{tgt}.json"
            cached, generated = False, False
            if path.exists() and not args.overwrite:
                data = read_json(path)
                if data.get("settings") == settings and len(data["results"]) == len(questions):
                    outs, cached = [r["output"] for r in data["results"]], True
            if not cached:
                t0 = time.time()
                if alpha == 0:
                    if none_outs is None:
                        none_outs, generated = generate(questions), True
                    outs = none_outs
                else:
                    with Steering(vectors_for(tgt, layer, alpha)):
                        outs = generate(questions)
                    generated = True
                write_json(path, {
                    "source_language": SOURCE, "target_language": tgt, "model": MODEL,
                    "method": f"diffmean:{name}", "track": "dev", "settings": settings,
                    "steering": {"layer": layer, "n_layers": N_STEER_LAYERS, "alpha": alpha,
                                 "scale": SCALE, "positions": POSITIONS},
                    "results": [{"question_idx": j, "input": q, "output": o, "original_prompt": q}
                                for j, (q, o) in enumerate(zip(questions, outs))],
                })
                if dev == "mps":
                    torch.mps.empty_cache()
                if generated:
                    t_gen.append(time.time() - t0)
            if alpha == 0 and none_outs is None:
                none_outs = outs
            m = text_metrics(outs, tgt, lang_of, token_ids)
            rows.append({"run": name, "layer": layer, "alpha": alpha, "scale": SCALE, "positions": POSITIONS,
                         "n_layers": N_STEER_LAYERS, "src": SOURCE, "tgt": tgt, "pair": f"{SOURCE}→{tgt}",
                         "k": args.k, "max_new_tokens": args.max_new_tokens, "cached": cached, **m})
            remaining = total - done
            eta = f", осталось ~{np.mean(t_gen) * remaining / 60:.0f} мин" if t_gen and remaining else ""
            log(f"[{done}/{total}] de→{tgt}: LFS {m['LFS']:.2f} | rep4 {m['rep4']:.2f} | "
                f"не цель: {m['other']} | {'кэш' if cached else (f'{t_gen[-1]:.0f} с' if generated else 'α=0, тот же текст')}{eta}")

    # --- итоги
    df = pd.DataFrame(rows)
    csv_path = art / f"diffmean_sweep_{model_name}.csv"
    keys = ["run", "src", "tgt", "k", "max_new_tokens"]
    if csv_path.exists():
        df_all = pd.concat([pd.read_csv(csv_path), df]).drop_duplicates(subset=keys, keep="last")
    else:
        df_all = df
    df_all.to_csv(csv_path, index=False)

    report = summarize(df)
    md_path = art / f"de_sweep_summary_k{args.k}_t{args.max_new_tokens}.md"
    md_path.write_text(f"# DiffMean de → targets · {model_name}\n\n"
                       f"K = {args.k}, {args.max_new_tokens} tokens, scale {SCALE}, positions {POSITIONS}\n\n"
                       + report, encoding="utf-8")
    print("\n" + report)
    log(f"готово. CSV: {csv_path} | сводка: {md_path} | генерации: {out_base}")
    log(f"полная оценка с судьёй (на GPU): python evaluate.py --gen-dir {out_base}/<конфигурация>")


if __name__ == "__main__":
    main()
