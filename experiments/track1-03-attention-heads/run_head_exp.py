#!/usr/bin/env python3
"""Эксперименты с головами внимания на tiny-aya-global (ночной прогон).

Идея: та же методология, что DiffMean, но на уровне отдельных голов внимания.
Для головы h слоя ℓ берём вход o_proj (конкатенация выходов голов, z ∈ R^{n_heads·head_dim})
и считаем средние μ^z_lang по FLORES+ (как для residual). Вклад головы в residual:
c_h(Δ) = W_O[:, h] · Δz_h. Головы ранжируем по проекции вклада на направление языка в residual.

Скоры голов (слои --head-layers, по умолчанию 22–28):
  write(s→t)  = c_h(μ^z_t − μ^z_s) · unit(μ_t − μ_s)        голова «пишет» направление цели
  src(s)      = c_h(μ^z_s − μ̄^z) · unit(μ_s − μ̄)            голова несёт идентичность исходного языка
  nb(t, N)    = c_h(μ^z_N − μ^z_t) · unit(μ_N − μ_t)          голова отличает соседа (bg/uk, ja …) от цели

Группы прогонов (на каждую пару):
  A  hs-raw-kK / hs-match-kK   steering только через top-K голов по write: z_h += α(μ^z_t − μ^z_s)_h;
                               raw: α = 1; match: суммарный вклад нормирован на ‖μ_t − μ_s‖ слоя 24
  B  hs-rand-k16               контроль: 16 случайных голов из тех же слоёв, тот же масштаб (match)
  C  L24+nb-kK                 DiffMean L24 α1 + на top-K «соседских» головах z_h += (μ^z_t − μ^z_N)_h  (против bg/uk, ja↔zh)
  D  L24+nbabl-k8              DiffMean L24 α1 + 8 «соседских» голов зажаты в μ^z_t (выключены как различители)
  E  srcabl-k16                только выключение 16 голов исходного языка (z_h ← μ̄^z_h), без steering
  F  L24+srcabl-k16            DiffMean L24 α1 + то же выключение
  G  dirabl-L20-35             Arditi: из residual слоёв 20–35 вырезается направление исходного языка unit(μ_s − μ̄)
  H  L24+dirabl-L25-35         DiffMean L24 α1 + вырезание направления источника после слоя 24
Сравнение: none (α = 0) и L24_a1_raw_all — берутся из кэша run_steer_exp.py, если уже есть.

Артефакты: artifacts/head_scores_<src>_<tgt>.csv, artifacts/head_map_*.png, artifacts/head_exp_<model>.csv
(дописывается после каждого прогона — частичные результаты не теряются), artifacts/head_exp_<время>.md,
генерации в generations/<model>/diffmean/k30_t256/<run>/, лог artifacts/head_exp_<model>.log.

Запуск (из ThesisFolder, окружение активировано):
  python run_head_exp.py --dry-run                       # план и оценка времени, без модели
  python run_head_exp.py --smoke                         # ~3 мин: проверка всего пути на 2 вопросах
  caffeinate -i python run_head_exp.py --batch-size 30   # ночной прогон (~100 генераций, ~2.5–3.5 ч)
Повторный запуск продолжает с места остановки (готовые прогоны берутся из кэша).
"""
import argparse
import csv
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_steer_exp import (CATEGORIES, DEFAULT_NEIGHBORS, EXTRA_FLORES, LID_MIN_CONFIDENCE, MAXLEN, MEAN_BS,  # noqa: E402
                           MODEL, N_SENT, SKIP_FIRST, parse_neighbors, parse_pairs, summarize, text_metrics)

DEFAULT_PAIRS = ["de:ru", "de:zh", "ja:ru", "zh:ko", "de:ko", "hi:ar"]
HEAD_LAYERS = list(range(22, 29))
STEER_LAYER = 24
SEC_PER_GEN = 85                   # 30 вопросов × 256 токенов при batch 30 на M2 Pro
GROUP_ORDER = "ACBDHEFG"           # самое информативное — первым (если ночь прервётся)

SCRIPTS = {"Cyrl": [(0x0400, 0x04FF)], "Arab": [(0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)],
           "Deva": [(0x0900, 0x097F)], "Hang": [(0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F)],
           "Kana": [(0x3040, 0x30FF)], "Hani": [(0x4E00, 0x9FFF), (0x3400, 0x4DBF)], "Grek": [(0x0370, 0x03FF)],
           "Thai": [(0x0E00, 0x0E7F)], "Hebr": [(0x0590, 0x05FF)]}
TARGET_SCRIPTS = {"ru": {"Cyrl"}, "uk": {"Cyrl"}, "bg": {"Cyrl"}, "ar": {"Arab"}, "fa": {"Arab"}, "hi": {"Deva"},
                  "ko": {"Hang"}, "ja": {"Kana", "Hani"}, "zh": {"Hani"}, "en": set(), "de": set(), "es": set(),
                  "fr": set()}


# --------------------------------------------------------------------------- чистые функции
def script_of(ch):
    o = ord(ch)
    for name, ranges in SCRIPTS.items():
        if any(a <= o <= b for a, b in ranges):
            return name
    return None


def foreign_script(text, tgt, min_chars=3):
    """True, если в ответе ≥ min_chars букв письменности, чуждой цели (латиница не считается)."""
    allowed = TARGET_SCRIPTS.get(tgt, set())
    n = sum(1 for c in text if c.isalpha() and (s := script_of(c)) and s not in allowed)
    return n >= min_chars


def build_plan(pairs, neighbors, groups, smoke=False):
    """Список прогонов: dict(name, group, pair, spec). spec описывает вмешательства."""
    ks_hs = [16] if smoke else [8, 16, 32, 112]
    ks_nb = [8] if smoke else [8, 16]
    plan = []
    for g in GROUP_ORDER:
        if g not in groups:
            continue
        for s, t in pairs:
            has_nb = bool(neighbors.get(t))
            if g == "A":
                for k in ks_hs:
                    for scale in ("match", "raw"):
                        plan.append(dict(name=f"hs-{scale}-k{k}_a1", group=g, pair=(s, t),
                                         spec=dict(heads=dict(mode="write", k=k, scale=scale, alpha=1.0))))
            elif g == "B":
                plan.append(dict(name="hs-rand-k16_a1", group=g, pair=(s, t),
                                 spec=dict(heads=dict(mode="rand", k=16, scale="match", alpha=1.0))))
            elif g == "C" and has_nb:
                for k in ks_nb:
                    plan.append(dict(name=f"L24_a1+nb-k{k}", group=g, pair=(s, t),
                                     spec=dict(resid=(STEER_LAYER, 1.0), nb=dict(mode="steer", k=k, alpha=1.0))))
            elif g == "D" and has_nb:
                plan.append(dict(name="L24_a1+nbabl-k8", group=g, pair=(s, t),
                                 spec=dict(resid=(STEER_LAYER, 1.0), nb=dict(mode="ablate", k=8))))
            elif g == "E":
                plan.append(dict(name="srcabl-k16", group=g, pair=(s, t), spec=dict(src=dict(k=16))))
            elif g == "F":
                plan.append(dict(name="L24_a1+srcabl-k16", group=g, pair=(s, t),
                                 spec=dict(resid=(STEER_LAYER, 1.0), src=dict(k=16))))
            elif g == "G":
                plan.append(dict(name="dirabl-L20-35", group=g, pair=(s, t), spec=dict(dirabl=(20, 35))))
            elif g == "H":
                plan.append(dict(name="L24_a1+dirabl-L25-35", group=g, pair=(s, t),
                                 spec=dict(resid=(STEER_LAYER, 1.0), dirabl=(25, 35))))
    return plan


def top_k(scores, k):
    """scores: dict (layer, head) -> float; k самых больших (положительных первыми)."""
    return [lh for lh, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:k]]


def append_csv(path, row):
    new = not path.exists()
    if not new:
        with open(path, encoding="utf-8") as f:
            header = next(csv.reader(f))
        missing = [k for k in row if k not in header]
        if missing:                                  # новые колонки → переписываем файл целиком
            df = pd.concat([pd.read_csv(path), pd.DataFrame([row])], ignore_index=True)
            df.to_csv(path, index=False)
            return
    else:
        header = list(row)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in header})


# --------------------------------------------------------------------------- основная часть
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="steering-benchmark")
    ap.add_argument("--pairs", nargs="+", default=DEFAULT_PAIRS)
    ap.add_argument("--neighbors", nargs="+", default=DEFAULT_NEIGHBORS)
    ap.add_argument("--groups", default="ABCDEFGH", help="какие группы прогонов (буквы A–H)")
    ap.add_argument("--head-layers", nargs="+", type=int, default=HEAD_LAYERS)
    ap.add_argument("-k", type=int, default=30)
    ap.add_argument("--q-start", type=int, default=None)
    ap.add_argument("--q-end", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=30)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="только план и оценка времени")
    ap.add_argument("--smoke", action="store_true", help="быстрая проверка: 2 вопроса, 12 токенов, de→ru, отдельный кэш")
    args = ap.parse_args()

    n_sent = N_SENT
    if args.smoke:
        args.pairs, args.k, args.max_new_tokens, n_sent = ["de:ru"], 2, 12, 16
    pairs = parse_pairs(args.pairs)
    neighbors = parse_neighbors(args.neighbors)
    groups = set(args.groups.upper())
    q_start = 0 if args.q_start is None else args.q_start
    q_end = (args.k if args.q_start is None else 70) if args.q_end is None else args.q_end
    if not 0 <= q_start < q_end <= 70:
        ap.error(f"неверный диапазон вопросов [{q_start}, {q_end})")
    n_q = q_end - q_start
    q_tag = f"k{n_q}" if q_start == 0 else f"q{q_start}-{q_end}"
    plan = build_plan(pairs, neighbors, groups, smoke=args.smoke)

    n_base = 2 * len(pairs)
    est = len(plan) * SEC_PER_GEN * max(n_q / 30, 0.1) * max(args.max_new_tokens / 256, 0.1) / 60
    print(f"план: {len(plan)} прогонов с вмешательством (+ до {n_base} базовых из кэша), "
          f"≈ {est:.0f} мин генерации при batch 30 (+ ~5 мин на средние голов)")
    if args.dry_run:
        for p in plan:
            print(f"  [{p['group']}] {p['pair'][0]}→{p['pair'][1]:<3} {p['name']}")
        return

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
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from steering import languages as L
    from steering.io_utils import load_questions, read_json, read_lines, write_json, write_lines
    from evaluate import load_lid, predict_lang

    for s, t in pairs:
        for c in (s, t, *neighbors.get(t, [])):
            if c not in L.REGISTRY and c not in EXTRA_FLORES:
                sys.exit(f"неизвестный код языка: {c}")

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
    sfx = "_smoke" if args.smoke else ""
    log_path = art / f"head_exp_{model_name}{sfx}.log"

    def log(msg=""):
        line = f"{time.strftime('%H:%M:%S')}  {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    log("=" * 60)
    log(f"репозиторий: {repo} | torch {torch.__version__} | transformers {transformers.__version__} | {dev} | {args.dtype}")
    log(f"пары {' '.join(f'{s}→{t}' for s, t in pairs)} | группы {''.join(sorted(groups))} | слои голов "
        f"{args.head_layers} | вопросы {q_start}–{q_end - 1} | {args.max_new_tokens} токенов | {len(plan)} прогонов")

    # --- языки, для которых нужны средние
    need = set(L.HIGH)
    for s, t in pairs:
        need |= {s, t, *neighbors.get(t, [])}

    def ensure_train(lang):
        path = Path("data/train") / f"{lang}.txt"
        if path.exists():
            return
        config = EXTRA_FLORES.get(lang) or L.flores_config(lang, "flores_plus")
        from datasets import load_dataset
        log(f"скачиваю FLORES+ {config} → {path}")
        sents = []
        for split in ("dev", "devtest"):
            ds = load_dataset("openlanguagedata/flores_plus", config, split=split)
            col = "text" if "text" in ds.column_names else ds.column_names[-1]
            sents += [x for x in ds[col] if x and x.strip()]
        write_lines(path, sents)

    for lang in sorted(need):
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
    o_projs = []
    for i, layer in enumerate(layers):
        op = getattr(getattr(layer, "self_attn", None), "o_proj", None)
        if op is None:
            cands = [m for n, m in layer.named_modules() if n.endswith("o_proj")]
            if not cands:
                sys.exit(f"слой {i}: не нашёл o_proj")
            op = cands[0]
        o_projs.append(op)
    cfg = model.config.get_text_config()
    n_layers, d, n_heads = len(layers), cfg.hidden_size, cfg.num_attention_heads
    z_dim = o_projs[0].in_features
    hd = z_dim // n_heads
    if hd * n_heads != z_dim:
        sys.exit(f"o_proj.in_features = {z_dim} не делится на {n_heads} голов")
    bad = [l for l in args.head_layers + [STEER_LAYER] if not 0 <= l < n_layers]
    if bad:
        sys.exit(f"слои вне 0..{n_layers - 1}: {bad}")
    log(f"модель загружена за {time.time() - t0:.0f} с: {n_layers} слоёв, d = {d}, {n_heads} голов × {hd}")

    # --- средние: residual (общий кэш с run_steer_exp) и вход o_proj (кэш голов)
    res_cfg = {"model": MODEL, "n_sent": n_sent, "maxlen": MAXLEN, "skip_first": SKIP_FIRST,
               "batch": MEAN_BS, "site": "decoder_layer_output"}
    z_cfg = {**res_cfg, "site": "o_proj_input"}
    res_path = art / f"diffmean_stats_{model_name}{sfx}.pt"
    z_path = art / f"head_stats_{model_name}{sfx}.pt"
    res = torch.load(res_path) if res_path.exists() else None
    if not res or res.get("config") != res_cfg:
        res = {"config": res_cfg, "langs": {}}
    hz = torch.load(z_path) if z_path.exists() else None
    if not hz or hz.get("config") != z_cfg:
        hz = {"config": z_cfg, "langs": {}}

    @torch.no_grad()
    def collect(lang, want_res, want_z):
        lines = read_lines(Path("data/train") / f"{lang}.txt", n_sent)
        st = {"mask": None, "half": 0}
        bufs = [{"sum": torch.zeros(n_layers, d, device=dev), "norm": torch.zeros(n_layers, device=dev),
                 "z": torch.zeros(n_layers, z_dim, device=dev)} for _ in range(2)]
        counts = [0, 0]

        def res_hook(i):
            def f(module, inputs, output):
                h = (output[0] if isinstance(output, tuple) else output).float()
                h = torch.where(st["mask"], h, torch.zeros((), device=h.device))
                bufs[st["half"]]["sum"][i] += h.sum(dim=(0, 1))
                bufs[st["half"]]["norm"][i] += h.norm(dim=-1).sum()
            return f

        def z_hook(i):
            def f(module, args_):
                z = args_[0].float()
                z = torch.where(st["mask"], z, torch.zeros((), device=z.device))
                bufs[st["half"]]["z"][i] += z.sum(dim=(0, 1))
            return f

        handles = []
        if want_res:
            handles += [layer.register_forward_hook(res_hook(i)) for i, layer in enumerate(layers)]
        if want_z:
            handles += [op.register_forward_pre_hook(z_hook(i)) for i, op in enumerate(o_projs)]
        try:
            for b, i in enumerate(range(0, len(lines), MEAN_BS)):
                enc = tok(lines[i:i + MEAN_BS], return_tensors="pt", truncation=True, max_length=MAXLEN, padding=True)
                ids, am = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
                pos = (am.long().cumsum(-1) - 1).clamp(min=0)
                mask = am.bool()
                if SKIP_FIRST:
                    first = am.float().argmax(dim=1)
                    mask[torch.arange(mask.size(0), device=mask.device), first] = False
                st["mask"], st["half"] = mask.unsqueeze(-1), b % 2
                model.base_model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=False)
                counts[b % 2] += int(mask.sum().item())
        finally:
            for h in handles:
                h.remove()
        n = sum(counts)
        out_res = out_z = None
        if want_res:
            tot_sum, tot_norm = bufs[0]["sum"] + bufs[1]["sum"], bufs[0]["norm"] + bufs[1]["norm"]
            out_res = {"mean": (tot_sum / n).cpu(), "hnorm": (tot_norm / n).cpu(), "tokens": n, "n_sent": len(lines)}
            for name, hb, c in (("A", bufs[0], counts[0]), ("B", bufs[1], counts[1])):
                out_res[f"mean_{name}"] = (hb["sum"] / c).cpu() if c else None
            if not torch.isfinite(out_res["mean"]).all():
                raise RuntimeError(f"{lang}: NaN/inf в residual-средних")
        if want_z:
            out_z = {"mean": ((bufs[0]["z"] + bufs[1]["z"]) / n).cpu(), "tokens": n}
            if not torch.isfinite(out_z["mean"]).all():
                raise RuntimeError(f"{lang}: NaN/inf в средних голов")
        return out_res, out_z

    todo = sorted(lang for lang in need if lang not in res["langs"] or lang not in hz["langs"])
    log(f"средние голов в кэше: {sorted(hz['langs']) or '—'} | считать: {todo or '—'}")
    for lang in todo:
        t0 = time.time()
        r_, z_ = collect(lang, lang not in res["langs"], lang not in hz["langs"])
        if r_ is not None:
            res["langs"][lang] = r_
            torch.save(res, res_path)
        if z_ is not None:
            hz["langs"][lang] = z_
            torch.save(hz, z_path)
        if dev == "mps":
            torch.mps.empty_cache()
        log(f"  {lang}: {time.time() - t0:.0f} с")

    # --- скоры голов
    def mr(lang, l):
        return res["langs"][lang]["mean"][l]

    def mz(lang, l):
        return hz["langs"][lang]["mean"][l]

    def mean_of(fn, langs, l):
        return torch.stack([fn(x, l) for x in langs]).mean(0)

    def unit(v):
        return v / v.norm().clamp_min(1e-8)

    W_cache = {}

    def W(l):                                         # [d, n_heads, hd] на CPU, float32
        if l not in W_cache:
            W_cache[l] = o_projs[l].weight.detach().float().cpu().view(d, n_heads, hd)
        return W_cache[l]

    def contrib(l, dz):                               # dz [z_dim] → вклады голов в residual [n_heads, d]
        return torch.einsum("dhk,hk->hd", W(l), dz.view(n_heads, hd))

    def head_scores(kind, s, t, l):
        if kind == "write":
            dz, dr = mz(t, l) - mz(s, l), mr(t, l) - mr(s, l)
        elif kind == "src":
            dz, dr = mz(s, l) - mean_of(mz, L.HIGH, l), mr(s, l) - mean_of(mr, L.HIGH, l)
        elif kind == "nb":
            ns = neighbors[t]
            dz, dr = mean_of(mz, ns, l) - mz(t, l), mean_of(mr, ns, l) - mr(t, l)
        c = contrib(l, dz)
        return (c @ unit(dr)).tolist(), c.norm(dim=-1).tolist()

    scores = {}
    for s, t in pairs:
        kinds = ["write", "src"] + (["nb"] if neighbors.get(t) else [])
        rows = []
        for kind in kinds:
            sc = {}
            for l in args.head_layers:
                proj, norms = head_scores(kind, s, t, l)
                for h in range(n_heads):
                    sc[(l, h)] = proj[h]
                    rows.append({"kind": kind, "layer": l, "head": h, "proj": proj[h], "norm": norms[h]})
            scores[(s, t, kind)] = sc
        pd.DataFrame(rows).to_csv(art / f"head_scores_{s}_{t}{sfx}.csv", index=False)
        tops = {k: top_k(scores[(s, t, k)], 5) for k in kinds}
        log(f"  {s}→{t} top-5 голов: " + " | ".join(f"{k}: " + ", ".join(f"L{l}.{h}" for l, h in v)
                                                    for k, v in tops.items()))

    # --- карта языковой избирательности голов (все слои) — для текста ВКР
    try:
        sel = np.zeros((n_layers, n_heads))
        for l in range(n_layers):
            zbar = mean_of(mz, L.HIGH, l)
            sel[l] = np.mean([contrib(l, mz(x, l) - zbar).norm(dim=-1).numpy() for x in L.HIGH], axis=0)
            W_cache.pop(l, None) if l not in args.head_layers else None
        pd.DataFrame(sel, columns=[f"h{h}" for h in range(n_heads)]).rename_axis("layer").to_csv(
            art / f"head_selectivity_{model_name}{sfx}.csv")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 1 + len(pairs), figsize=(3.2 * (1 + len(pairs)), 6.5))
        axes = np.atleast_1d(axes)
        im = axes[0].imshow(sel, aspect="auto", cmap="viridis")
        axes[0].set_title("language selectivity\n(mean ‖c_h(μ_lang − μ̄)‖)", fontsize=9)
        axes[0].set_xlabel("head"); axes[0].set_ylabel("layer")
        fig.colorbar(im, ax=axes[0], fraction=0.046)
        for ax, (s, t) in zip(axes[1:], pairs):
            m = np.array([[scores[(s, t, "write")][(l, h)] for h in range(n_heads)] for l in args.head_layers])
            v = np.abs(m).max() or 1
            im = ax.imshow(m, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v)
            ax.set_yticks(range(len(args.head_layers)), args.head_layers)
            ax.set_title(f"{s}→{t}: write score", fontsize=9); ax.set_xlabel("head")
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(art / f"head_map_{model_name}{sfx}.png", dpi=160)
        plt.close(fig)
        log(f"карта голов: {art / f'head_map_{model_name}{sfx}.png'}")
    except Exception as e:                             # карта — не критично для ночного прогона
        log(f"карта голов не построена: {e!r}")

    # --- вмешательства
    def build(spec, s, t):
        """→ (z_edits: {layer: {"add": tensor|None, "idx": list, "val": tensor}}, resid: [(l, vec)], dirabl: [(l, r)], info)"""
        z_edits, resid, dirs, info = {}, [], [], {}

        def zl(l):
            return z_edits.setdefault(l, {"add": torch.zeros(z_dim), "idx": [], "val": torch.zeros(z_dim)})

        if "resid" in spec:
            l, a = spec["resid"]
            resid.append((l, a * (mr(t, l) - mr(s, l))))
        if "heads" in spec:
            hs = spec["heads"]
            if hs["mode"] == "write":
                chosen = top_k(scores[(s, t, "write")], hs["k"])
            else:
                rng = np.random.default_rng(args.seed + zlib.crc32(f"{s}>{t}".encode()))
                allh = [(l, h) for l in args.head_layers for h in range(n_heads)]
                chosen = [allh[i] for i in rng.choice(len(allh), size=min(hs["k"], len(allh)), replace=False)]
            total = torch.zeros(d)
            for l, h in chosen:
                dz = (mz(t, l) - mz(s, l))[h * hd:(h + 1) * hd]
                zl(l)["add"][h * hd:(h + 1) * hd] += dz
                total += W(l)[:, h, :] @ dz
            ref = (mr(t, STEER_LAYER) - mr(s, STEER_LAYER)).norm()
            factor = hs["alpha"] * (float(ref / total.norm().clamp_min(1e-8)) if hs["scale"] == "match" else 1.0)
            for l in {l for l, _ in chosen}:
                z_edits[l]["add"] *= factor
            info.update(heads=[f"L{l}.{h}" for l, h in chosen], scale_factor=round(factor, 3),
                        raw_norm_ratio=round(float(total.norm() / ref), 3))
        if "nb" in spec:
            nb = spec["nb"]
            chosen = top_k(scores[(s, t, "nb")], nb["k"])
            for l, h in chosen:
                sl = slice(h * hd, (h + 1) * hd)
                if nb["mode"] == "steer":
                    zl(l)["add"][sl] += nb["alpha"] * (mz(t, l) - mean_of(mz, neighbors[t], l))[sl]
                else:
                    zl(l)["idx"] += list(range(h * hd, (h + 1) * hd))
                    zl(l)["val"][sl] = mz(t, l)[sl]
            info["nb_heads"] = [f"L{l}.{h}" for l, h in chosen]
        if "src" in spec:
            chosen = top_k(scores[(s, t, "src")], spec["src"]["k"])
            for l, h in chosen:
                sl = slice(h * hd, (h + 1) * hd)
                zl(l)["idx"] += list(range(h * hd, (h + 1) * hd))
                zl(l)["val"][sl] = mean_of(mz, L.HIGH, l)[sl]
            info["src_heads"] = [f"L{l}.{h}" for l, h in chosen]
        if "dirabl" in spec:
            lo, hi = spec["dirabl"]
            for l in range(lo, min(hi, n_layers - 1) + 1):
                dirs.append((l, unit(mr(s, l) - mean_of(mr, L.HIGH, l))))
            info["dirabl_layers"] = [lo, min(hi, n_layers - 1)]
        return z_edits, resid, dirs, info

    class Interventions:
        def __init__(self, z_edits, resid, dirs):
            self.z_edits, self.resid, self.dirs, self.handles = z_edits, resid, dirs, []

        def __enter__(self):
            for l, e in self.z_edits.items():
                add = e["add"].to(dev, dt) if e["add"].abs().sum() > 0 else None
                idx = torch.tensor(sorted(set(e["idx"])), dtype=torch.long, device=dev) if e["idx"] else None
                val = e["val"].to(dev, dt)[idx] if idx is not None else None

                def pre(module, a, add=add, idx=idx, val=val):
                    z = a[0]
                    if add is not None:
                        z = z + add
                    if idx is not None:
                        z = z.clone()
                        z[..., idx] = val
                    return (z,) + tuple(a[1:])
                self.handles.append(o_projs[l].register_forward_pre_hook(pre))
            for l, vec in self.resid:
                v = vec.to(dev, dt)

                def f(module, i, o, v=v):
                    if isinstance(o, tuple):
                        return (o[0] + v,) + tuple(o[1:])
                    return o + v
                self.handles.append(layers[l].register_forward_hook(f))
            for l, r in self.dirs:
                rr = r.to(dev, dt)

                def g(module, i, o, rr=rr):
                    h = o[0] if isinstance(o, tuple) else o
                    h = h - (h @ rr).unsqueeze(-1) * rr
                    return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
                self.handles.append(layers[l].register_forward_hook(g))
            return self

        def __exit__(self, *exc):
            for h in self.handles:
                h.remove()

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
    gen_root = Path("generations") / ("_smoke" if args.smoke else "") / model_name / "diffmean"
    out_base = gen_root / f"{q_tag}_t{args.max_new_tokens}"
    settings = {"k": n_q, "max_new_tokens": args.max_new_tokens, "dtype": args.dtype, "stats": res_cfg}
    if q_start:
        settings["q_range"] = [q_start, q_end]
    csv_path = art / f"head_exp_{model_name}{sfx}.csv"

    base_runs = [dict(name="none", group="0", pair=p, spec={}) for p in pairs] + \
                [dict(name="L24_a1_raw_all", group="0", pair=p, spec=dict(resid=(STEER_LAYER, 1.0))) for p in pairs]
    jobs = base_runs + plan
    rows, t_gen = [], []
    log(f"{len(jobs)} прогонов (из них {len(base_runs)} базовых — обычно из кэша)")
    for done, job in enumerate(jobs, 1):
        s, t = job["pair"]
        name, qs = job["name"], questions[s]
        path = out_base / name / f"{s}_to_{t}.json"
        cached, info = False, {}
        if path.exists() and not args.overwrite:
            data = read_json(path)
            if data.get("settings") == settings and len(data["results"]) == len(qs):
                outs, cached = [r["output"] for r in data["results"]], True
                info = (data.get("steering") or {}).get("info", {})
        if not cached:
            t0 = time.time()
            try:
                z_edits, resid, dirs, info = build(job["spec"], s, t)
                with Interventions(z_edits, resid, dirs):
                    outs = generate(qs)
            except Exception as e:                       # один упавший прогон не должен остановить ночь
                log(f"[{done}/{len(jobs)}] {name} {s}→{t}: ОШИБКА {e!r} — пропускаю")
                if dev == "mps":
                    torch.mps.empty_cache()
                continue
            t_gen.append(time.time() - t0)
            write_json(path, {
                "source_language": s, "target_language": t, "model": MODEL,
                "method": f"steer:{name}", "track": "dev", "settings": settings,
                "steering": {"vector": "heads" if job["group"] != "0" else ("diff" if name != "none" else "none"),
                             "group": job["group"], "spec": {k: (list(v) if isinstance(v, tuple) else v)
                                                             for k, v in job["spec"].items()},
                             "neighbors": neighbors.get(t), "info": info},
                "results": [{"question_idx": q_start + j, "input": q, "output": o, "original_prompt": q}
                            for j, (q, o) in enumerate(zip(qs, outs))],
            })
            if dev == "mps":
                torch.mps.empty_cache()
        m = text_metrics(outs, t, lang_of, token_ids, list(range(q_start, q_start + len(outs))))
        m["xscript"] = float(np.mean([foreign_script(o, t) for o in outs]))
        row = {"run": name, "group": job["group"], "src": s, "tgt": t, "pair": f"{s}→{t}", "q_range": f"{q_start}-{q_end}",
               "max_new_tokens": args.max_new_tokens, "cached": cached, **m,
               "scale_factor": info.get("scale_factor"), "raw_norm_ratio": info.get("raw_norm_ratio")}
        rows.append(row)
        append_csv(csv_path, row)
        left = len(jobs) - done
        eta = f", осталось ≤ ~{np.mean(t_gen) * left / 60:.0f} мин" if t_gen and left else ""
        how = "кэш" if cached else f"{t_gen[-1]:.0f} с"
        extra = f" | масштаб ×{info['scale_factor']}" if info.get("scale_factor") is not None else ""
        log(f"[{done}/{len(jobs)}] {name:>22} {s}→{t}: LFS {m['LFS']:.2f} (хвост {m['LFS_tail']:.2f}) | "
            f"rep4 {m['rep4']:.2f} | чужая письм. {m['xscript']:.2f} | не цель: {m['other']}{extra} | {how}{eta}")

    if not rows:
        sys.exit("нет ни одного успешного прогона")
    df = pd.DataFrame(rows)
    report = summarize(df)
    xs = df.pivot_table(index="pair", columns="run", values="xscript", aggfunc="first")
    xs = xs[[c for c in dict.fromkeys(df["run"]) if c in xs.columns]]
    xs.loc["mean"] = xs.mean()
    xs_md = "\n".join(["### Доля ответов с чужой письменностью (≥ 3 буквы; латиница не считается)", "",
                       "| pair | " + " | ".join(xs.columns) + " |", "|---" * (len(xs.columns) + 1) + "|",
                       *[f"| {i} | " + " | ".join("—" if pd.isna(v) else f"{v:.2f}" for v in r) + " |"
                         for i, r in xs.iterrows()], ""])
    stamp = time.strftime("%Y%m%d-%H%M")
    md_path = art / f"head_exp_{stamp}{sfx}.md"
    md_path.write_text(f"# Head experiments · {model_name}\n\nquestions {q_start}–{q_end - 1}, {args.max_new_tokens} tokens, "
                       f"head layers {args.head_layers}, groups {''.join(sorted(groups))}\n\n"
                       + report + "\n" + xs_md, encoding="utf-8")
    print("\n" + report + "\n" + xs_md)
    log(f"готово. сводка: {md_path} | CSV: {csv_path} | генерации: {out_base}")
    if args.smoke:
        log("SMOKE OK — можно запускать ночной прогон")


if __name__ == "__main__":
    main()
