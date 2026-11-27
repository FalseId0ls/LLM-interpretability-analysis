#!/usr/bin/env python3
"""DiffMean and contrastive DiffMean steering on tiny-aya-global for Steering track 1 (CUDA, HF transformers).

Same recipe as run_steer_exp.py on the Mac:
  means        mu_lang[l] = mean decoder-layer-l output over the first 200 FLORES lines of data/train/<lang>.txt,
               max 96 tokens, first (BOS) token skipped
  diff         v = alpha * (mu_t - mu_s)
  contrastive  v = alpha * ((mu_t - mu_s) + beta * (mu_t - mu_N)),  mu_N = mean of the target's neighbours
               (languages the model confuses with the target, e.g. ru: bg, uk; es: gl, ca, en)
  v is added to the output of decoder layer --layer at every position.
  prompt: the bare question in the chat template, no instruction; greedy decoding, --max-new-tokens.

Rows of one batch may belong to different pairs and settings: every row gets its own vector, so all
targets and all betas of one source language are generated together. Output (official run_baseline.py format):
  generations/<model>/diffmean90/[q<a>-<b>/]<run>/<src>_to_<tgt>.json
  run = L24_a1 (diff) or L24_a1_con-b0.5 (contrastive); the q<a>-<b> level only when not all 70 questions.
Finished pair files are skipped on restart. Neighbour languages missing from data/train are downloaded
from FLORES+ (dev + devtest).

python steer_diffmean.py                                                   # diff, all 90 pairs, 70 questions
python steer_diffmean.py --vector contrastive --betas 0.5 1 2 --pairs hi:ru en:de --q-start 0 --q-end 30
"""
import argparse
import sys
import time
from pathlib import Path

N_SENT, MAXLEN, MEAN_BS, SKIP_FIRST = 200, 96, 8, True       # = run_steer_exp.py
DEFAULT_NEIGHBORS = ["ru=bg,uk", "es=gl,ca,en", "fr=en", "de=en", "hi=ne,mr", "ar=fa", "zh=ja,en", "ja=zh,en"]
EXTRA_FLORES = {"bg": "bul_Cyrl", "uk": "ukr_Cyrl", "gl": "glg_Latn", "ca": "cat_Latn", "pt": "por_Latn",
                "ne": "npi_Deva", "mr": "mar_Deva", "fa": "pes_Arab", "nl": "nld_Latn", "it": "ita_Latn"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="CohereLabs/tiny-aya-global")
    ap.add_argument("--pairs", nargs="+", default=None, help="src:tgt (default: all 90 track-1 pairs)")
    ap.add_argument("--vector", choices=["diff", "contrastive"], default="diff")
    ap.add_argument("--betas", nargs="+", type=float, default=[1.0], help="contrastive only")
    ap.add_argument("--neighbors", nargs="+", default=DEFAULT_NEIGHBORS, help="target=n1,n2 (contrastive only)")
    ap.add_argument("--layer", type=int, default=24)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--q-start", type=int, default=0)
    ap.add_argument("--q-end", type=int, default=70)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=140)
    ap.add_argument("--dtype", default="float16", help="float16 = the Mac runs; bfloat16 also works on L4/A100")
    ap.add_argument("--with-none", action="store_true", help="also generate without steering (run 'none')")
    ap.add_argument("--out-root", type=Path, default=None)
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent
    sys.path.insert(0, str(repo))
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from steering import languages as L
    from steering.io_utils import load_questions, read_lines, write_json, write_lines

    if not 0 <= args.q_start < args.q_end <= 70:
        sys.exit("need 0 <= q-start < q-end <= 70")
    if args.pairs:
        pairs = [tuple(p.split(":")) for p in args.pairs]
    else:
        pairs = [(s, t) for s in L.HIGH for t in L.HIGH if s != t]
    for s, t in pairs:
        if s == t or s not in L.REGISTRY or t not in L.REGISTRY:
            sys.exit(f"bad pair {s}:{t}")
    neighbors = {}
    for it in args.neighbors:
        t, ns = it.split("=")
        neighbors[t] = [n for n in ns.split(",") if n]

    model_name = args.model.split("/")[-1]
    out_root = args.out_root or repo / "generations" / model_name / "diffmean90"
    if (args.q_start, args.q_end) != (0, 70):
        out_root = out_root / f"q{args.q_start}-{args.q_end}"
    base = f"L{args.layer}_a{args.alpha:g}"
    runs = {base: ("diff", None)} if args.vector == "diff" else {f"{base}_con-b{b:g}": ("contrastive", b) for b in args.betas}
    if args.with_none:
        runs["none"] = ("none", None)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = getattr(torch, args.dtype)
    print(f"torch {torch.__version__} | transformers {transformers.__version__} | {dev} {args.dtype} | "
          f"{len(pairs)} pairs | questions {args.q_start}-{args.q_end - 1} | runs {list(runs)}", flush=True)

    # --- what is still missing
    def path_of(r, s, t):
        return out_root / r / f"{s}_to_{t}.json"

    todo = []
    for r, (kind, _) in runs.items():
        for s, t in pairs:
            if kind == "contrastive" and not neighbors.get(t):
                print(f"  {s}->{t}: no neighbours for '{t}', skipped in {r}")
                continue
            if not path_of(r, s, t).exists():
                todo.append((r, s, t))
    if not todo:
        print("everything already generated")
        return 0
    print(f"to generate: {len(todo)} pair files", flush=True)

    # --- FLORES+ for neighbour languages that are not in data/train yet
    need = sorted({c for _, s, t in todo for c in (s, t)} |
                  {n for r, _, t in todo if runs[r][0] == "contrastive" for n in neighbors[t]})
    for c in need:
        path = repo / "data" / "train" / f"{c}.txt"
        if path.exists():
            continue
        config = EXTRA_FLORES.get(c) or (L.flores_config(c, "flores_plus") if c in L.REGISTRY else None)
        if config is None:
            sys.exit(f"no FLORES+ code for '{c}': add it to EXTRA_FLORES")
        from datasets import load_dataset
        sents = []
        for split in ("dev", "devtest"):
            ds = load_dataset("openlanguagedata/flores_plus", config, split=split)
            col = "text" if "text" in ds.column_names else ds.column_names[-1]
            sents += [x for x in ds[col] if x and x.strip()]
        write_lines(path, sents)
        print(f"  FLORES+ {config} -> {path.name}: {len(sents)} sentences", flush=True)

    # --- model
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dt).to(dev).eval()
    layers = model.model.layers
    n_layers, d = len(layers), model.config.hidden_size
    if not 0 <= args.layer < n_layers:
        sys.exit(f"layer outside 0..{n_layers - 1}")
    print(f"model loaded in {time.time() - t0:.0f} s: {n_layers} layers, d = {d}", flush=True)

    # --- language means (cache shared between runs)
    stats_path = repo / "artifacts" / f"diffmean_stats_{model_name}_{dev}_{args.dtype}.pt"
    stats_path.parent.mkdir(exist_ok=True)
    cfg = {"model": args.model, "n_sent": N_SENT, "maxlen": MAXLEN, "skip_first": SKIP_FIRST,
           "batch": MEAN_BS, "site": "decoder_layer_output", "dtype": args.dtype}
    stats = torch.load(stats_path) if stats_path.exists() else None
    if not stats or stats.get("config") != cfg:
        stats = {"config": cfg, "langs": {}}

    @torch.no_grad()
    def collect(lang):
        lines = read_lines(repo / "data" / "train" / f"{lang}.txt", N_SENT)
        tot = torch.zeros(n_layers, d, device=dev)
        state = {}

        def hook(i):
            def f(module, inputs, output):
                h = (output[0] if isinstance(output, tuple) else output).float()
                tot[i] += torch.where(state["mask"], h, torch.zeros((), device=h.device)).sum(dim=(0, 1))
            return f

        handles = [layer.register_forward_hook(hook(i)) for i, layer in enumerate(layers)]
        n = 0
        try:
            for i in range(0, len(lines), MEAN_BS):
                enc = tok(lines[i:i + MEAN_BS], return_tensors="pt", truncation=True, max_length=MAXLEN, padding=True)
                ids, am = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
                pos = (am.long().cumsum(-1) - 1).clamp(min=0)
                mask = am.bool()
                if SKIP_FIRST:
                    first = am.float().argmax(dim=1)
                    mask[torch.arange(mask.size(0), device=dev), first] = False
                state["mask"] = mask.unsqueeze(-1)
                model.model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=False)
                n += int(mask.sum())
        finally:
            for h in handles:
                h.remove()
        mean = (tot / n).cpu()
        if not torch.isfinite(mean).all():
            raise RuntimeError(f"{lang}: NaN/inf in means")
        return {"mean": mean, "tokens": n, "n_sent": len(lines)}

    for c in [c for c in need if c not in stats["langs"]]:
        t1 = time.time()
        stats["langs"][c] = collect(c)
        torch.save(stats, stats_path)
        print(f"  mean {c}: {stats['langs'][c]['tokens']} tokens, {time.time() - t1:.0f} s", flush=True)

    def mu(c):
        return stats["langs"][c]["mean"][args.layer]

    def vec(r, s, t):
        kind, beta = runs[r]
        if kind == "none":
            return torch.zeros(d)
        v = mu(t) - mu(s)
        if kind == "contrastive":
            v = v + beta * (mu(t) - torch.stack([mu(n) for n in neighbors[t]]).mean(0))
        return args.alpha * v

    shown = set()
    for r, s, t in todo:
        if runs[r][0] == "contrastive" and t not in shown:
            shown.add(t)
            dv, cv = mu(t) - mu(s), mu(t) - torch.stack([mu(n) for n in neighbors[t]]).mean(0)
            cos = float(torch.nn.functional.cosine_similarity(dv, cv, dim=0))
            print(f"  {s}->{t} | neighbours {','.join(neighbors[t])}: |mu_t-mu_N|/|mu_t-mu_s| = "
                  f"{float(cv.norm() / dv.norm()):.2f}, cos = {cos:.2f}", flush=True)

    # --- steering hook with a per-row vector
    state = {"v": None}

    def steer(module, inputs, output):
        if state["v"] is None:
            return output
        if isinstance(output, tuple):
            return (output[0] + state["v"],) + tuple(output[1:])
        return output + state["v"]

    handle = layers[args.layer].register_forward_hook(steer)

    srcs = sorted({s for _, s, _ in todo})
    questions = {s: q[args.q_start:args.q_end]
                 for s, q in load_questions(repo / "data" / "validation", srcs, args.q_end).items()}
    nq = args.q_end - args.q_start
    short = {s: len(q) for s, q in questions.items() if len(q) != nq}
    if short:
        sys.exit(f"fewer questions than needed: {short}")

    @torch.no_grad()
    def generate(prompts, vecs):
        enc = tok.apply_chat_template([[{"role": "user", "content": p}] for p in prompts],
                                      add_generation_prompt=True, padding=True,
                                      return_tensors="pt", return_dict=True)
        ids, am = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
        state["v"] = torch.stack(vecs).to(dev, dt).unsqueeze(1)          # (B, 1, d)
        try:
            gen = model.generate(input_ids=ids, attention_mask=am, do_sample=False,
                                 max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id)
        finally:
            state["v"] = None
        n = ids.shape[1]
        return [tok.decode(g[n:], skip_special_tokens=True).strip() for g in gen]

    t_all = time.time()
    try:
        for src in srcs:
            jobs = [(r, s, t) for r, s, t in todo if s == src]
            qs = questions[src]
            rows, seen_none = [], False       # (run, target, j); 'none' is the same text for every target
            for r, s, t in jobs:
                if r == "none":
                    if seen_none:
                        continue
                    seen_none = True
                rows += [(r, t, j) for j in range(nq)]
            lens = [len(tok(qs[j])["input_ids"]) for _, _, j in rows]
            order = sorted(range(len(rows)), key=lambda i: lens[i])      # less padding per batch
            outs = {}
            t1 = time.time()
            for b in range(0, len(order), args.batch_size):
                idx = order[b:b + args.batch_size]
                res = generate([qs[rows[i][2]] for i in idx], [vec(rows[i][0], src, rows[i][1]) for i in idx])
                for i, o in zip(idx, res):
                    outs[rows[i]] = o
            none_out = {j: o for (r, _, j), o in outs.items() if r == "none"}
            for r, s, t in jobs:
                kind, beta = runs[r]
                texts = [none_out[j] if r == "none" else outs[(r, t, j)] for j in range(nq)]
                write_json(path_of(r, s, t), {
                    "source_language": s, "target_language": t, "model": args.model,
                    "method": "none" if r == "none" else f"steer:{r}", "track": "t1",
                    "steering": None if r == "none" else {
                        "vector": kind, "layer": args.layer, "alpha": args.alpha, "beta": beta,
                        "neighbors": neighbors.get(t) if kind == "contrastive" else None,
                        "site": "decoder_layer_output", "positions": "all"},
                    "settings": {"max_new_tokens": args.max_new_tokens, "dtype": args.dtype, "means": cfg,
                                 "batch_size": args.batch_size, "q_range": [args.q_start, args.q_end]},
                    "results": [{"question_idx": args.q_start + j, "input": qs[j], "output": texts[j],
                                 "original_prompt": qs[j]} for j in range(nq)],
                })
            print(f"[{src}] {len(rows)} answers -> {len(jobs)} files, {time.time() - t1:.0f} s "
                  f"(total {(time.time() - t_all) / 60:.1f} min)", flush=True)
    finally:
        handle.remove()
    print(f"done -> {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
