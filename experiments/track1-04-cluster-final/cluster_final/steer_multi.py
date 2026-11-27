#!/usr/bin/env python3
"""Several steering configurations in one generation pass (tiny-aya-global, CUDA, HF transformers).

Every configuration is a dict in a JSON list (--configs file):
  {"name": "L24_a1.25", "layers": [24], "alpha": 1.25}                          plain DiffMean
  {"name": "L22+L26_a0.6", "layers": [22, 26], "alpha": 0.6}                     the same vector rule on two layers
  optional "targets": ["es"] restricts a configuration to some target languages,
  optional "pairs": ["ar_to_ja", ...] to some pairs
Runs on CUDA, Apple MPS (Mac) or CPU.
  {"name": "con-norm_b1", "layers": [24], "alpha": 1, "beta": 1,
   "neighbors": {"fr": ["en"], "es": ["gl", "ca", "en"]}, "norm_match": true}   contrastive, rescaled to |mu_t - mu_s|
For each layer l of a configuration and a pair s -> t:
  v_l = mu_t - mu_s (+ beta * (mu_t - mean(mu_n for n in neighbors[t] if n != s)))
  if norm_match: v_l *= |mu_t - mu_s| / |v_l|
  v_l *= alpha, added to the output of decoder layer l at every position.
A target without neighbours in a contrastive configuration gets the plain DiffMean vector.
Means, prompt and decoding are the same as in steer_diffmean.py / run_steer_exp.py.
Rows of all configurations and targets of one source language are generated together, each with its own vectors.

python steer_multi.py --configs configs_es_fr.json --pairs ar:es de:es ... --out-root generations/tiny-aya-global/steer_es_fr
-> <out-root>/<name>/<src>_to_<tgt>.json (all 70 questions, official run_baseline.py format)
"""
import argparse
import json
import sys
import time
from pathlib import Path

N_SENT, MAXLEN, MEAN_BS, SKIP_FIRST = 200, 96, 8, True
EXTRA_FLORES = {"bg": "bul_Cyrl", "uk": "ukr_Cyrl", "gl": "glg_Latn", "ca": "cat_Latn", "pt": "por_Latn",
                "ne": "npi_Deva", "mr": "mar_Deva", "fa": "pes_Arab", "nl": "nld_Latn", "it": "ita_Latn"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="CohereLabs/tiny-aya-global")
    ap.add_argument("--configs", type=Path, required=True)
    ap.add_argument("--pairs", nargs="+", required=True, help="src:tgt")
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--num-questions", type=int, default=70, help="first N questions; 0 = all lines in the file")
    ap.add_argument("--questions-dir", type=Path, default=Path("data/validation"),
                    help="folder with <lang>.txt questions (relative to the repo); e.g. data/test for the test set")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=140)
    ap.add_argument("--dtype", default="float16")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent
    sys.path.insert(0, str(repo))
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from steering import languages as L
    from steering.io_utils import load_questions, read_lines, write_json, write_lines

    configs = {c["name"]: c for c in json.loads(args.configs.read_text(encoding="utf-8"))}
    pairs = [tuple(p.split(":")) for p in args.pairs]
    out_root = args.out_root if args.out_root.is_absolute() else repo / args.out_root
    def wanted(n, s, t):
        c = configs[n]
        return t in c.get("targets", [t]) and f"{s}_to_{t}" in c.get("pairs", [f"{s}_to_{t}"])
    todo = [(n, s, t) for n in configs for s, t in pairs
            if wanted(n, s, t) and not (out_root / n / f"{s}_to_{t}.json").exists()]
    print(f"torch {torch.__version__} | transformers {transformers.__version__} | {len(configs)} configs x "
          f"{len(pairs)} pairs | to generate: {len(todo)} files", flush=True)
    if not todo:
        print("everything already generated")
        return 0

    def neigh(c, s, t):
        return [n for n in c.get("neighbors", {}).get(t, []) if n != s]

    need = sorted({x for _, s, t in todo for x in (s, t)} | {n for c, s, t in todo for n in neigh(configs[c], s, t)})
    for c in need:
        path = repo / "data" / "train" / f"{c}.txt"
        if path.exists():
            continue
        config = EXTRA_FLORES.get(c) or (L.flores_config(c, "flores_plus") if c in L.REGISTRY else None)
        if config is None:
            sys.exit(f"no FLORES+ code for '{c}'")
        from datasets import load_dataset
        sents = []
        for split in ("dev", "devtest"):
            ds = load_dataset("openlanguagedata/flores_plus", config, split=split)
            col = "text" if "text" in ds.column_names else ds.column_names[-1]
            sents += [x for x in ds[col] if x and x.strip()]
        write_lines(path, sents)
        print(f"  FLORES+ {config}: {len(sents)} sentences", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dt = getattr(torch, args.dtype)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dt).to(dev).eval()
    layers = model.model.layers
    n_layers, d = len(layers), model.config.hidden_size
    print(f"model loaded in {time.time() - t0:.0f} s", flush=True)

    # --- means: same cache as steer_diffmean.py
    model_name = args.model.split("/")[-1]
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
        st = {}

        def hook(i):
            def f(module, inputs, output):
                h = (output[0] if isinstance(output, tuple) else output).float()
                tot[i] += torch.where(st["mask"], h, torch.zeros((), device=h.device)).sum(dim=(0, 1))
            return f

        hs = [layer.register_forward_hook(hook(i)) for i, layer in enumerate(layers)]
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
                st["mask"] = mask.unsqueeze(-1)
                model.model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=False)
                n += int(mask.sum())
        finally:
            for h in hs:
                h.remove()
        return {"mean": (tot / n).cpu(), "tokens": n, "n_sent": len(lines)}

    for c in [c for c in need if c not in stats["langs"]]:
        stats["langs"][c] = collect(c)
        torch.save(stats, stats_path)
        print(f"  mean {c}: {stats['langs'][c]['tokens']} tokens", flush=True)

    def mu(c, l):
        return stats["langs"][c]["mean"][l]

    def vectors(name, s, t):
        """{layer: vector} for one configuration and pair."""
        c = configs[name]
        out = {}
        for l in c["layers"]:
            base = mu(t, l) - mu(s, l)
            v = base
            ns = neigh(c, s, t)
            if c.get("beta") and ns:
                v = v + c["beta"] * (mu(t, l) - torch.stack([mu(n, l) for n in ns]).mean(0))
                if c.get("norm_match"):
                    v = v * (base.norm() / v.norm())
            out[l] = c.get("alpha", 1.0) * v
        return out

    for name in configs:
        s, t = next(((s, t) for n, s, t in todo if n == name), pairs[0])
        vs = vectors(name, s, t)
        print(f"  {name}: {s}->{t} " + ", ".join(f"L{l} |v| = {float(v.norm()):.1f}" for l, v in vs.items()), flush=True)

    # --- one hook per used layer; each row carries its own vector (zeros where a config does not use the layer)
    used = sorted({l for c in configs.values() for l in c["layers"]})
    state = {"v": None}

    def make_hook(l):
        def f(module, inputs, output):
            v = state["v"]
            if v is None or l not in v:
                return output
            if isinstance(output, tuple):
                return (output[0] + v[l],) + tuple(output[1:])
            return output + v[l]
        return f

    handles = [layers[l].register_forward_hook(make_hook(l)) for l in used]

    srcs = sorted({s for _, s, _ in todo})
    qdir = args.questions_dir if args.questions_dir.is_absolute() else repo / args.questions_dir
    questions = load_questions(qdir, srcs, args.num_questions or None)

    @torch.no_grad()
    def generate(prompts, vecs):
        enc = tok.apply_chat_template([[{"role": "user", "content": p}] for p in prompts],
                                      add_generation_prompt=True, padding=True, return_tensors="pt", return_dict=True)
        ids, am = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
        state["v"] = {l: torch.stack([vv.get(l, torch.zeros(d)) for vv in vecs]).to(dev, dt).unsqueeze(1) for l in used}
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
            jobs = [(n, s, t) for n, s, t in todo if s == src]
            qs = questions[src]
            rows = [(n, t, j) for n, _, t in jobs for j in range(len(qs))]
            vec_cache = {(n, t): vectors(n, src, t) for n, _, t in jobs}
            lens = [len(tok(qs[j])["input_ids"]) for _, _, j in rows]
            order = sorted(range(len(rows)), key=lambda i: lens[i])
            outs, t1 = {}, time.time()
            for b in range(0, len(order), args.batch_size):
                idx = order[b:b + args.batch_size]
                res = generate([qs[rows[i][2]] for i in idx], [vec_cache[rows[i][:2]] for i in idx])
                for i, o in zip(idx, res):
                    outs[rows[i]] = o
                if dev == "mps":
                    torch.mps.empty_cache()
            for n, s, t in jobs:
                c = configs[n]
                write_json(out_root / n / f"{s}_to_{t}.json", {
                    "source_language": s, "target_language": t, "model": args.model,
                    "method": f"steer:{n}", "track": "t1", "steering": {**c, "neighbors_used": neigh(c, s, t)},
                    "settings": {"max_new_tokens": args.max_new_tokens, "dtype": args.dtype, "means": cfg,
                                 "batch_size": args.batch_size},
                    "results": [{"question_idx": j, "input": qs[j], "output": outs[(n, t, j)], "original_prompt": qs[j]}
                                for j in range(len(qs))],
                })
            print(f"[{src}] {len(rows)} answers -> {len(jobs)} files, {time.time() - t1:.0f} s "
                  f"(total {(time.time() - t_all) / 60:.1f} min)", flush=True)
    finally:
        for h in handles:
            h.remove()
    print(f"done -> {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
