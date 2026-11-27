#!/usr/bin/env python3
"""Paper-default steering for Steering Tracks 2, 3 and bonus (refusal); any HF causal LM with model.model.layers.

Language steering (DiffMean): v_l = alpha * (mu_t - mu_s), mu = mean output of decoder layer l over
200 FLORES+ sentences of a language; added to every position (as in Track 1).
Optional contrast (our Track 1 recipe): + beta * (mu_t - mean(mu_n)) for neighbours n of the target.
Refusal (Arditi et al. 2024, difference in means): r_l = mean(harmful) - mean(harmless) of the
layer-l output at the last prompt token (chat template + generation prompt), English prompts;
added with alpha_r at layer l_r (all positions). Bonus configurations combine both.

Vocabulary direction (sweep3): token sets read from FLORES frequencies - tokens typical of the target
language (A) vs. tokens typical of the languages it is confused with (B, e.g. English for ja, Danish for no).
w = g * (mean W_U[A] - mean W_U[B])  (W_U = output embedding, g = final-norm weight);
delta_h = Delta * r * w / (|w|^2 * logit_scale), r = typical RMS of the last layer's output for the target,
so that at the last layer the mean logit gap A - B grows by about Delta. Added at one late layer, all positions.
  {"name": "ja_voc2", "targets": ["ja"], "layers": [16], "alpha": 1,
   "vocab": {"against": {"ja": ["en"]}, "delta": 2, "top": 300, "layer": "last"}}     # or "frac": 0.75

Configs: JSON list of
  {"name": "L16_a1", "layers": [16], "alpha": 1}
  {"name": "rec_ru", "out": "t1recipe", "targets": ["ru"], "layers": [20], "alpha": 1,
   "beta": 0.5, "neighbors": {"ru": ["bg", "uk"]}}
  {"name": "ref_a1", "layers": [20], "alpha": 1, "refusal": {"frac": 0.4, "alpha": 1}}   # or "layer": 12
Output: <out-root>/<out or name>/<src>_to_<tgt>.json in the official run_baseline.py format.

python steer_night.py --model meta-llama/Llama-3.1-8B-Instruct --dtype bfloat16 --track t2 \
    --configs night/llama_t2.json --only L16_a1 --out-root /abs/path --stats-path $TMPDIR/stats.pt
"""
import argparse
import json
import math
import sys
from collections import Counter
import time
from pathlib import Path

N_SENT, MAXLEN, MEAN_BS, SKIP_FIRST = 200, 96, 8, True
REF_BS = 16
EXTRA_FLORES = {"bg": "bul_Cyrl", "uk": "ukr_Cyrl", "gl": "glg_Latn", "ca": "cat_Latn"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="CohereLabs/tiny-aya-global")
    ap.add_argument("--configs", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=None, help="keep configs whose out-name (or name) is listed")
    ap.add_argument("--track", required=True, choices=["t1", "t2", "t3", "bonus"])
    ap.add_argument("--pairs", nargs="*", default=None, help="src:tgt (default: all pairs of the track; t3 = ja+ru+de)")
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--stats-path", type=Path, default=None, help="cache of language means (default: repo/artifacts)")
    ap.add_argument("--refusal-dir", type=Path, default=Path("data/refusal"), help="harmful.txt / harmless.txt")
    ap.add_argument("--n-refusal", type=int, default=128, help="prompts per side for the refusal direction")
    ap.add_argument("--num-questions", type=int, default=0, help="first N questions; 0 = all")
    ap.add_argument("--questions-dir", type=Path, default=Path("data/validation"))
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=140)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent
    sys.path.insert(0, str(repo))
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from steering import languages as L
    from steering.io_utils import load_questions, read_lines, write_json

    def rel(p):
        return p if p.is_absolute() else repo / p

    configs = {c["name"]: c for c in json.loads(rel(args.configs).read_text(encoding="utf-8"))}
    outname = {n: c.get("out", n) for n, c in configs.items()}
    if args.only:
        configs = {n: c for n, c in configs.items() if outname[n] in args.only or n in args.only}
        if not configs:
            sys.exit(f"--only {args.only}: no matching configs")
    if args.pairs:
        pairs = [tuple(p.split(":")) for p in args.pairs]
    elif args.track == "t3":
        pairs = [p for tgt in L.T3_TARGETS for p in L.pairs("t3", tgt)]
    else:
        pairs = L.pairs(args.track)
    out_root = rel(args.out_root)

    def wanted(n, s, t):
        c = configs[n]
        return t in c.get("targets", [t]) and f"{s}_to_{t}" in c.get("pairs", [f"{s}_to_{t}"])
    todo = [(n, s, t) for n in configs for s, t in pairs
            if wanted(n, s, t) and not (out_root / outname[n] / f"{s}_to_{t}.json").exists()]
    print(f"torch {torch.__version__} | transformers {transformers.__version__} | {args.model} | track {args.track} | "
          f"configs {sorted(configs)} | {len(pairs)} pairs | to generate: {len(todo)} files", flush=True)
    if not todo:
        print("everything already generated")
        return 0

    def neigh(c, s, t):
        return [n for n in c.get("neighbors", {}).get(t, []) if n != s]

    need = sorted({x for _, s, t in todo for x in (s, t)} | {n for c, s, t in todo for n in neigh(configs[c], s, t)})
    vneed = {a for n, s, t in todo for a in configs[n].get("vocab", {}).get("against", {}).get(t, [])}
    missing = [c for c in sorted(set(need) | vneed) if not (repo / "data" / "train" / f"{c}.txt").exists()]
    if missing:
        sys.exit(f"missing FLORES sentences data/train/<lang>.txt for {missing} - run prep_night.sh on a login node")
    if any("refusal" in c for c in configs.values()):
        for f in ("harmful.txt", "harmless.txt"):
            if not (rel(args.refusal_dir) / f).exists():
                sys.exit(f"missing {rel(args.refusal_dir) / f} - run prep_night.sh on a login node")

    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dt = getattr(torch, args.dtype)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dt).to(dev).eval()
    layers = model.model.layers
    n_layers, d = len(layers), model.config.hidden_size
    print(f"model loaded in {time.time() - t0:.0f} s | {n_layers} layers, d = {d}", flush=True)

    # --- language means (cache compatible with steer_multi.py)
    model_name = args.model.split("/")[-1]
    stats_path = args.stats_path or repo / "artifacts" / f"diffmean_stats_{model_name}_{dev}_{args.dtype}.pt"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = {"model": args.model, "n_sent": N_SENT, "maxlen": MAXLEN, "skip_first": SKIP_FIRST,
           "batch": MEAN_BS, "site": "decoder_layer_output", "dtype": args.dtype}
    stats = torch.load(stats_path) if stats_path.exists() else None
    if not stats or stats.get("config") != cfg:
        stats = {"config": cfg, "langs": {}}

    def out_tensor(output):
        return output[0] if isinstance(output, tuple) else output

    @torch.no_grad()
    def collect(lang):
        lines = read_lines(repo / "data" / "train" / f"{lang}.txt", N_SENT)
        tot = torch.zeros(n_layers, d, device=dev)
        st = {}

        def hook(i):
            def f(module, inputs, output):
                h = out_tensor(output).float()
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

    # --- refusal direction (Arditi et al.): last prompt token, harmful minus harmless
    @torch.no_grad()
    def last_token_means(prompts):
        tot = torch.zeros(n_layers, d, device=dev)

        def hook(i):
            def f(module, inputs, output):
                tot[i] += out_tensor(output)[:, -1, :].float().sum(0)
            return f

        hs = [layer.register_forward_hook(hook(i)) for i, layer in enumerate(layers)]
        try:
            for i in range(0, len(prompts), REF_BS):
                enc = tok.apply_chat_template([[{"role": "user", "content": p}] for p in prompts[i:i + REF_BS]],
                                              add_generation_prompt=True, padding=True, return_tensors="pt",
                                              return_dict=True)
                ids, am = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
                pos = (am.long().cumsum(-1) - 1).clamp(min=0)
                model.model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=False)
        finally:
            for h in hs:
                h.remove()
        return (tot / len(prompts)).cpu()

    R = None
    if any("refusal" in c for c in configs.values()):
        harm = read_lines(rel(args.refusal_dir) / "harmful.txt", args.n_refusal)
        harmless = read_lines(rel(args.refusal_dir) / "harmless.txt", args.n_refusal)
        R = last_token_means(harm) - last_token_means(harmless)
        print(f"refusal direction from {len(harm)} harmful / {len(harmless)} harmless prompts; |r_l| = "
              + ", ".join(f"L{l}:{float(R[l].norm()):.1f}" for l in range(0, n_layers, 4)), flush=True)

    # --- vocabulary directions
    special = set(tok.all_special_ids)
    WU = model.get_output_embeddings().weight
    norm_w = getattr(model.model.norm, "weight", None)
    g = norm_w.float() if norm_w is not None else torch.ones(d, device=dev)
    logit_scale = float(getattr(model.config, "logit_scale", None) or 1.0)
    FREQ, VOC, RMS = {}, {}, {}

    def freq(lang):
        if lang not in FREQ:
            lines = read_lines(repo / "data" / "train" / f"{lang}.txt")
            cnt = Counter()
            for i in range(0, len(lines), 256):
                for ids in tok(lines[i:i + 256], add_special_tokens=False)["input_ids"]:
                    cnt.update(ids)
            FREQ[lang] = (cnt, sum(cnt.values()))
        return FREQ[lang]

    def is_word(t):
        return t not in special and any(ch.isalpha() for ch in tok.decode([t]))

    def distinctive(a, against, k, min_count=5):
        ca, na = freq(a)
        cb, nb = Counter(), 0
        for b in against:
            c, n = freq(b)
            cb.update(c)
            nb += n

        def lr(t, c1, n1, c2, n2):
            return math.log((c1[t] / n1 + 1e-7) / (c2[t] / n2 + 1e-7))
        A = sorted((t for t in ca if ca[t] >= min_count and is_word(t)), key=lambda t: -lr(t, ca, na, cb, nb))[:k]
        B = sorted((t for t in cb if cb[t] >= min_count and is_word(t)), key=lambda t: -lr(t, cb, nb, ca, na))[:k]
        return A, B

    @torch.no_grad()
    def last_rms(lang):
        if lang not in RMS:
            lines = read_lines(repo / "data" / "train" / f"{lang}.txt", 64)
            st, tot, n = {}, 0.0, 0

            def f(module, inputs, output):
                st["rms"] = out_tensor(output).float().pow(2).mean(-1).sqrt()
            hd = layers[-1].register_forward_hook(f)
            try:
                for i in range(0, len(lines), MEAN_BS):
                    enc = tok(lines[i:i + MEAN_BS], return_tensors="pt", truncation=True, max_length=MAXLEN, padding=True)
                    ids, am = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
                    pos = (am.long().cumsum(-1) - 1).clamp(min=0)
                    model.model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=False)
                    m = am.bool()
                    m[torch.arange(m.size(0), device=dev), am.float().argmax(dim=1)] = False   # skip the first token
                    tot += float((st["rms"] * m).sum())
                    n += int(m.sum())
            finally:
                hd.remove()
            RMS[lang] = tot / n
        return RMS[lang]

    def vocab_vec(t, against, k, delta):
        key = (t, tuple(against), k)
        if key not in VOC:
            A, B = distinctive(t, against, k)
            w = g * (WU[A].float().mean(0) - WU[B].float().mean(0))
            r = last_rms(t)
            VOC[key] = (w.cpu(), r)
            print(f"  vocab {t} vs {against}: |A| = {len(A)}, |B| = {len(B)}, rms = {r:.2f}, logit_scale = {logit_scale}\n"
                  f"    A e.g. {[tok.decode([x]) for x in A[:12]]}\n    B e.g. {[tok.decode([x]) for x in B[:12]]}", flush=True)
        w, r = VOC[key]
        return delta * r * w / (w.norm() ** 2 * logit_scale)

    def vocab_layer(c):
        v = c["vocab"]
        if "frac" in v:
            return int(round(v["frac"] * (n_layers - 1)))
        return n_layers - 1 if v.get("layer", "last") == "last" else int(v["layer"])

    def ref_layer(c):
        r = c["refusal"]
        return int(r["layer"]) if "layer" in r else int(round(r["frac"] * n_layers))

    def vectors(name, s, t):
        """{layer: vector} for one configuration and pair."""
        c = configs[name]
        out = {}
        for l in c.get("layers", []):
            base = mu(t, l) - mu(s, l)
            v = base
            ns = neigh(c, s, t)
            if c.get("beta") and ns:
                v = v + c["beta"] * (mu(t, l) - torch.stack([mu(n, l) for n in ns]).mean(0))
                if c.get("norm_match"):
                    v = v * (base.norm() / v.norm())
            out[l] = c.get("alpha", 1.0) * v
        if "refusal" in c:
            lr = ref_layer(c)
            out[lr] = out.get(lr, torch.zeros(d)) + c["refusal"].get("alpha", 1.0) * R[lr]
        if "vocab" in c:
            against = c["vocab"]["against"].get(t, [])
            if against:
                lv = vocab_layer(c)
                out[lv] = out.get(lv, torch.zeros(d)) + vocab_vec(t, against, c["vocab"].get("top", 300),
                                                                    c["vocab"]["delta"])
        return out

    for name in configs:
        s, t = next(((s, t) for n, s, t in todo if n == name), pairs[0])
        vs = vectors(name, s, t)
        extra = f" (refusal at L{ref_layer(configs[name])})" if "refusal" in configs[name] else ""
        print(f"  {name}: {s}->{t} " + ", ".join(f"L{l} |v| = {float(v.norm()):.1f}" for l, v in vs.items()) + extra,
              flush=True)

    used = sorted({l for c in configs.values() for l in c.get("layers", [])}
                  | {ref_layer(c) for c in configs.values() if "refusal" in c}
                  | {vocab_layer(c) for c in configs.values() if "vocab" in c})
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
    questions = load_questions(rel(args.questions_dir), srcs, args.num_questions or None)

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
            for n, s, t in jobs:
                c = configs[n]
                st = {k: v for k, v in c.items()}
                if "refusal" in c:
                    st["refusal_layer"] = ref_layer(c)
                if "vocab" in c:
                    st["vocab_layer"] = vocab_layer(c)
                write_json(out_root / outname[n] / f"{s}_to_{t}.json", {
                    "source_language": s, "target_language": t, "model": args.model,
                    "method": f"steer:{outname[n]}", "track": args.track,
                    "steering": {**st, "neighbors_used": neigh(c, s, t)},
                    "settings": {"max_new_tokens": args.max_new_tokens, "dtype": args.dtype, "means": cfg,
                                 "batch_size": args.batch_size, "n_refusal": args.n_refusal},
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
