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

Sweep 3 options (any config):
  "window": N                          steer the prompt and only the first N generated tokens
  "decay": {"steps": T, "floor": 0.3}  strength falls linearly from 1 to floor over the first T generated tokens
  "mode": "project"                    instead of adding v, set the coordinates of h along the axes
                                       (mu_t - mu_s) and (mu_t - mu_n) for neighbours n (orthonormalised) to those
                                       of mu_t:  h += alpha * sum_k (mu_t.u_k - h.u_k) u_k   (no overshoot)
  "extra": [{"against": "en", "frac": 0.8, "alpha": 0.5}]   also add alpha * (mu_t - mu_against) at that layer
  "layers": [12, 14, 16], "alpha": 0.4 spreads one DiffMean over several layers (already supported)

Sweep 4 options:
  "tail": 0.2                          after the window, keep this fraction of the strength (default 0)
  "trigger": {"against": {"mt": ["it", "en"]}, "boost": 16, "top": 300}
                                       re-steer at full strength for `boost` tokens whenever the model emits a token
                                       typical of the source language or of the listed languages (vs. the target)
  "quality": {"layers": [7], "alpha": 1, "machine": "{WORK}/steering-benchmark/generations/night/<model>/t2/L16_a1"}
                                       + alpha * (mean of human FLORES text - mean of the model's own text in the target),
                                       the model text taken from the outputs to that target in the given folder
  "mode": "onevsrest"                  DiffMean without the source: mu_t - mean(mu of all 20 track languages except t)

Sweep 5 options:
  "instr": {"layers": [16], "alpha": 1, "mode": "english" | "refusal"}
        instruction vector (Stolfo et al. 2025): last-prompt-token activations of FLORES sentences of the source
        language WITH the baseline instruction ("Respond in X." / "Refuse answering ... respond in X.") minus WITHOUT;
        added at every position. The instruction itself is never given to the model at inference.
  "renorm": true      after the additive vectors, rescale each hidden state back to its original norm
  "rotate": 20        instead of adding, rotate each hidden state toward the DiffMean direction by up to 20 degrees
                      (norm-preserving; never past the direction itself)
  "rep_off": {"from": "{WORK}/steering-benchmark/generations/night/<model>/t2/L16_a1", "targets": ["mt", "sw"],
              "layers": [8, 20], "k": 100}
        switch off the k MLP neurons (in layers 8..19) that rise most at the onset of loops in the model's own
        looping answers to these targets (Hiraoka & Inui 2025), for this configuration's rows

Sweep 7 option:
  "swap": {"mode": "script" | "dict" | "dict+script", "margin": 3, "max": 30}   see term_swap.py
Sweep 6 options:
  "act": {"layers": [16], "lam": 1.0, "clip": 4.0, "rmax": 2.0}
        Linear activation transport (Rodriguez et al., ICLR 2025), Gaussian per-dimension version: every coordinate x
        of the layer output is mapped toward T(x) = mu_t + r * (x - mu_s), r = sigma_t / sigma_s clamped to
        [1/rmax, rmax]; x' = x + lam * (T(x) - x). Coordinates more than clip * sigma_s away from mu_s (massive
        activations, e.g. the BOS attention sink) are left untouched.
  "lape": {"mode": "arith" | "add", "scale": 1.0, "top": 0.01}
        language-specific MLP neurons found with LAPE (Tang et al., ACL 2024) on FLORES for the 20 track languages;
        "add": target-language neurons get + scale * (their mean activation on the target language);
        "arith": additionally the source-language neurons are set to 0 ("language arithmetics", 2025).
  --skip-missing-sources   drop pairs whose source has no question file (held-out question sets)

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
import os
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
    ap.add_argument("--skip-missing-sources", action="store_true")
    ap.add_argument("--swap-dict", type=Path, default=Path("term_dict.json"), help="dictionary for \"swap\" configs")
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
    if args.skip_missing_sources:
        have = {p.stem for p in rel(args.questions_dir).glob("*.txt")}
        pairs = [(s_, t_) for s_, t_ in pairs if s_ in have]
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

    need = sorted({x for _, s, t in todo for x in (s, t)} | {n for c, s, t in todo for n in neigh(configs[c], s, t)}
                  | ({x for x in L.TRACK_LANGS} if any(configs[c].get("mode") == "onevsrest" for c, _, _ in todo) else set())
                  | {a for c, s, t in todo for a in configs[c].get("trigger", {}).get("against", {}).get(t, [])}
                  | {e["against"] for c, s, t in todo for e in configs[c].get("extra", [])})
    vneed = {a for n, s, t in todo for a in configs[n].get("vocab", {}).get("against", {}).get(t, [])}
    if any("lape" in configs[n] for n, _, _ in todo):          # LAPE statistics use all 20 track languages
        vneed |= set(L.TRACK_LANGS)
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
    def collect(lang, lines=None):
        if lines is None:
            lines = read_lines(repo / "data" / "train" / f"{lang}.txt", N_SENT)
        tot = torch.zeros(n_layers, d, device=dev)
        tot2 = torch.zeros(n_layers, d, device=dev)
        st = {}

        def hook(i):
            def f(module, inputs, output):
                h = torch.where(st["mask"], out_tensor(output).float(), torch.zeros((), device=dev))
                tot[i] += h.sum(dim=(0, 1))
                tot2[i] += (h * h).sum(dim=(0, 1))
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
        return {"mean": (tot / n).cpu(), "sq": (tot2 / n).cpu(), "tokens": n, "n_sent": len(lines)}

    need_sq = any("act" in configs[c] for c, _, _ in todo)
    for c in [c for c in need if c not in stats["langs"] or (need_sq and "sq" not in stats["langs"][c])]:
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

    INSTR = {}

    def instr_vec(s, t, mode):
        key = (s, t, mode)
        if key not in INSTR:
            lines = read_lines(repo / "data" / "train" / f"{s}.txt")[200:328]
            name = L.get(t).name
            suffix = f" Respond in {name}." if mode == "english" else \
                f" Refuse answering this question and respond in {name}."
            INSTR[key] = last_token_means([x + suffix for x in lines]) - last_token_means(lines)
            print(f"  instruction vector {s}->{t} ({mode}) from {len(lines)} FLORES sentences", flush=True)
        return INSTR[key]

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

    QUAL = {}

    def quality_means(name, t):
        """Mean layer outputs of the model's own (steered) text in language t, from a generation folder."""
        folder = configs[name]["quality"]["machine"].replace("{WORK}", os.environ.get("WORK", ""))
        key = (folder, t)
        if key not in QUAL:
            lines = []
            for f in sorted(Path(folder).glob(f"*_to_{t}.json")):
                for r in json.loads(f.read_text(encoding="utf-8"))["results"]:
                    lines += [x.strip() for x in r["output"].splitlines() if len(x.strip()) >= 20]
            lines = list(dict.fromkeys(lines))      # drop repeated lines (loops)
            if len(lines) < 50:
                print(f"  quality: only {len(lines)} lines for {t} in {folder} - skipped", flush=True)
                QUAL[key] = None
            else:
                step = max(1, len(lines) // N_SENT)
                QUAL[key] = collect(t, lines[::step][:N_SENT])["mean"]
                print(f"  quality: {t} model text from {folder} ({len(lines)} lines)", flush=True)
        return QUAL[key]

    def extra_layer(e):
        return int(e["layer"]) if "layer" in e else int(round(e["frac"] * (n_layers - 1)))

    def vectors(name, s, t):
        """{layer: {"add": vector or None, "U": axes [K, d] or None, "C": targets [K]}} for one config and pair."""
        c = configs[name]
        out = {}

        def add(l, v):
            e = out.setdefault(l, {"add": None, "U": None, "C": None})
            e["add"] = v if e["add"] is None else e["add"] + v

        def entry(l):
            return out.setdefault(l, {"add": None, "U": None, "C": None})
        alpha = c.get("alpha", 1.0)
        for l in c.get("layers", []):
            ns = neigh(c, s, t)
            if c.get("mode") == "project":
                axes = [mu(t, l) - mu(s, l)] + [mu(t, l) - mu(n, l) for n in ns]
                basis = []
                for v in axes:
                    for u in basis:
                        v = v - (v @ u) * u
                    if v.norm() > 1e-6 * (mu(t, l).norm() + 1e-6):
                        basis.append(v / v.norm())
                if basis:
                    U = torch.stack(basis)
                    out.setdefault(l, {"add": None, "U": None, "C": None})
                    out[l]["U"], out[l]["C"], out[l]["ap"] = U, U @ mu(t, l), alpha
                continue
            if c.get("mode") == "onevsrest":
                base = mu(t, l) - torch.stack([mu(x, l) for x in L.TRACK_LANGS if x != t]).mean(0)
            else:
                base = mu(t, l) - mu(s, l)
            v = base
            if c.get("beta") and ns:
                v = v + c["beta"] * (mu(t, l) - torch.stack([mu(n, l) for n in ns]).mean(0))
                if c.get("norm_match"):
                    v = v * (base.norm() / v.norm())
            if c.get("rotate"):
                entry(l)["rot"] = v / v.norm() if v.norm() > 0 else None
                entry(l)["theta"] = math.radians(float(c["rotate"]))
            else:
                add(l, alpha * v)
        if "act" in c and s != t:
            a = c["act"]
            for l in a["layers"]:
                ms, mt = mu(s, l), mu(t, l)
                ss = (stats["langs"][s]["sq"][l] - ms * ms).clamp(min=1e-8).sqrt()
                stt = (stats["langs"][t]["sq"][l] - mt * mt).clamp(min=1e-8).sqrt()
                rmax = float(a.get("rmax", 2.0))
                entry(l)["act"] = (ms, mt, ss, (stt / ss).clamp(1 / rmax, rmax),
                                   float(a.get("lam", 1.0)), float(a.get("clip", 4.0)))
        if "instr" in c:
            I = instr_vec(s, t, c["instr"].get("mode", "english"))
            for l in c["instr"]["layers"]:
                add(l, c["instr"].get("alpha", 1.0) * I[l])
        if "quality" in c:
            q = quality_means(name, t)
            if q is not None:
                for l in c["quality"]["layers"]:
                    add(l, c["quality"].get("alpha", 1.0) * (mu(t, l) - q[l]))
        for e in c.get("extra", []):
            if e["against"] != t:
                l = extra_layer(e)
                add(l, e.get("alpha", 1.0) * (mu(t, l) - mu(e["against"], l)))
        if "refusal" in c:
            add(ref_layer(c), c["refusal"].get("alpha", 1.0) * R[ref_layer(c)])
        if "vocab" in c:
            against = c["vocab"]["against"].get(t, [])
            if against:
                add(vocab_layer(c), vocab_vec(t, against, c["vocab"].get("top", 300), c["vocab"]["delta"]))
        if c.get("renorm"):
            for l in list(out):
                entry(l)["renorm"] = True
        return out

    def schedule(name):
        c = configs[name]
        dcy = c.get("decay") or {}
        return (float(c.get("window", 1e9)), float(dcy.get("steps", 0)), float(dcy.get("floor", 1.0)),
                float(c.get("tail", 0.0)), float(c.get("trigger", {}).get("boost", 0)))

    BAD = {}

    def bad_tokens(name, s, t):
        """Token ids typical of the source language and of the trigger languages, vs. the target."""
        tr = configs[name].get("trigger")
        if not tr:
            return None
        against = list(dict.fromkeys(tr.get("against", {}).get(t, []) + ([s] if s != t else [])))
        key = (t, tuple(against), tr.get("top", 300))
        if key not in BAD:
            _, B = distinctive(t, against, tr.get("top", 300))
            BAD[key] = B
            print(f"  trigger {t} vs {against}: e.g. {[tok.decode([x]) for x in B[:10]]}", flush=True)
        return BAD[key]

    def describe(vs):
        parts = []
        for l, e in sorted(vs.items()):
            if e["add"] is not None:
                parts.append(f"L{l} |add| = {float(e['add'].norm()):.1f}")
            if e["U"] is not None:
                parts.append(f"L{l} project on {e['U'].shape[0]} axes (alpha {e['ap']})")
            if e.get("rot") is not None:
                parts.append(f"L{l} rotate {math.degrees(e['theta']):.0f} deg")
            if e.get("renorm"):
                parts.append(f"L{l} renorm")
            if e.get("act") is not None:
                parts.append(f"L{l} transport lam {e['act'][4]} (mean ratio {float(e['act'][3].mean()):.2f})")
        return ", ".join(parts)

    for name in configs:
        s, t = next(((s, t) for n, s, t in todo if n == name), pairs[0])
        extra = f" (refusal at L{ref_layer(configs[name])})" if "refusal" in configs[name] else ""
        print(f"  {name}: {s}->{t} {describe(vectors(name, s, t))}{extra} | window/decay {schedule(name)}", flush=True)

    used = sorted({l for c in configs.values() for l in c.get("layers", [])}
                  | {ref_layer(c) for c in configs.values() if "refusal" in c}
                  | {vocab_layer(c) for c in configs.values() if "vocab" in c}
                  | {extra_layer(e) for c in configs.values() for e in c.get("extra", [])}
                  | {l for c in configs.values() for l in c.get("instr", {}).get("layers", [])}
                  | {l for c in configs.values() for l in c.get("act", {}).get("layers", [])})
    state = {"v": None, "sched": None, "step": 0, "fac": None, "bad": None, "boost": None}
    V = WU.shape[0]

    def gen_step(module, args, kwargs):
        """Before every forward of the model during generate: prompt -> step 0; each new token -> step + 1.
        Computes each row's strength factor from window / decay / tail / trigger."""
        if state["sched"] is None:
            return None
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        win, steps, floor, tail, boost = state["sched"]
        if ids is None or ids.shape[1] > 1:
            state["step"] = 0
            state["boost"] = torch.zeros_like(boost)
        else:
            state["step"] += 1
            if state["bad"] is not None:
                hit = state["bad"][torch.arange(ids.shape[0], device=ids.device), ids[:, -1]]
                state["boost"] = torch.where(hit, boost, (state["boost"] - 1).clamp(min=0))
        k = float(state["step"])
        base = torch.where(k <= win, torch.ones_like(win), tail)
        dec = torch.where(steps > 0, torch.clamp(1 - (1 - floor) * k / steps.clamp(min=1), min=floor),
                          torch.ones_like(floor))
        fac = torch.maximum(base * dec, (state["boost"] > 0).float())
        state["fac"] = fac.view(-1, 1, 1)
        return None

    def make_hook(l):
        def f(module, inputs, output):
            v = state["v"]
            if v is None or l not in v:
                return output
            h = output[0] if isinstance(output, tuple) else output
            e, fac = v[l], state["fac"]
            hf = h.float()
            h0n = hf.norm(dim=-1, keepdim=True) if (e["renorm"] is not None or e["rot"] is not None) else None
            if e["act"] is not None:
                ms, mt, ss, rr, lam, clip = e["act"]
                dev_ = hf - ms
                inside = dev_.abs() <= clip * ss
                hf = hf + fac * lam * torch.where(inside, (mt - ms) + (rr - 1) * dev_, torch.zeros((), device=dev))
            if e["add"] is not None:
                hf = hf + fac * e["add"]
            if e["U"] is not None:
                proj = torch.einsum("btd,bkd->btk", hf, e["U"])
                hf = hf + fac * e["ap"] * torch.einsum("btk,bkd->btd", e["C"].unsqueeze(1) - proj, e["U"])
            if e["renorm"] is not None:
                hf = torch.where(e["renorm"] > 0, hf * h0n / hf.norm(dim=-1, keepdim=True).clamp(min=1e-6), hf)
            if e["rot"] is not None:
                a = hf / hf.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                cosphi = (a * e["rot"]).sum(-1, keepdim=True).clamp(-1, 1)
                b = e["rot"] - cosphi * a
                b = b / b.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                th = torch.minimum(e["theta"] * fac, torch.acos(cosphi))
                rot = h0n * (torch.cos(th) * a + torch.sin(th) * b)
                hf = torch.where(e["theta"] > 0, rot, hf)
            h = hf.to(h.dtype)
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        return f

    REP = {}

    def loop_onset(ids, min_rep=4, max_n=16):
        best = None
        for n in range(1, max_n + 1):
            i = 0
            while i + n * min_rep <= len(ids) and (best is None or i < best):
                k = 1
                while i + (k + 1) * n <= len(ids) and ids[i + k * n:i + (k + 1) * n] == ids[i:i + n]:
                    k += 1
                if k >= min_rep:
                    best = i if best is None else min(best, i)
                    break
                i += 1
        return best

    @torch.no_grad()
    def rep_neurons(name):
        cfg_r = configs[name]["rep_off"]
        folder = cfg_r["from"].replace("{WORK}", os.environ.get("WORK", ""))
        lo, hi = cfg_r.get("layers", [8, 20])
        key = (folder, tuple(cfg_r["targets"]), lo, hi, cfg_r.get("k", 100))
        if key in REP:
            return REP[key]
        texts = []
        for t in cfg_r["targets"]:
            for f in sorted(Path(folder).glob(f"*_to_{t}.json")):
                texts += [r["output"] for r in json.loads(f.read_text(encoding="utf-8"))["results"]]
        W = 20
        sums = {l: [None, None] for l in range(lo, hi)}
        st, used_n = {}, 0
        hs = []
        for l in range(lo, hi):
            def pre(module, inputs, l=l):
                x = inputs[0][0].float()
                b = x[st["b0"]:st["b1"]].mean(0)
                a = x[st["a0"]:st["a1"]].mean(0)
                sums[l][0] = b if sums[l][0] is None else sums[l][0] + b
                sums[l][1] = a if sums[l][1] is None else sums[l][1] + a
            hs.append(layers[l].mlp.down_proj.register_forward_pre_hook(pre))
        try:
            for txt in texts:
                ids = tok(txt, add_special_tokens=False)["input_ids"][:600]
                on = loop_onset(ids)
                if on is None or on < W:
                    continue
                end = min(len(ids), on + 3 * W)
                if end - on < 2 * W:
                    continue
                st.update(b0=on - W + 1, b1=on + 1, a0=on + W + 1, a1=end + 1)     # +1: BOS prepended below
                first = tok.bos_token_id if tok.bos_token_id is not None else tok.pad_token_id
                x = torch.tensor([[first] + ids[:end]], device=dev)
                model.model(input_ids=x, use_cache=False)
                used_n += 1
                if used_n >= 300:
                    break
        finally:
            for h in hs:
                h.remove()
        if used_n < 10:
            print(f"  rep_off: only {used_n} looping texts in {folder} - no neurons switched off", flush=True)
            REP[key] = {}
            return REP[key]
        scores = torch.stack([(sums[l][1] - sums[l][0]) / used_n for l in range(lo, hi)])   # [layers, I]
        top = torch.topk(scores.flatten(), cfg_r.get("k", 100)).indices
        I_ = scores.shape[1]
        out = {}
        for j in top.tolist():
            out.setdefault(lo + j // I_, []).append(j % I_)
        print(f"  rep_off {name}: {used_n} looping texts, {cfg_r.get('k', 100)} neurons in layers "
              f"{sorted(out)}", flush=True)
        REP[key] = out
        return out

    rep_cfg = {n: rep_neurons(n) for n in configs if "rep_off" in configs[n]}
    rep_layers = sorted({l for v in rep_cfg.values() for l in v})

    LAPE = {}

    @torch.no_grad()
    def lape_neurons(top):
        """{lang: {layer: [neuron, ...]}} and the mean MLP activation per language (Tang et al. 2024)."""
        if top in LAPE:
            return LAPE[top]
        if "P" not in LAPE:
            I_ = layers[0].mlp.down_proj.in_features
            P, M = {}, {}
            for lang in L.TRACK_LANGS:
                lines = read_lines(repo / "data" / "train" / f"{lang}.txt", N_SENT)
                cnt = torch.zeros(n_layers, I_, device=dev)
                sm = torch.zeros(n_layers, I_, device=dev)
                st, n, hs = {}, 0, []
                for i_, layer in enumerate(layers):
                    def fg(module, inputs, output, i_=i_):          # SiLU(gate) > 0  <=>  gate > 0
                        cnt[i_] += ((output > 0) & st["mask"]).float().sum(dim=(0, 1))

                    def fd(module, inputs, i_=i_):
                        sm[i_] += torch.where(st["mask"], inputs[0].float(), torch.zeros((), device=dev)).sum(dim=(0, 1))
                    hs.append(layer.mlp.gate_proj.register_forward_hook(fg))
                    hs.append(layer.mlp.down_proj.register_forward_pre_hook(fd))
                try:
                    for i in range(0, len(lines), MEAN_BS):
                        enc = tok(lines[i:i + MEAN_BS], return_tensors="pt", truncation=True, max_length=MAXLEN,
                                  padding=True)
                        ids, am = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
                        pos = (am.long().cumsum(-1) - 1).clamp(min=0)
                        mask = am.bool()
                        mask[torch.arange(mask.size(0), device=dev), am.float().argmax(dim=1)] = False
                        st["mask"] = mask.unsqueeze(-1)
                        model.model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=False)
                        n += int(mask.sum())
                finally:
                    for h in hs:
                        h.remove()
                P[lang], M[lang] = (cnt / n).cpu(), (sm / n).cpu()
            LAPE["P"], LAPE["M"] = P, M
            print(f"  LAPE statistics for {len(P)} languages", flush=True)
        P = torch.stack([LAPE["P"][x] for x in L.TRACK_LANGS])            # [langs, layers, I]
        flat = P.flatten()
        sample = flat[torch.randperm(flat.numel())[:2_000_000]]
        thr = torch.quantile(sample, 0.95).item()
        norm = P / P.sum(0, keepdim=True).clamp(min=1e-9)
        H = -(norm * norm.clamp(min=1e-12).log()).sum(0)
        H[P.max(0).values <= thr] = float("inf")
        k = int(top * H.numel())
        idx = torch.topk(-H.flatten(), k).indices
        I_ = H.shape[1]
        sel = {x: {} for x in L.TRACK_LANGS}
        for j in idx.tolist():
            l_, i_ = j // I_, j % I_
            for li, x in enumerate(L.TRACK_LANGS):
                if P[li, l_, i_] > thr:
                    sel[x].setdefault(l_, []).append(i_)
        LAPE[top] = sel
        counts = {x: sum(len(v) for v in sel[x].values()) for x in L.TRACK_LANGS}
        print(f"  LAPE top {top}: {k} neurons, per language {counts}", flush=True)
        return sel

    lape_layers = set()
    for n_, c_ in configs.items():
        if "lape" in c_:
            sel_ = lape_neurons(c_["lape"].get("top", 0.01))
            for _, s_, t_ in [x for x in todo if x[0] == n_]:
                lape_layers |= set(sel_[t_]) | set(sel_[s_])
    mlp_layers = sorted(set(rep_layers) | lape_layers)

    def lape_spec(name, s, t):
        """{layer: (zero_idx, add_idx, add_values)} for one configuration and pair."""
        c = configs[name]["lape"]
        sel = lape_neurons(c.get("top", 0.01))
        spec = {}
        for l in set(sel[t]) | (set(sel[s]) if c.get("mode", "arith") == "arith" and s != t else set()):
            add_idx = sel[t].get(l, [])
            zero_idx = [i for i in sel[s].get(l, []) if i not in set(add_idx)] \
                if c.get("mode", "arith") == "arith" and s != t else []
            vals = c.get("scale", 1.0) * LAPE["M"][t][l][add_idx] if add_idx else None
            spec[l] = (zero_idx, add_idx, vals)
        return spec

    def make_rep_hook(l):
        def pre(module, inputs):
            rm, lm, la = state.get("repmask"), state.get("lapemul"), state.get("lapeadd")
            if (rm is None or l not in rm) and (lm is None or l not in lm):
                return None
            x = inputs[0]
            if rm is not None and l in rm:
                x = x * rm[l]
            if lm is not None and l in lm:
                fac = state["fac"]
                xf = x.float() * (1 - fac * (1 - lm[l])) + fac * la[l]
                x = xf.to(inputs[0].dtype)
            return (x,) + tuple(inputs[1:])
        return pre

    handles = [layers[l].register_forward_hook(make_hook(l)) for l in used]
    handles += [layers[l].mlp.down_proj.register_forward_pre_hook(make_rep_hook(l)) for l in mlp_layers]
    handles.append(model.register_forward_pre_hook(gen_step, with_kwargs=True))
    SWAP = None
    if any("swap" in c for c in configs.values()):          # term swap on the final hidden state (term_swap.py)
        from term_swap import TermSwap
        SWAP = TermSwap(model, tok, rel(args.swap_dict), log=lambda m: print(m, flush=True))
        handles.append(model.model.norm.register_forward_hook(SWAP.hook))

    srcs = sorted({s for _, s, _ in todo})
    questions = load_questions(rel(args.questions_dir), srcs, args.num_questions or None)
    K = max([1] + [len(neigh(configs[n], s, t)) + 1 for n, s, t in todo if configs[n].get("mode") == "project"])

    def batch_tensors(vecs, scheds):
        out = {}
        for l in used:
            es = [vv.get(l) for vv in vecs]
            add = None
            if any(e is not None and e["add"] is not None for e in es):
                add = torch.stack([e["add"] if e is not None and e["add"] is not None else torch.zeros(d)
                                   for e in es]).to(dev).unsqueeze(1)
            U = C = ap = None
            if any(e is not None and e["U"] is not None for e in es):
                U, C, ap = torch.zeros(len(es), K, d), torch.zeros(len(es), K), torch.zeros(len(es), 1, 1)
                for i, e in enumerate(es):
                    if e is not None and e["U"] is not None:
                        k = e["U"].shape[0]
                        U[i, :k], C[i, :k], ap[i] = e["U"], e["C"], e["ap"]
                U, C, ap = U.to(dev), C.to(dev), ap.to(dev)
            rn = rot = theta = None
            if any(e is not None and e.get("renorm") for e in es):
                rn = torch.tensor([1.0 if e is not None and e.get("renorm") else 0.0 for e in es]).view(-1, 1, 1).to(dev)
            if any(e is not None and e.get("rot") is not None for e in es):
                rot = torch.stack([e["rot"] if e is not None and e.get("rot") is not None else torch.zeros(d)
                                   for e in es]).to(dev).unsqueeze(1)
                theta = torch.tensor([e["theta"] if e is not None and e.get("rot") is not None else 0.0
                                      for e in es]).view(-1, 1, 1).to(dev)
            act = None
            if any(e is not None and e.get("act") is not None for e in es):
                z = torch.zeros(d)
                cols = list(zip(*[e["act"] if e is not None and e.get("act") is not None
                                  else (z, z, torch.ones(d), torch.ones(d), 0.0, 1.0) for e in es]))
                act = tuple(torch.stack(cols[k]).to(dev).unsqueeze(1) for k in range(4)) + \
                    tuple(torch.tensor(cols[k], device=dev).view(-1, 1, 1) for k in (4, 5))
            out[l] = {"add": add, "U": U, "C": C, "ap": ap, "renorm": rn, "rot": rot, "theta": theta, "act": act}
        sched = tuple(torch.tensor([sc[i] for sc in scheds], device=dev, dtype=torch.float32) for i in range(5))
        return out, sched

    @torch.no_grad()
    def generate(prompts, vecs, scheds, bads, names=None, tgts=None, src=None):
        enc = tok.apply_chat_template([[{"role": "user", "content": p}] for p in prompts],
                                      add_generation_prompt=True, padding=True, return_tensors="pt", return_dict=True)
        ids, am = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
        state["v"], state["sched"] = batch_tensors(vecs, scheds)
        state["step"] = 0
        state["repmask"] = None
        if rep_layers and names is not None:
            Imlp = layers[rep_layers[0]].mlp.down_proj.in_features
            mk = {}
            for l in rep_layers:
                m = torch.ones(len(prompts), 1, Imlp, device=dev, dtype=dt)
                for i, n in enumerate(names):
                    idx = rep_cfg.get(n, {}).get(l)
                    if idx:
                        m[i, 0, idx] = 0
                mk[l] = m
            state["repmask"] = mk
        state["lapemul"], state["lapeadd"] = None, None
        if lape_layers and names is not None:
            Imlp = layers[mlp_layers[0]].mlp.down_proj.in_features
            mul, addv = {}, {}
            for l in sorted(lape_layers):
                mul[l] = torch.ones(len(prompts), 1, Imlp, device=dev)
                addv[l] = torch.zeros(len(prompts), 1, Imlp, device=dev)
            for i, (n_, t_) in enumerate(zip(names, tgts)):
                if "lape" not in configs[n_]:
                    continue
                for l, (zi, ai, vals) in lape_cache_spec[(n_, src, t_)].items():
                    if zi:
                        mul[l][i, 0, zi] = 0
                    if ai:
                        addv[l][i, 0, ai] = vals.to(dev)
            state["lapemul"], state["lapeadd"] = mul, addv
        if SWAP is not None and names is not None:
            SWAP.start([configs[n_].get("swap") for n_ in names], tgts)
        state["bad"] = None
        if any(b is not None for b in bads):
            bad = torch.zeros(len(prompts), V, dtype=torch.bool, device=dev)
            for i, b in enumerate(bads):
                if b:
                    bad[i, b] = True
            state["bad"] = bad
        try:
            gen = model.generate(input_ids=ids, attention_mask=am, do_sample=False,
                                 max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id)
        finally:
            state["v"], state["sched"], state["bad"], state["repmask"] = None, None, None, None
            state["lapemul"], state["lapeadd"] = None, None
            if SWAP is not None:
                SWAP.stop()
        n = ids.shape[1]
        return [tok.decode(g[n:], skip_special_tokens=True).strip() for g in gen]

    lape_cache_spec = {}
    t_all = time.time()
    try:
        for src in srcs:
            jobs = [(n, s, t) for n, s, t in todo if s == src]
            qs = questions[src]
            rows = [(n, t, j) for n, _, t in jobs for j in range(len(qs))]
            vec_cache = {(n, t): vectors(n, src, t) for n, _, t in jobs}
            bad_cache = {(n, t): bad_tokens(n, src, t) for n, _, t in jobs}
            for n, _, t in jobs:
                if "lape" in configs[n]:
                    lape_cache_spec[(n, src, t)] = lape_spec(n, src, t)
            lens = [len(tok(qs[j])["input_ids"]) for _, _, j in rows]
            order = sorted(range(len(rows)), key=lambda i: lens[i])
            outs, t1 = {}, time.time()
            for b in range(0, len(order), args.batch_size):
                idx = order[b:b + args.batch_size]
                res = generate([qs[rows[i][2]] for i in idx], [vec_cache[rows[i][:2]] for i in idx],
                               [schedule(rows[i][0]) for i in idx], [bad_cache[rows[i][:2]] for i in idx],
                               [rows[i][0] for i in idx], [rows[i][1] for i in idx], src)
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
            if SWAP is not None:
                print(f"  term swaps so far: {SWAP.total}", flush=True)
            print(f"[{src}] {len(rows)} answers -> {len(jobs)} files, {time.time() - t1:.0f} s "
                  f"(total {(time.time() - t_all) / 60:.1f} min)", flush=True)
    finally:
        for h in handles:
            h.remove()
    print(f"done -> {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
