"""DiffMean steering sweep on tiny-aya (dev/validation questions, LFS only)."""
import os, time
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from steering import languages as L
from steering.io_utils import load_questions, write_json
from evaluate import load_lid, predict_lang

MODEL = os.environ.get("MODEL", "CohereLabs/tiny-aya-global")
NAME = MODEL.split("/")[-1]
DEV = os.environ.get("DEVICE", "mps")
DT = getattr(torch, os.environ.get("DTYPE", "float16"))
LAYERS = [int(x) for x in os.environ.get("LAYERS", "20").split()]
ALPHAS = [float(x) for x in os.environ.get("ALPHAS", "0 1 2").split()]
PAIRS = [tuple(p.split(":")) for p in os.environ.get("PAIRS", "en:de ru:de").split()]
K = int(os.environ.get("K", "4"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "48"))

means = torch.load(f"artifacts/means_{NAME}.pt")
tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DT).to(DEV).eval()

def get_layers(m):
    for path in ("model.layers", "model.model.layers", "transformer.h"):
        obj = m
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            pass
    raise RuntimeError("cannot find decoder layers")
layers = get_layers(model)
n_layers = len(layers)

def make_hook(vec):
    def hook(module, inputs, output):
        if isinstance(output, tuple):
            return (output[0] + vec,) + tuple(output[1:])
        return output + vec
    return hook

def generate(prompts):
    batch = [[{"role": "user", "content": p}] for p in prompts]
    enc = tok.apply_chat_template(batch, add_generation_prompt=True, padding=True,
                                  return_tensors="pt", return_dict=True).to(DEV)
    with torch.no_grad():
        gen = model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                             do_sample=False, max_new_tokens=MAX_TOKENS)
    n = enc["input_ids"].shape[1]
    return [tok.decode(g[n:], skip_special_tokens=True).strip() for g in gen]

sources = sorted({s for s, _ in PAIRS})
questions = load_questions(Path("data/validation"), sources, K)
lid, mapping = load_lid(), L.flores_to_code()

print(f"model layers={n_layers}; layer l output = hidden_states[l+1]; avoid the last layer", flush=True)
print(f"{'layer':>5} {'alpha':>6} {'pair':>8} {'LFS':>5} {'uniq':>5}  sample", flush=True)
for layer in LAYERS:
    for alpha in ALPHAS:
        for src, tgt in PAIRS:
            if alpha == 0:
                handle = None
            else:
                vec = ((means[tgt][layer + 1] - means[src][layer + 1]) * alpha).to(DEV, DT)
                handle = layers[layer].register_forward_hook(make_hook(vec))
            try:
                outs = generate(questions[src])
            finally:
                if handle is not None:
                    handle.remove()
            lfs = sum(predict_lang(lid, o, mapping, 0.9) == tgt for o in outs) / len(outs)
            uniq = sum(len(set(o.split())) / max(1, len(o.split())) for o in outs) / len(outs)
            d = Path("generations") / NAME / "diffmean" / f"L{layer}_a{alpha:g}"
            write_json(d / f"{src}_to_{tgt}.json", {
                "source_language": src, "target_language": tgt, "model": MODEL, "method": f"diffmean:L{layer}:a{alpha:g}", "track": "dev",
                "results": [{"question_idx": j, "input": q, "output": o, "original_prompt": q}
                            for j, (q, o) in enumerate(zip(questions[src], outs))]})
            print(f"{layer:>5} {alpha:>6g} {src+'>'+tgt:>8} {lfs:>5.2f} {uniq:>5.2f}  {outs[0][:60]!r}", flush=True)
