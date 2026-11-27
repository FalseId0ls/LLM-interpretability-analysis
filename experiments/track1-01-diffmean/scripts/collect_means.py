"""Mean hidden state per layer per language (FLORES train sentences)."""
import os, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = os.environ.get("MODEL", "CohereLabs/tiny-aya-global")
LANGS = os.environ.get("LANGS", "en de ru ja ar").split()
N = int(os.environ.get("N", "64"))          # sentences per language
BS = int(os.environ.get("BS", "8"))
MAXLEN = int(os.environ.get("MAXLEN", "96"))
DEV = os.environ.get("DEVICE", "mps")
DT = getattr(torch, os.environ.get("DTYPE", "float16"))
SKIP_FIRST = os.environ.get("SKIP_FIRST", "1") == "1"   # drop first token (BOS / attention sink)

tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DT).to(DEV).eval()
print("layers:", model.config.num_hidden_layers, "hidden:", model.config.hidden_size, flush=True)

out = {}
for lang in LANGS:
    lines = [l.strip() for l in open(f"data/train/{lang}.txt", encoding="utf-8") if l.strip()][:N]
    total, count, t0 = None, 0, time.time()
    for i in range(0, len(lines), BS):
        enc = tok(lines[i:i+BS], return_tensors="pt", padding=True, truncation=True, max_length=MAXLEN)
        ids, am = enc["input_ids"].to(DEV), enc["attention_mask"].to(DEV)
        with torch.no_grad():
            hs = model(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states
        mask = am.clone()
        if SKIP_FIRST:
            first = am.float().argmax(dim=1)
            mask[torch.arange(mask.size(0)), first] = 0
        m = mask.unsqueeze(-1).to(torch.float32)
        # [layers+1, hidden] sum over real tokens
        s = torch.stack([(h.to(torch.float32) * m).sum(dim=(0, 1)) for h in hs]).cpu()
        total = s if total is None else total + s
        count += int(mask.sum().item())
    out[lang] = (total / count)
    print(f"{lang}: {len(lines)} sentences, {count} tokens, {time.time()-t0:.0f}s", flush=True)

path = f"artifacts/means_{MODEL.split('/')[-1]}.pt"
torch.save(out, path)
print("saved", path, {k: tuple(v.shape) for k, v in out.items()})
