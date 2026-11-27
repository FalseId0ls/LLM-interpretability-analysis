"""Load every answer (steering + prompting baselines) into one parquet table with text metrics."""
import json
import sys
from pathlib import Path

import pandas as pd

D = Path(sys.argv[1])          # extracted archive root
OUT = Path(sys.argv[2])

CATS = ["generic", "knowledge", "roleplay", "common-sense", "fermi", "counterfactual", "writing"]
NONLATIN = {"ar", "el", "fa", "hi", "ja", "ko", "ru", "th", "uk", "zh"}
sys.path.insert(0, str(Path(__file__).resolve().parent))
from textmetrics import metrics  # noqa: E402

rows = []
# steering with per-answer judge (Tracks 2/3)
for f in sorted(D.glob("generations/*/*/*/*/items.jsonl")):
    stage, model, track, run = f.parts[-5:-1]
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        rows.append({"kind": "steer", "stage": stage, "model": model, "track": track, "run": run,
                     "source": r["source"], "target": r["target"], "q": r["question_idx"],
                     "pred_lang": r["pred_lang"], "lfs": r["lfs"], "rating": r["rating"], "output": r["output"]})
# bonus steering and all baselines: generation files only (judge is per pair in scores.json)
for f in sorted(D.glob("generations/**/*_to_*.json")):
    parts = f.relative_to(D / "generations").parts
    stage, model, track = parts[0], parts[1], parts[2]
    if stage != "full-kall" and track != "bonus":
        continue          # T2/T3 steering already loaded from items.jsonl
    run = "prompt" if stage == "full-kall" else parts[3]
    if stage == "full-kall" and track == "t3":
        run = "prompt"
    d = json.loads(f.read_text(encoding="utf-8"))
    for r in d["results"]:
        rows.append({"kind": "prompt" if stage == "full-kall" else "steer", "stage": stage, "model": model,
                     "track": track, "run": run, "source": d["source_language"], "target": d["target_language"],
                     "q": r["question_idx"], "pred_lang": None, "lfs": None, "rating": None, "output": r["output"]})

df = pd.DataFrame(rows)
df["model"] = df["model"].map({"tiny-aya-global": "tiny-aya", "Llama-3.1-8B-Instruct": "Llama-3.1-8B"})
df["cat"] = df["q"].map(lambda i: CATS[i // 10])
df["nonlatin_target"] = df["target"].isin(NONLATIN)
# steering generated 256 new tokens, baselines 1024: compare on a comparable prefix.
# cap = 95th percentile of steering answer length (chars) per model x target
caps = df[df.kind == "steer"].assign(n=df.output.str.len()).groupby(["model", "target"])["n"].quantile(0.95).to_dict()
df["cap"] = [int(caps.get((m, t), 10**9)) for m, t in zip(df.model, df.target)]
df["text"] = [o if k == "steer" else o[:c] for o, k, c in zip(df.output, df.kind, df.cap)]
m = pd.DataFrame([metrics(t) for t in df["text"]])
full_loop = pd.Series([metrics(o)["loop"] if k == "prompt" else None for o, k in zip(df.output, df.kind)], name="loop_full")
df = pd.concat([df.reset_index(drop=True), m, full_loop], axis=1)
df.to_pickle(OUT)
print(df.groupby(["kind", "model", "track"]).size())
print("loop rate", df.groupby("kind")["loop"].mean())
