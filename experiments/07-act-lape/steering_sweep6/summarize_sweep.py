#!/usr/bin/env python3
"""All steering runs (night + sweep2) vs. prompting baselines, per target language.

For every model / track / target: the prompting baseline, the best steering run and its score.
'per-target best' = mean over targets of the best run per target (selection on the same validation
questions, so slightly optimistic). Bonus: overall RSS per run.
"""
import json
import os
from collections import defaultdict
from pathlib import Path

P = Path(os.environ["WORK"]) / "steering-benchmark"
runs = defaultdict(dict)      # (model, track) -> {run: by_target {t: score}}
overall = defaultdict(dict)   # (model, track) -> {run: (lfs, or/rr, lss/rss)}


def metric(d):
    return d.get("lss", d.get("rss"))


for stage in ("night", "sweep2", "vocab", "sweep3", "sweep4", "sweep5", "sweep6"):
    for f in sorted((P / "generations" / stage).glob("*/*/*/scores.json")):
        model, track, name = f.parts[-4:-1]
        s = json.loads(f.read_text())
        key = f"{stage}:{name}"
        runs[(model, track)][key] = {t: metric(v) for t, v in s["by_target_language"].items()}
        o = s["overall"]
        overall[(model, track)][key] = (o["lfs"], o.get("or", o.get("rr")), metric(o), o["n_pairs"])

base = defaultdict(dict)      # (model, track) -> {t: score}
base_overall = {}
for f in sorted((P / "reports" / "full-kall").glob("**/full/scores.json")):
    rel = f.relative_to(P / "reports" / "full-kall").parts
    model, track = rel[0], rel[1]
    s = json.loads(f.read_text())
    for t, v in s["by_target_language"].items():
        base[(model, track)][t] = metric(v)
    if track != "t3":
        o = s["overall"]
        base_overall[(model, track)] = (o["lfs"], o.get("or", o.get("rr")), metric(o))

for (model, track) in sorted(runs):
    print(f"\n=== {model} | {track}")
    full = {r: v for r, v in overall[(model, track)].items()}
    for r, (lfs, q, m, n) in sorted(full.items(), key=lambda kv: -kv[1][2]):
        tag = "" if n in (100, 57) else f"  (only {n} pairs)"
        print(f"  {r:<28} LFS {lfs:.3f}  {'RR' if track == 'bonus' else 'OR'} {q:.3f}  -> {m:.3f}{tag}")
    if (model, track) in base_overall:
        lfs, q, m = base_overall[(model, track)]
        print(f"  {'prompt baseline':<28} LFS {lfs:.3f}  {'RR' if track == 'bonus' else 'OR'} {q:.3f}  -> {m:.3f}")
    targets = sorted({t for v in runs[(model, track)].values() for t in v})
    print(f"  {'target':<7}{'prompt':>8}{'best steering':>15}  run")
    best_scores, base_scores = [], []
    for t in targets:
        cand = {r: v[t] for r, v in runs[(model, track)].items() if t in v}
        r, sc = max(cand.items(), key=lambda kv: kv[1])
        b = base[(model, track)].get(t)
        best_scores.append(sc)
        if b is not None:
            base_scores.append(b)
        flag = "" if b is None else ("  +" if sc > b else "  -")
        print(f"  {t:<7}{(f'{b:.3f}' if b is not None else '   -'):>8}{sc:>15.3f}  {r}{flag}")
    line = f"  per-target best: {sum(best_scores) / len(best_scores):.3f}"
    if len(base_scores) == len(best_scores):
        line += f" | prompt: {sum(base_scores) / len(base_scores):.3f}"
    print(line)
print("\nsteering = 256 new tokens, baselines = 1024 (official); 'per-target best' is chosen on the validation set")
