import json, glob, os, sys
from collections import defaultdict
P = sys.argv[1]
def m(d): return d.get("lss", d.get("rss"))
runs = defaultdict(dict)   # (model, track) -> run -> {pair: score}
for f in glob.glob(f"{P}/generations/*/*/*/*/scores.json"):
    stage, model, track, run = f.split("/")[-5:-1]
    if stage == "full-kall" or run.startswith("L_"): continue
    s = json.load(open(f))
    runs[(model, track)][f"{stage}:{run}"] = {p: (v["target"], v["source"], m(v)) for p, v in s["by_pair"].items()}
base = defaultdict(dict)
for f in glob.glob(f"{P}/reports/full-kall/**/full/scores.json", recursive=True):
    rel = f.split("full-kall/")[1].split("/")
    s = json.load(open(f))
    for p, v in s["by_pair"].items():
        base[(rel[0], rel[1])][p] = (v["target"], v["source"], m(v))
out = {}
for key in sorted(runs):
    need = defaultdict(set)
    for p, (t, s_, _) in base[key].items(): need[t].add(p)
    rows = []
    for t in sorted(need):
        full = {r: [v[p][2] for p in need[t]] for r, v in runs[key].items() if need[t] <= set(v)}
        if not full: continue
        means = {r: sum(x)/len(x) for r, x in full.items()}
        r, sc = max(means.items(), key=lambda kv: kv[1])
        prev = {r_: v for r_, v in means.items() if not r_.startswith(("sweep3", "vocab"))}
        pr, ps = max(prev.items(), key=lambda kv: kv[1]) if prev else ("-", float("nan"))
        b = sum(base[key][p][2] for p in need[t]) / len(need[t])
        rows.append((t, b, ps, pr, sc, r))
    print(f"\n=== {key[0]} | {key[1]}")
    print(f"  {'tgt':<4}{'prompt':>8}{'before':>8}  {'':<22}{'now':>7}  run")
    for t, b, ps, pr, sc, r in rows:
        print(f"  {t:<4}{b:>8.3f}{ps:>8.3f}  {pr:<22}{sc:>7.3f}  {r}{'  NEW' if sc > ps + 1e-9 else ''}")
    n = len(rows)
    print(f"  mean{sum(x[1] for x in rows)/n:>8.3f}{sum(x[2] for x in rows)/n:>8.3f}  {'':<22}{sum(x[4] for x in rows)/n:>7.3f}")
