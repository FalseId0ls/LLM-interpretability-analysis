#!/usr/bin/env python3
"""Term-swap results: LFS / OR / LSS and Latin share per config, plus base-vs-swap examples for the same question.
$WORK/steering/venv312/bin/python ~/steering_swap/swap_report.py"""
import glob
import json
import os
from collections import defaultdict

G = os.path.join(os.environ["WORK"], "steering-benchmark", "generations", "swap")


def latin(t):
    a = [c for c in t if c.isalpha()]
    return sum("a" <= c.lower() <= "z" for c in a) / len(a) if a else 0.0


for d in sorted(glob.glob(f"{G}/*/*")):
    model, track = d.split("/")[-2:]
    print(f"=== {model} {track}")
    print(f"  {'config':<16}{'LFS':>7}{'OR':>7}{'LSS':>7}{'mixed 10-50%':>14}{'Latin >50%':>12}")
    outs = {}
    for run in sorted(glob.glob(f"{d}/*/")):
        name = run.rstrip("/").split("/")[-1]
        sc = f"{run}scores.json"
        o = json.load(open(sc))["overall"] if os.path.exists(sc) else {}
        ans = {}
        for f in glob.glob(f"{run}*_to_*.json"):
            r = json.load(open(f))
            for x in r["results"]:
                ans[(r["source_language"], r["target_language"], x["question_idx"])] = x["output"]
        outs[name] = ans
        ls = [latin(t) for t in ans.values()] or [0]
        print(f"  {name:<16}{o.get('lfs', float('nan')):>7.3f}{o.get('or', float('nan')):>7.3f}{o.get('lss', float('nan')):>7.3f}"
              f"{100 * sum(0.1 <= x <= 0.5 for x in ls) / len(ls):>13.1f}%{100 * sum(x > 0.5 for x in ls) / len(ls):>11.1f}%")
    base = [n for n in outs if n.endswith("_base")]
    if not base:
        continue
    b = outs[base[0]]
    for n, ans in outs.items():
        if n == base[0]:
            continue
        diff = [k for k in ans if k in b and ans[k] != b[k] and latin(b[k]) >= 0.05]
        print(f"  {n}: {len(diff)} answers changed among those with Latin in the base answer; examples:")
        for k in diff[:3]:
            i = next((j for j, (p, q) in enumerate(zip(b[k], ans[k])) if p != q), 0)
            print(f"    {k[0]}->{k[1]} q{k[2]}\n      base: …{b[k][max(0, i - 40):i + 60]!r}\n      swap: …{ans[k][max(0, i - 40):i + 60]!r}")
