#!/usr/bin/env python3
"""Final mosaic at 1024 tokens vs. the prompting baseline (1024) and vs. the same choice at 256 tokens.
Per target: mean pair score (LSS; RSS for bonus). Run: $WORK/steering/venv312/bin/python mosaic_report.py"""
import glob
import json
import os
from collections import defaultdict

P = os.path.join(os.environ["WORK"], "steering-benchmark")
CONF = os.path.join(os.environ["WORK"], "steering", "steering-benchmark", "night_configs")


def m(d):
    return d.get("lss", d.get("rss"))


for short, model in (("llama", "Llama-3.1-8B-Instruct"), ("aya", "tiny-aya-global")):
    for tr in ("t2", "t3", "bonus"):
        pairs = {}
        for f in glob.glob(f"{P}/generations/sweep5/{model}/{tr}/mos1024_*/scores.json"):
            pairs.update(json.load(open(f))["by_pair"])
        if not pairs:
            continue
        base = {}
        for f in glob.glob(f"{P}/reports/full-kall/{model}/{tr}/**/full/scores.json", recursive=True):
            base.update(json.load(open(f))["by_pair"])
        chosen = {c["targets"][0]: c["chosen_from"] for c in json.load(open(f"{CONF}/{short}_{tr}_mosaic.json"))}
        by_t, base_t, short_t = defaultdict(list), defaultdict(list), defaultdict(list)
        for p, v in pairs.items():
            t = v["target"]
            by_t[t].append(m(v))
            if p in base:
                base_t[t].append(m(base[p]))
            st, run = chosen[t].split(":")
            sf = f"{P}/generations/{st}/{model}/{tr}/{run}/scores.json"
            if os.path.exists(sf):
                s256 = json.load(open(sf))["by_pair"].get(p)
                if s256:
                    short_t[t].append(m(s256))
        print(f"\n=== {model} | {tr} (mean pair score)")
        print(f"  {'tgt':<5}{'pairs':>6}{'prompt':>8}{'@256':>8}{'@1024':>8}{'vs prompt':>11}  chosen from")
        rows = []
        for t in sorted(by_t):
            mean = lambda x: sum(x) / len(x) if x else float("nan")
            a, b, c = mean(base_t[t]), mean(short_t[t]), mean(by_t[t])
            rows.append((a, b, c))
            print(f"  {t:<5}{len(by_t[t]):>6}{a:>8.3f}{b:>8.3f}{c:>8.3f}{c - a:>+11.3f}  {chosen[t]}")
        n = len(rows)
        print(f"  {'mean':<11}{sum(r[0] for r in rows) / n:>8.3f}{sum(r[1] for r in rows) / n:>8.3f}"
              f"{sum(r[2] for r in rows) / n:>8.3f}{(sum(r[2] for r in rows) - sum(r[0] for r in rows)) / n:>+11.3f}")
