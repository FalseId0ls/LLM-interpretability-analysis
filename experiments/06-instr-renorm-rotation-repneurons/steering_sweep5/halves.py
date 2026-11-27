#!/usr/bin/env python3
"""Does the language hold to the end of long answers? Official LID on the first and the second half of every answer.
cd $WORK/steering/steering-benchmark && HF_HUB_OFFLINE=1 HF_HOME=$WORK/steering/hf_cache $WORK/steering/venv312/bin/python ~/steering_sweep4/halves.py
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, ".")
import evaluate as E
from steering import languages as L

G = Path(os.environ["WORK"]) / "steering-benchmark" / "generations"
M = "Llama-3.1-8B-Instruct"
RUNS = [("prompt, 1024 tok", G / "full-kall" / M / "t2" / "english"),
        ("L16 full, 256 tok", G / "night" / M / "t2" / "L16_a1"),
        ("win16, 256 tok", G / "sweep3" / M / "t2" / "win16")] + \
       [(f"{p.name}, 1024 tok", p) for p in sorted((G / "sweep4" / M / "t2").glob("L_*"))] + \
       [(f"mosaic {p.name}, 1024 tok", p) for p in sorted((G / "sweep5" / M / "t2").glob("mos1024_*"))]
TARGETS = ["mt", "sw", "el", "tr"]
lid, mapping = E.load_lid(), L.flores_to_code()
print(f"{'run':<28}" + "".join(f"{t:>14}" for t in TARGETS) + "      (LFS first half / second half)")
for name, d in RUNS:
    cells = []
    for t in TARGETS:
        a = b = n = 0
        for f in d.glob(f"*_to_{t}.json"):
            for r in json.loads(f.read_text(encoding="utf-8"))["results"]:
                o = r["output"]
                h = len(o) // 2
                a += E.predict_lang(lid, o[:h], mapping, 0.9) == t
                b += E.predict_lang(lid, o[h:], mapping, 0.9) == t
                n += 1
        cells.append(f"{a / n:.2f}/{b / n:.2f}" if n else "-")
    print(f"{name:<28}" + "".join(f"{c:>14}" for c in cells))
