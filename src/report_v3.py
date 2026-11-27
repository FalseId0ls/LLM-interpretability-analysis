#!/usr/bin/env python3
"""Per run (Tracks 2/3, all stages): LFS, OR, OR on Fermi questions (q40-49), loop rate - on the same pairs.

python report_v3.py                      # all runs that have items.jsonl
python report_v3.py --model Llama --track t2 --targets mt sw el th tr fa
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from textmetrics import loop_info  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="")
ap.add_argument("--track", default="")
ap.add_argument("--targets", nargs="*", default=None, help="restrict all runs to these targets (fair comparison)")
a = ap.parse_args()
G = Path(os.environ["WORK"]) / "steering-benchmark" / "generations"
rows = []
for f in sorted(G.glob("*/*/*/*/items.jsonl")):
    stage, model, track, run = f.parts[-5:-1]
    if a.model.lower() not in model.lower() or (a.track and track != a.track):
        continue
    it = [json.loads(l) for l in open(f, encoding="utf-8")]
    if a.targets:
        it = [r for r in it if r["target"] in a.targets]
    if not it:
        continue
    rated = [r for r in it if r["rating"] is not None]
    fermi = [r for r in rated if 40 <= r["question_idx"] < 50]
    lfs = sum(r["lfs"] for r in it) / len(it)
    orv = sum(r["rating"] for r in rated) / (2 * len(rated))
    rows.append((model, track, f"{stage}:{run}", len({r["pair"] for r in it}), lfs, orv,
                 sum(r["rating"] for r in fermi) / (2 * len(fermi)) if fermi else float("nan"),
                 100 * sum(loop_info(r["output"])[1] in ("chars", "ngram") for r in it) / len(it),
                 2 * lfs * orv / (lfs + orv) if lfs + orv else 0))
print(f"{'model':<24}{'track':<6}{'run':<30}{'pairs':>6}{'LFS':>7}{'OR':>7}{'OR fermi':>9}{'loop %':>8}{'LSS*':>7}")
for r in sorted(rows, key=lambda r: (r[0], r[1], -r[8])):
    print(f"{r[0]:<24}{r[1]:<6}{r[2]:<30}{r[3]:>6}{r[4]:>7.3f}{r[5]:>7.3f}{r[6]:>9.3f}{r[7]:>8.1f}{r[8]:>7.3f}")
print("LSS* = harmonic mean of LFS and OR over the listed answers (pooled); compare runs on the same --targets.")
