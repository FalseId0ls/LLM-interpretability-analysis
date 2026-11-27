#!/usr/bin/env python3
"""Held-out questions from the Language Confusion Benchmark (Marchisio et al., EMNLP 2024; github.com/for-ai/language-confusion).

Uses the monolingual prompts only: every CSV under test_sets/ whose prompts are written in the file's language
(checked with the official LID), so the cross-lingual files (English prompts asking for another language) drop out.
Writes data/lcb/<lang>.txt (one prompt per line, newlines flattened) for the track languages it finds.

cd $WORK/steering/steering-benchmark && HF_HUB_OFFLINE=1 HF_HOME=$WORK/steering/hf_cache \\
    $WORK/steering/venv312/bin/python ~/steering_sweep6/make_lcb_questions.py --lcb-dir ~/lcb/test_sets --per-lang 40
"""
import argparse
import csv
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, ".")
import evaluate as E
from steering import languages as L

csv.field_size_limit(10 ** 8)
ap = argparse.ArgumentParser()
ap.add_argument("--lcb-dir", type=Path, required=True)
ap.add_argument("--out", type=Path, default=Path("data/lcb"))
ap.add_argument("--per-lang", type=int, default=40)
ap.add_argument("--max-chars", type=int, default=600)
a = ap.parse_args()

lid, mapping = E.load_lid(), L.flores_to_code()
codes = set(L.TRACK_LANGS)
pool = defaultdict(list)
mono = a.lcb_dir / "monolingual"           # crosslingual/ = English prompts asking for another language: not used
files = sorted((mono if mono.is_dir() else a.lcb_dir).rglob("*.csv"))
print(f"{len(files)} csv files under {a.lcb_dir}")
for f in files:
    with open(f, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "prompt" not in rows[0]:
        print(f"  skip {f} (no prompt column)")
        continue
    lang = (rows[0].get("language") or "").strip().lower()
    if lang not in codes:
        toks = [t for t in re.split(r"[^a-z]+", f.stem.lower()) if t in codes]
        lang = toks[-1] if toks else ""
    if lang not in codes:
        print(f"  skip {f} (language not recognised)")
        continue
    kept = 0
    for r in rows:
        q = " ".join(str(r["prompt"]).split())
        if not q or len(q) > a.max_chars:
            continue
        if E.predict_lang(lid, q, mapping, 0.5) != lang:      # monolingual = prompt written in the file's language
            continue
        pool[lang].append((f.parent.name + "/" + f.stem, q))
        kept += 1
    print(f"  {f.relative_to(a.lcb_dir)}: {lang}, kept {kept}/{len(rows)}")

a.out.mkdir(parents=True, exist_ok=True)
rng = random.Random(0)
for lang, items in sorted(pool.items()):
    seen, uniq = set(), []
    for src, q in items:
        if q not in seen:
            seen.add(q)
            uniq.append(q)
    rng.shuffle(uniq)
    sel = uniq[:a.per_lang]
    (a.out / f"{lang}.txt").write_text("\n".join(sel) + "\n", encoding="utf-8")
    print(f"{lang}: {len(sel)} prompts (pool {len(uniq)})")
missing = sorted(set(L.HIGH) - set(pool))
print("high-resource languages without prompts:", missing or "none")
