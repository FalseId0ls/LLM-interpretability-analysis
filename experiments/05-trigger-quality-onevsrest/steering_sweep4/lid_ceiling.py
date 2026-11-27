#!/usr/bin/env python3
"""How often does the official LID (fastText >= 0.9, else CJK/Hangul script rule) accept HUMAN text?
FLORES sentences of each language are joined into answer-sized chunks (5 sentences); share accepted = LFS ceiling.
Run from the repo:  cd $WORK/steering/steering-benchmark && HF_HUB_OFFLINE=1 HF_HOME=$WORK/steering/hf_cache \\
                    $WORK/steering/venv312/bin/python ~/steering_sweep4/lid_ceiling.py
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, ".")
import evaluate as E               # the repo's evaluate.py
from steering import languages as L
from steering.io_utils import read_lines

lid, mapping = E.load_lid(), L.flores_to_code()
print(f"{'lang':<6}{'chunks':>7}{'accepted':>10}   most common wrong labels")
for code in L.TRACK_LANGS:
    lines = read_lines(Path("data/train") / f"{code}.txt")
    chunks = [" ".join(lines[i:i + 5]) for i in range(0, min(len(lines), 1000), 5)]
    preds = [E.predict_lang(lid, c, mapping, 0.9) for c in chunks]
    ok = sum(p == code for p in preds) / len(preds)
    wrong = Counter(p for p in preds if p != code).most_common(3)
    print(f"{code:<6}{len(chunks):>7}{ok:>10.3f}   {wrong}")
