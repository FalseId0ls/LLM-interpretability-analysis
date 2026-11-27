# Sweep 3: fewer loops, closer neighbours, less English, ja Latin script (results -> generations/sweep3)

New in steer_v3.py (per config): "window": N (steer the prompt + first N generated tokens), "decay": {"steps", "floor"},
"mode": "project" (set the coordinates along the language axes to the target mean instead of adding),
"extra": [{"against", "frac", "alpha"}] (an additional "away from language X" vector at a late layer).

| Task | Model | Track | Pairs | Configs |
|---|---|---|---|---|
| 0 | Llama | T2 | mt sw el th tr fa (60) | L16 with window 16 / 32 / 64 |
| 1 | Llama | T2 | same | decay over 64 / 128 tokens to 0.3; projection at L16 |
| 2 | Llama | T2 | same | projection + neighbours (it / Tswana / Dari); alpha 0.4 on L12-14-16 and L14-16-18; projection + window 32 |
| 3 | tiny-aya | T2 | sw mt no tr cs fa vi (70) | contrast beta 0.25 / 1 (vi: vs English, new); projection + neighbours; contrast + window 32; en-source pairs with alpha 1.25 |
| 4 | tiny-aya | T3 | ja, de (19 each) | ja: contrast zh+en, "away from en" 0.25 / 0.5 at 80 % depth, projection; de: contrast en |
| 5 | Llama | T3 | ja, de | same as 4 + ja window 32 |
| 6 | tiny-aya | bonus | ja zh hi ko (40); de es fr (30) | refusal at 50 % with window 16 / 32 / decay 64 (loops); contrast en for de/es/fr |
| 7 | Llama | bonus | de es fr; ar en fr | refusal L10 + contrast en; refusal L10 + window 32 |

```bash
unzip -o ~/steering_sweep3.zip -d ~/
bash ~/steering_sweep3/prep_sweep3.sh        # login node, seconds
bash ~/steering_sweep3/submit_sweep3.sh      # separate command; 8 tasks, ~1-2 h each on a40
# results
$WORK/steering/venv312/bin/python ~/steering_sweep3/summarize_sweep.py                       # per target vs prompt, all stages
$WORK/steering/venv312/bin/python ~/steering_sweep3/report_v3.py --model Llama --track t2 --targets mt sw el th tr fa
$WORK/steering/venv312/bin/python ~/steering_sweep3/report_v3.py --model aya --track t3 --targets ja      # LFS, OR, OR on Fermi, loops
```
