# Sweep 4: experiments for the problem pairs (results -> generations/sweep4)

| Task | Model | What | Pairs | Tokens |
|---|---|---|---|---|
| 0-3 | Llama | T2 window 16 / window 16 + tail 0.2 / window 8 / window 8 + token trigger, at the official length | -> mt sw el tr (40) | 1024 |
| 4 | Llama | T2 window 4 / 8, layer 14 + window 8 / 16, window 16 + quality vector at L7 / L15, window 8 + trigger | -> mt sw (20) | 256 |
| 5 | Llama | bonus, target en: language alpha 1.25 / 1.5, layer 12 (alpha 1 / 1.25), refusal at L10 | -> en (10) | 256 |
| 6 | Llama | T2 English source alpha 1.25 (+ window 16); source-free "one-vs-rest" vector + window 16 | en->* (10), all (100) | 256 |
| 7, 8 | tiny-aya | source-free "one-vs-rest" vector: T2 at L16, T3 at L20 | 100, 57 | 256 |

New in steer_v4.py: "tail" (strength after the window), "trigger" (full strength again for 16 tokens whenever the model
emits a token typical of the source language or a listed neighbour), "quality" (human FLORES minus the model's own
text in the target language), "mode": "onevsrest" (target minus the mean of all 20 languages; no source needed).

```bash
unzip -o ~/steering_sweep4.zip -d ~/
bash ~/steering_sweep4/prep_sweep4.sh                             # login node; also runs the LID ceiling test
PART=a100 TIME=02:00:00 bash ~/steering_sweep4/submit_sweep4.sh   # separate command; 9 tasks
# results
$WORK/steering/venv312/bin/python ~/steering_sweep4/summarize_sweep.py
$WORK/steering/venv312/bin/python ~/steering_sweep4/report_v3.py --model Llama --track t2 --targets mt sw
cd $WORK/steering/steering-benchmark && HF_HUB_OFFLINE=1 HF_HOME=$WORK/steering/hf_cache $WORK/steering/venv312/bin/python ~/steering_sweep4/halves.py
cat $WORK/steering-benchmark/lid_ceiling.txt
```
