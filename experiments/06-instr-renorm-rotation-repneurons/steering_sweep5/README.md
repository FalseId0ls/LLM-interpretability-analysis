# Sweep 5 (night): new methods for the problem pairs + the final mosaic at 1024 tokens

New in steer_v5.py: "instr" (instruction vector, Stolfo et al. 2025: activations WITH minus WITHOUT the baseline
instruction, from FLORES sentences; the instruction is never given at inference), "rep_off" (switch off MLP
neurons that rise at loop onsets, Hiraoka & Inui 2025), "renorm" (keep the hidden-state norm after adding),
"rotate" (norm-preserving rotation toward the DiffMean direction, angular/spherical steering).

| Task | Model | What | Pairs | Tokens |
|---|---|---|---|---|
| 0 | Llama | T2 instruction vector L16 a1 / a2, L12 a1, window-16 DiffMean + instruction vector | -> mt sw | 256 |
| 1 | Llama | bonus -> en: refusal-instruction vector a1 / a2; refusal L10 + English-instruction vector | -> en | 256 |
| 2 | Llama | T2 window 16 + repetition neurons off: middle layers k100 / k300, late layers k100 | -> mt sw el tr | 256 |
| 3, 4 | Llama | T2 renorm; window 16 + renorm; rotation 10 / 20 / 30 degrees; window 16 + rotation 20 | -> mt sw el tr | 256 |
| 5, 6 | Llama, tiny-aya | T2 fa: contrast Dari beta 1 (+ vocabulary delta 1) (+ window 16 for Llama) | -> fa | 256 |
| 7-19 | both | final mosaic (best variant per target, chosen on the 256-token runs) for T2, T3, bonus | all | 1024 |

```bash
unzip -o ~/steering_sweep5.zip -d ~/
bash ~/steering_sweep5/prep_sweep5.sh        # login node, seconds
bash ~/steering_sweep5/submit_sweep5.sh      # separate command; 20 tasks on a100
# morning
$WORK/steering/venv312/bin/python ~/steering_sweep5/mosaic_report.py          # final mosaic @1024 vs prompt, per target
$WORK/steering/venv312/bin/python ~/steering_sweep5/report_v3.py --model Llama --track t2 --targets mt sw
$WORK/steering/venv312/bin/python ~/steering_sweep5/report_v3.py --model Llama --track t2 --targets mt sw el tr
$WORK/steering/venv312/bin/python ~/steering_sweep5/summarize_sweep.py
```
