# Sweep 6 (night): two new steering families for the remaining problem pairs, the third criterion, a held-out test

Three Slurm arrays, all on a100 (3 h limit per task, each task well under 2 h):

## 1. `sweep6.sbatch`: new interventions on the problem targets (256 tokens, validation questions, like sweeps 2-5)

New in `steer_v6.py`:

* `"act"`: **Linear-AcT** (Rodriguez et al., ICLR 2025, "Controlling Language and Diffusion Models by Transporting
  Activations"). Instead of adding the same vector to every token (DiffMean), every coordinate is transported from the
  source-language distribution to the target-language one: `T(x) = mu_t + (sigma_t / sigma_s) * (x - mu_s)`,
  `x' = x + lam * (T(x) - x)`, lam in [0, 1]. Means and standard deviations from the same 200 FLORES sentences.
  Coordinates further than `clip * sigma_s` (4) from `mu_s` are left alone, so the massive BOS activations (probably
  part of why the sweep-5 rotations failed) are not touched; the variance ratio is clamped to [1/2, 2].
* `"lape"`: **language-specific neurons** found with LAPE (Tang et al., ACL 2024) over the 20 track languages
  (FLORES, MLP gate > 0; filter 95th percentile, lowest-entropy top 1 % / 5 %), then **language arithmetics**
  (Gurgurov et al., IJCNLP-AACL 2025, analysed on Llama-3.1-8B): add each target-language neuron's mean activation
  (`add`), and also set the source-language neurons to 0 (`arith`). This acts on individual MLP neurons (mostly in late layers
  for Llama-3.1), not on the whole residual stream.
* `--skip-missing-sources` (held-out question sets that do not cover every source language).

| Task | Model | Configs | Pairs |
|---|---|---|---|
| 0 | Llama | AcT L16 lam 1 / lam 0.5 / lam 1 + window 16 / L12+L16 lam 0.5 | -> mt sw el tr (40 each) |
| 1 | tiny-aya | AcT L16 lam 1 / lam 0.5 | -> sw tr mt fa |
| 2 | Llama | LAPE add / arith / arith top 5 % / arith scale 0.5 / window-16 DiffMean + arith | -> mt sw el tr |
| 3 | tiny-aya | LAPE arith / contrast L16 b0.5 + arith scale 0.5 | -> sw tr mt |
| 4 | Llama | bonus: same-language pairs refusal x1.25 at L10 / L14; target en with projection steering (alpha 1 / 1.5) + refusal L14 | x_to_x, ->en |
| 5 | tiny-aya | bonus: same-language pairs refusal x1.25 / x1.5 | x_to_x |

## 2. `lq.sbatch`: the third official criterion (language quality), no generation

The final score will be the harmonic mean of three criteria (language, relevance, **language quality**); the released
`evaluate.py` has only the first two. `evaluate_lq.py` adds a Qwen3-8B judge (0/1/2, same judge model and rating format
as the official OR judge) that rates only fluency and grammaticality in the target language, and computes
`H3 = 3 / (1/LFS + 1/OR + 1/LQ)`. It is run on the final mosaic @1024 and on the prompting baselines (plus a few
alternatives), to see whether steering costs fluency that LFS and OR do not see. Our prompt is a guess at the
organisers' criterion: use it to compare systems, not as their number.

## 3. `heldout.sbatch`: does the mosaic generalise to unseen questions?

Every choice in the mosaic was made on the 70 validation questions. The held-out set is the monolingual part of the
**Language Confusion Benchmark** (Marchisio et al., EMNLP 2024; github.com/for-ai/language-confusion): 40 prompts per
language for the 10 high-resource sources plus tr and vi (`data/lcb/`, built by `prep_sweep6.sh`). Tasks 0-5: prompting
baseline (vLLM, exactly like `run_baseline.py`); tasks 6-13: the final mosaic, 1024 tokens; scored with the official
LFS + OR (bonus: RR) scorers.

## Commands

```bash
unzip -o ~/steering_sweep6.zip -d ~/
bash ~/steering_sweep6/prep_sweep6.sh          # login node, ~1 min (clones the LCB repo, builds data/lcb)
bash ~/steering_sweep6/submit_sweep6.sh        # separate command: 3 arrays, 26 tasks on a100
#    one array only:  bash ~/steering_sweep6/submit_sweep6.sh heldout     (sweep6 | lq | heldout)
squeue -u $USER -r                         # status

# morning
$WORK/steering/venv312/bin/python ~/steering_sweep6/reports_v6.py      # (0) new methods vs mosaic variant, (1) LQ/H3, (2) held-out, (3) bonus
$WORK/steering/venv312/bin/python ~/steering_sweep6/summarize_sweep.py # per-target best over all stages incl. sweep6
$WORK/steering/venv312/bin/python ~/steering_sweep6/report_v3.py --model Llama --track t2 --targets mt sw el tr

# results to download
cd $WORK/steering-benchmark && tar czf ~/steering_sweep6_results.tgz generations/sweep6 generations/heldout \
    $(find generations -type d -name lq) logs/steering-sweep6-* logs/steering-lq-* logs/steering-heldout-*
```
