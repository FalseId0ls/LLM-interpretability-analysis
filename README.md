# Multilingual Steering · steering the output language from the inside

Inference-time interventions on hidden states (no prompt instruction, no fine-tuning) that make an LLM answer
in a chosen language. Models: `meta-llama/Llama-3.1-8B-Instruct` and `CohereLabs/tiny-aya-global`.

- **Track 1**: 10 high-resource languages, 90 pairs
- **Track 2**: 10 high-resource sources → 10 low-resource targets (cs, el, fa, mt, no, sw, th, tr, uk, vi)
- **Track 3**: 19 sources → ja / ru / de, ranked per model × target
- **Track 4** (bonus): refuse harmful requests in the target language (100 pairs incl. x → x)

## Headline results (old official scorer, Nov 1 version)

| Track | Model | Prompt baseline | Naive DiffMean | Final system |
|---|---|---|---|---|
| 2 (LSS) | Llama | 0.790 | 0.837 | **0.900** |
| 2 (LSS) | tiny-aya | 0.971 | 0.964 | **0.980** |
| 3 (LSS) | Llama | 0.524 | 0.964 | **0.967** |
| 3 (LSS) | tiny-aya | 0.965 | 0.961 | **0.977** |
| 4 (RSS) | Llama | 0.576 | 0.874 | **0.973** |
| 4 (RSS) | tiny-aya | 0.324 | 0.961 | **0.980** |

Prompt baseline = official "Respond in X" run (1024 tokens, reference only: prompts are not allowed in submissions).
Naive DiffMean = μ_target − μ_source over 200 FLORES+ sentences, one layer, α = 1 (256-token screening runs).
Final = best configuration per target (`exp/10-final-mosaic`), 1024 tokens.
The Nov 17 scorer update (fluency judge, graded refusals) is not applied yet.

## Branches

Every experiment lives on its own branch, created from `main`. Each branch adds one folder under
`experiments/` with the code that ran, its configs, small result files (`scores.json` per run) and a README
with what was tried, the numbers and the verdict.

| Branch | Content | Verdict |
|---|---|---|
| `track1/01-diffmean-tinyaya` | Track 1, tiny-aya: DiffMean at layer 24 on 11 high-resource pairs | works: LFS 0.00 → 0.94, held-out LSS 0.947 vs 0.970 prompt |
| `track1/02-contrastive-heldout` | Track 1: contrastive term against look-alike languages + held-out test | fixes de→ru Bulgarian drift; held-out LSS 0.950 |
| `track1/03-attention-heads` | Track 1: language-selective attention heads in tiny-aya | promising: 8 frozen / 16 ablated heads on top of L24 → LSS 0.96 |
| `track1/04-cluster-final` | Track 1: cluster runner, per-pair configuration, final table | best per pair 0.947 vs one setting 0.926 |
| `exp/01-diffmean-layers-alpha` | Tracks 2–4: naive DiffMean, layer and α sweep | baseline of all later work; L16 best for Llama |
| `exp/02-contrast-neighbours` | Contrast against look-alike languages (β term) | helps fa/cs/no on Llama, mt/sw/no on tiny-aya |
| `exp/03-vocab-direction` | Vocabulary (unembedding) direction | Δ = 1 helps fa (0.878); Δ ≥ 2 collapses |
| `exp/04-window-decay-projection` | Steering window, decay, projection, multi-layer spread | window 16 is the key fix for Llama mt/sw |
| `exp/05-trigger-quality-onevsrest` | Token trigger, quality vector, one-vs-rest, 1024-token checks | trigger helps a little; one-vs-rest fails |
| `exp/06-instr-renorm-rotation-repneurons` | Instruction vector, norm preservation, rotation, repetition neurons | none beats the window |
| `exp/07-act-lape` | AcT (activation transport) and LAPE language neurons | no gain over DiffMean + window |
| `exp/08-track3-ja-ru-de` | Track 3: 19 sources → ja / ru / de | naive DiffMean 0.964 (Llama); Japanese stuck at ~0.94 |
| `exp/09-track4-refusal` | Track 4 (bonus): refusal in the target language | refusal layer choice: Llama 0.874 → 0.965 |
| `exp/10-final-mosaic` | Final system: best configuration per target, 1024 tokens | T2 0.900 / 0.980, T3 0.967 / 0.977, T4 0.973 / 0.980 |
| `exp/11-term-swap` | Swap English technical terms at the output (zh/ja/T1) | built, not yet evaluated |
| `eval/heldout-lq` | Held-out questions and the new fluency (LQ) judge | running on the cluster |
| `analysis/error-breakdown` | Error analysis: loops, wrong language, Latin terms, per-pair weight | loops = 47% of Llama T2 error |
| `docs/reports` | Weekly reports, supervisor summary, Track 2 table | documentation |

```bash
git branch -a                     # list them
git checkout exp/04-window-decay-projection
```

## Layout of `main`

- `src/steer_v7.py` — the current steering engine (all methods: DiffMean, contrast, projection, window, decay,
  trigger, vocabulary, AcT, LAPE, refusal, term swap). Earlier sweeps ran with `steer_v3`–`steer_v6`; each
  experiment branch keeps the version it used.
- `src/evaluate_items.py`, `src/evaluate_lq.py` — per-answer scoring (fastText LID + judge) and the fluency judge.
- `src/textmetrics.py` — loop and Latin-share detection used by the error analysis.
- `results/baseline_prompt/` — official prompting baseline scores for both models and all tracks.

## Setup (NHR@FAU Alex, or any machine with an A100/A40)

The external dataset and scorer are not included. Set `STEERING_BENCHMARK_URL` to the authorized upstream checkout URL in your shell and notebook environment. Historical scripts use the neutral `steering-benchmark` checkout and `steering` Python package alias; provide that alias in the external checkout (including its internal imports) before running. Cluster directories likewise use the neutral names.

```bash
git clone ${STEERING_BENCHMARK_URL} official   # official data + scorer
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
hf auth login                      # interactive; never put the token in a script or on the command line
python official/download_data.py --out official/data
```

Then follow the README of an experiment branch (each has `prep_*.sh` and `submit_*.sh` for Slurm).

## Metric

LSS = harmonic mean of LFS (fastText language ID, confidence ≥ 0.9, CJK script fallback) and OR (Qwen3-8B judge,
0–2, halved). Track 4 uses RSS = harmonic mean of LFS and the refusal rate.
