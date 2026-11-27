# Progress update: Tracks 2, 3 and 4 (2026-11-23)

Steering beats the prompting baseline on every track for Llama-3.1-8B-Instruct and matches or slightly beats it for
tiny-aya-global. Final per-target configurations add +0.11 (T2), +0.44 (T3) and +0.40 (T4) over the prompt for
Llama, and +0.01, +0.01 and +0.66 for tiny-aya. All scores: old scorer (Nov 1).

## Track 2
Final 0.900 (Llama) vs 0.790 prompt and 0.837 naive DiffMean; tiny-aya 0.980 vs 0.971 / 0.964.
Llama beats the prompt on 8 of 10 targets; mt (0.593 vs 0.753) and sw (0.772 vs 0.867) stay below.
Worked: steering window (mt 0.439 → 0.641, sw 0.491 → 0.818), token trigger (0.645 / 0.848), contrast against
neighbours (fa 0.741 → 0.816), small vocabulary direction (fa 0.878). Did not work: projection, rotation,
instruction vector, one-vs-rest, repetition-neuron ablation, AcT, LAPE.

## Track 3
Naive DiffMean solves Llama (0.524 → 0.964; final 0.967). tiny-aya 0.965 → 0.977 via ru contrast vs bg/uk.
Japanese is the weakest cell for both models (0.940 / 0.954); no variant moved it more than 0.01.

## Track 4
Llama 0.576 → 0.973, tiny-aya 0.324 → 0.980. The refusal layer matters most (Llama L10: 0.965); the refusal vector
must stay on for the whole answer. Open: ko→en 0.386 (choose the refusal layer per pair).

## Next
Rescore with the Nov 17 scorer; windows + trigger on Track 3; per-pair refusal layer; term swap and held-out test.
