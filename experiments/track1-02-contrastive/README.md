# Track 1 · contrastive vector and held-out test

**What:** v = (μ_t − μ_s) + β · (μ_t − μ_N), N = look-alike languages (bg, uk for ru; fa for ar; zh for ja; ja for zh; en for ko).

| Measure | DiffMean | Contrastive (β = 1) |
|---|---|---|
| de→ru LFS, all 70 questions | 0.80 | 0.99 |
| de→ru answers in Bulgarian | 8 / 30 | 0 / 30 |
| de→ar LFS | 0.93 | 0.73 |
| 11-pair LSS, held-out 30–69 (contrastive for ru only) | 0.947 | 0.950 |
| Prompt in the target language, held-out | 0.970 | |

**Worked:** close neighbours (bg/uk for ru) — the Bulgarian drift disappears, also on new questions.
**Broke:** far neighbours only lengthen the vector (de→ar degenerates, 11/30); β = 2 breaks most pairs;
stray words from other scripts appear in 14/30 Russian answers (LID does not see it).
`heldout/` has the held-out table (questions 30–69, never used for selection) and the scripts that built it.
