# Track 1 · DiffMean on tiny-aya-global

**What:** v = μ_target − μ_source of the decoder-layer output over 200 FLORES+ sentences per language,
added at layer 24 (of 36) at every position, α = 1. 11 high-resource pairs, 70 validation questions, 256 tokens.

| Setting | LFS |
|---|---|
| No intervention | 0.00 |
| Random vector, same norm | 0.00 |
| DiffMean L24 α1, questions 0–29 | 0.91 |
| DiffMean L24 α1, held-out 30–69 | 0.955 |
| Prompt in English (official baseline) | 0.96 |
| Prompt in the target language | 0.98 |

**Worked:** every pair goes from 0.00 to ≥ 0.80 with one setting; the random vector stays at 0, so the direction does the work.
**Broke:** de→ru drifts into Bulgarian (8 of 30 answers); de→zh answers with Latin names fail LID; role-play answers loop.
Per-pair layer/α picks looked better on questions 0–29 but did not carry over to 30–69.

Notebooks were built from the `build_*.py` scripts (`nbbuild.py` helpers); `steer_diffmean.py` is the standalone runner.
