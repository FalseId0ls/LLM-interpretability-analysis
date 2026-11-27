# AcT and LAPE (sweep 6)

**AcT (activation transport):** per neuron, h' = h + λ[(μ_t − μ_s) + (σ_t/σ_s − 1)(h − μ_s)], ratio clipped to
[1/2, 2], neurons beyond 4σ untouched. **LAPE:** language-specific neurons by activation entropy (Tang et al.);
add the target neurons' mean activation, or also zero the source neurons ("arith").

| Llama setting | mt | sw |
|---|---|---|
| DiffMean window 16 (reference) | 0.641 | 0.818 |
| AcT λ1 + window 16 | 0.643 | 0.794 |
| AcT λ0.5 | 0.000 | 0.065 |
| LAPE arith top 5% | 0.197 | 0.544 |
| Window 16 + LAPE arith | 0.651 | 0.743 |

**Verdict:** weak AcT does not switch the language; strong AcT ≈ DiffMean. LAPE alone is much weaker. Same on tiny-aya.
Raw generations stayed on the cluster; `results.md` has the per-target table. The package also contains the
held-out and LQ-judge jobs (see `eval/heldout-lq`).
