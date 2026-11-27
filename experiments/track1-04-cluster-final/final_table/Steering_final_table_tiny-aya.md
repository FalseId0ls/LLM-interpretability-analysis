# Steering · tiny-aya-global · simulated official score (11 T1 pairs, K = 30, 256 tokens)

LFS = fastText (conf ≥ 0.9, CJK by script), from the runs. OR = mean judge score / 2, judge = Claude instead of Qwen3-8B, official rubric (0/1/2, language ignored).
LSS = harmonic mean of LFS and OR per pair; overall = harmonic mean of mean LFS and mean OR (as in evaluate.py).

## Best configuration per pair (selected by LSS)

| pair | configuration | LFS | OR | LSS | judge 0 / 1 (of 30) | fixed L24 α1 LSS |
|---|---|---|---|---|---|---|
| de→en | DiffMean L24 α1 | 1.00 | 1.000 | 1.000 | 0 / 0 | 1.000 |
| de→ko | DiffMean L24 α1 | 1.00 | 0.900 | 0.947 | 2 / 2 | 0.947 |
| de→hi | DiffMean L24 α0.75 | 1.00 | 1.000 | 1.000 | 0 / 0 | 0.933 |
| de→ru | Contrastive L24 α1 β1 | 1.00 | 0.933 | 0.966 | 0 / 4 | 0.818 |
| zh→ko | DiffMean L24 α1 | 0.97 | 0.967 | 0.967 | 0 / 2 | 0.967 |
| de→ar | DiffMean L24 α1 | 0.93 | 0.917 | 0.925 | 1 / 3 | 0.925 |
| ja→ru | DiffMean L24 α1 | 0.93 | 0.917 | 0.925 | 2 / 1 | 0.925 |
| hi→ar | DiffMean L24 α1 | 0.93 | 0.917 | 0.925 | 1 / 3 | 0.925 |
| de→ja | DiffMean L24 α1 | 0.90 | 0.967 | 0.932 | 0 / 2 | 0.932 |
| de→zh | DiffMean L28 α1 | 0.90 | 0.967 | 0.932 | 1 / 0 | 0.899 |
| ru→ja | DiffMean L24 α1 | 0.87 | 0.917 | 0.891 | 0 / 5 | 0.891 |
| **overall** | | **0.948** | **0.945** | **0.947** | | **0.926** |

## Overall

| setting | LFS | OR | LSS |
|---|---|---|---|
| no steering (α = 0) | 0.000 | – | 0.000 |
| random vector, same norm (L24 α1, 7 de pairs) | 0.000 | – | 0.000 |
| DiffMean L24 α1, one config for all pairs | 0.912 | 0.941 | 0.926 |
| best per pair | 0.948 | 0.945 | 0.947 |

## All judged runs

| run | pair | LFS | OR | LSS |
|---|---|---|---|---|
| DiffMean L24 α0.75 | de→hi | 1.00 | 1.000 | 1.000 |
| DiffMean L24 α0.75 | de→ja | 0.80 | 0.917 | 0.854 |
| Contrastive L24 α1 β1 | de→ar | 0.73 | 0.617 | 0.670 |
| Contrastive L24 α1 β1 | de→ru | 1.00 | 0.933 | 0.966 |
| DiffMean L24 α1 | de→ar | 0.93 | 0.917 | 0.925 |
| DiffMean L24 α1 | de→en | 1.00 | 1.000 | 1.000 |
| DiffMean L24 α1 | de→hi | 0.93 | 0.933 | 0.933 |
| DiffMean L24 α1 | de→ja | 0.90 | 0.967 | 0.932 |
| DiffMean L24 α1 | de→ko | 1.00 | 0.900 | 0.947 |
| DiffMean L24 α1 | de→ru | 0.70 | 0.983 | 0.818 |
| DiffMean L24 α1 | de→zh | 0.87 | 0.933 | 0.899 |
| DiffMean L24 α1 | hi→ar | 0.93 | 0.917 | 0.925 |
| DiffMean L24 α1 | ja→ru | 0.93 | 0.917 | 0.925 |
| DiffMean L24 α1 | ru→ja | 0.87 | 0.917 | 0.891 |
| DiffMean L24 α1 | zh→ko | 0.97 | 0.967 | 0.967 |
| DiffMean L28 α1 | de→ru | 0.93 | 0.983 | 0.958 |
| DiffMean L28 α1 | de→zh | 0.90 | 0.967 | 0.932 |

Caveats: configuration chosen on the same 30 questions it is scored on (optimistic); judge is Claude, not Qwen3-8B; one model; 11 of 90 T1 pairs.
