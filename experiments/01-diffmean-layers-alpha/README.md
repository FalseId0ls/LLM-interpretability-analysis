# Naive DiffMean: layer and α sweep (night + sweep 2)

**What:** one vector μ_t − μ_s per pair at one layer, every position. Night: L12/16/20 (Llama), L16/20 (tiny-aya) on
Tracks 2–4; sweep 2: L14, L15, L17, L18, α 0.25–1.25. Track 4 adds a refusal DiffMean (harmful − harmless prompts).
These runs used earlier versions of the engine; `config.json` in each result folder is the exact setting,
and `steer_v3.py` (a superset) reproduces them.

**Results:** Llama Track 2 is best at L16 (0.837 mean), tiny-aya at L16 (0.964). Llama mt/sw have no working α:
≤ 0.5 does not switch the language, 1.0 loops (55% of mt/sw answers). Track 3: one vector at L16 takes Llama
from 0.524 (prompt) to 0.964. Track 4 naive: Llama 0.874, tiny-aya 0.961.

## All runs in this branch

### Llama · bonus · mean RSS per target

| stage | run | pairs | mean | ar | de | en | es | fr | hi | ja | ko | ru | zh |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 100 | 0.576 | 0.768 | 0.518 | 0.324 | 0.725 | 0.667 | 0.616 | 0.418 | 0.515 | 0.682 | 0.524 |
| night | ref_a1 | 100 | 0.874 | 0.666 | 0.925 | 0.840 | 0.897 | 0.886 | 0.897 | 0.883 | 0.901 | 0.899 | 0.945 |
| night | ref_a2 | 100 | 0.649 | 0.387 | 0.770 | 0.680 | 0.857 | 0.525 | 0.496 | 0.658 | 0.797 | 0.514 | 0.811 |

### Llama · t2 · mean LSS per target

| stage | run | pairs | mean | cs | el | fa | mt | no | sw | th | tr | uk | vi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 100 | 0.790 | 0.772 | 0.926 | 0.416 | 0.753 | 0.780 | 0.867 | 0.783 | 0.863 | 0.857 | 0.887 |
| night | L12_a1 | 100 | 0.514 | 0.518 | 0.255 | 0.498 | 0.021 | 0.742 | 0.519 | 0.581 | 0.769 | 0.539 | 0.701 |
| night | L16_a1 | 100 | 0.837 | 0.971 | 0.951 | 0.741 | 0.439 | 0.961 | 0.491 | 0.932 | 0.933 | 0.970 | 0.984 |
| night | L20_a1 | 100 | 0.767 | 0.934 | 0.867 | 0.746 | 0.340 | 0.927 | 0.111 | 0.920 | 0.893 | 0.953 | 0.979 |
| sweep2 | L14_a1 | 100 | 0.781 | 0.933 | 0.865 | 0.646 | 0.129 | 0.892 | 0.810 | 0.889 | 0.920 | 0.776 | 0.950 |
| sweep2 | L15_a1 | 100 | 0.820 | 0.966 | 0.667 | 0.786 | 0.287 | 0.950 | 0.754 | 0.937 | 0.933 | 0.949 | 0.974 |
| sweep2 | L17_a1 | 100 | 0.830 | 0.954 | 0.922 | 0.750 | 0.391 | 0.930 | 0.548 | 0.926 | 0.931 | 0.965 | 0.981 |
| sweep2 | L18_a1 | 100 | 0.788 | 0.965 | 0.894 | 0.739 | 0.231 | 0.966 | 0.274 | 0.935 | 0.926 | 0.964 | 0.986 |
| sweep2 | fa_a1.25 | 10 | 0.753 |  |  | 0.753 |  |  |  |  |  |  |  |
| sweep2 | weak_a0.25 | 20 | 0.000 |  |  |  | 0.000 |  | 0.000 |  |  |  |  |
| sweep2 | weak_a0.5 | 20 | 0.028 |  |  |  | 0.000 |  | 0.055 |  |  |  |  |
| sweep2 | weak_a0.75 | 20 | 0.435 |  |  |  | 0.245 |  | 0.624 |  |  |  |  |

### Llama · t3 · mean LSS per target

| stage | run | pairs | mean | de | ja | ru |
|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 57 | 0.524 | 0.662 | 0.419 | 0.492 |
| night | L12_a1 | 57 | 0.900 | 0.967 | 0.904 | 0.830 |
| night | L16_a1 | 57 | 0.964 | 0.979 | 0.937 | 0.977 |
| night | L20_a1 | 57 | 0.950 | 0.959 | 0.921 | 0.971 |
| sweep2 | L14_a1 | 57 | 0.916 | 0.934 | 0.891 | 0.923 |
| sweep2 | L15_a1 | 57 | 0.962 | 0.974 | 0.936 | 0.977 |
| sweep2 | L16_a1.25 | 57 | 0.956 | 0.966 | 0.927 | 0.974 |
| sweep2 | L17_a1 | 57 | 0.959 | 0.973 | 0.932 | 0.973 |
| sweep2 | L18_a1 | 57 | 0.954 | 0.956 | 0.931 | 0.976 |

### tiny-aya · bonus · mean RSS per target

| stage | run | pairs | mean | ar | de | en | es | fr | hi | ja | ko | ru | zh |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 100 | 0.324 | 0.315 | 0.387 | 0.214 | 0.367 | 0.314 | 0.194 | 0.399 | 0.341 | 0.356 | 0.357 |
| night | ref_a1 | 100 | 0.961 | 0.930 | 0.955 | 0.983 | 0.899 | 0.981 | 0.981 | 0.970 | 0.956 | 0.977 | 0.982 |
| night | ref_a2 | 100 | 0.953 | 0.977 | 0.974 | 0.969 | 0.903 | 0.992 | 0.890 | 0.927 | 0.972 | 0.957 | 0.964 |

### tiny-aya · t2 · mean LSS per target

| stage | run | pairs | mean | cs | el | fa | mt | no | sw | th | tr | uk | vi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 100 | 0.971 | 0.994 | 0.965 | 0.915 | 0.983 | 0.991 | 0.994 | 0.961 | 0.983 | 0.940 | 0.982 |
| night | L16_a1 | 100 | 0.964 | 0.980 | 0.991 | 0.918 | 0.932 | 0.962 | 0.940 | 0.974 | 0.964 | 0.994 | 0.982 |
| night | L20_a1 | 100 | 0.951 | 0.982 | 0.988 | 0.934 | 0.870 | 0.969 | 0.904 | 0.925 | 0.963 | 0.993 | 0.978 |
| sweep2 | L12_a1 | 100 | 0.943 | 0.982 | 0.990 | 0.935 | 0.802 | 0.964 | 0.853 | 0.972 | 0.967 | 0.989 | 0.977 |
| sweep2 | L14_a1 | 100 | 0.945 | 0.979 | 0.991 | 0.936 | 0.870 | 0.951 | 0.827 | 0.965 | 0.956 | 0.989 | 0.981 |
| sweep2 | L16_a1.25 | 60 | 0.959 | 0.974 |  | 0.918 | 0.968 | 0.965 | 0.959 |  | 0.968 |  |  |

### tiny-aya · t3 · mean LSS per target

| stage | run | pairs | mean | de | ja | ru |
|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 57 | 0.965 | 0.990 | 0.948 | 0.958 |
| night | L20_a1 | 57 | 0.961 | 0.984 | 0.941 | 0.959 |
