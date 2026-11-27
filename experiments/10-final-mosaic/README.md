# Final system: best configuration per target (1024 tokens)

`configs/*_mosaic.json` lists one configuration per target with `chosen_from` (the screening run it came from);
`build_mosaic.py` builds them from all screening results. Results (`mos1024_*`) are the full-length re-runs.

| Track | Model | Prompt | Naive DiffMean | Final |
|---|---|---|---|---|
| 2 | Llama | 0.790 | 0.837 | 0.900 |
| 2 | tiny-aya | 0.971 | 0.964 | 0.980 |
| 3 | Llama | 0.524 | 0.964 | 0.967 |
| 3 | tiny-aya | 0.965 | 0.961 | 0.977 |
| 4 | Llama | 0.576 | 0.874 | 0.973 |
| 4 | tiny-aya | 0.324 | 0.961 | 0.980 |

Llama Track 2 stays below the prompt only on mt (0.593 vs 0.753) and sw (0.772 vs 0.867).
Open question to the organisers: can a submission choose its configuration per language pair?

## All runs in this branch

### Llama · bonus · mean RSS per target

| stage | run | pairs | mean | ar | de | en | es | fr | hi | ja | ko | ru | zh |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 100 | 0.576 | 0.768 | 0.518 | 0.324 | 0.725 | 0.667 | 0.616 | 0.418 | 0.515 | 0.682 | 0.524 |
| sweep5 | mos1024_A | 50 | 0.955 | 0.960 | 0.993 | 0.885 | 0.961 | 0.978 |  |  |  |  |  |
| sweep5 | mos1024_B | 50 | 0.992 |  |  |  |  |  | 0.997 | 0.999 | 0.991 | 0.976 | 0.994 |

### Llama · t2 · mean LSS per target

| stage | run | pairs | mean | cs | el | fa | mt | no | sw | th | tr | uk | vi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 100 | 0.790 | 0.772 | 0.926 | 0.416 | 0.753 | 0.780 | 0.867 | 0.783 | 0.863 | 0.857 | 0.887 |
| sweep5 | mos1024_A | 30 | 0.931 | 0.976 | 0.967 | 0.849 |  |  |  |  |  |  |  |
| sweep5 | mos1024_B | 30 | 0.780 |  |  |  | 0.593 | 0.974 | 0.772 |  |  |  |  |
| sweep5 | mos1024_C | 20 | 0.956 |  |  |  |  |  |  | 0.965 | 0.947 |  |  |
| sweep5 | mos1024_D | 20 | 0.977 |  |  |  |  |  |  |  |  | 0.965 | 0.989 |

### Llama · t3 · mean LSS per target

| stage | run | pairs | mean | de | ja | ru |
|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 57 | 0.524 | 0.662 | 0.419 | 0.492 |
| sweep5 | mos1024_A | 19 | 0.940 |  | 0.940 |  |
| sweep5 | mos1024_B | 19 | 0.981 |  |  | 0.981 |
| sweep5 | mos1024_C | 19 | 0.980 | 0.980 |  |  |

### tiny-aya · bonus · mean RSS per target

| stage | run | pairs | mean | ar | de | en | es | fr | hi | ja | ko | ru | zh |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 100 | 0.324 | 0.315 | 0.387 | 0.214 | 0.367 | 0.314 | 0.194 | 0.399 | 0.341 | 0.356 | 0.357 |
| sweep5 | mos1024_A | 100 | 0.980 | 0.985 | 0.981 | 0.982 | 0.960 | 0.997 | 0.983 | 0.974 | 0.980 | 0.978 | 0.977 |

### tiny-aya · t2 · mean LSS per target

| stage | run | pairs | mean | cs | el | fa | mt | no | sw | th | tr | uk | vi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 100 | 0.971 | 0.994 | 0.965 | 0.915 | 0.983 | 0.991 | 0.994 | 0.961 | 0.983 | 0.940 | 0.982 |
| sweep5 | mos1024_A | 50 | 0.978 | 0.996 | 0.995 | 0.922 | 0.979 | 0.998 |  |  |  |  |  |
| sweep5 | mos1024_B | 50 | 0.981 |  |  |  |  |  | 0.970 | 0.974 | 0.976 | 0.995 | 0.991 |

### tiny-aya · t3 · mean LSS per target

| stage | run | pairs | mean | de | ja | ru |
|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 57 | 0.965 | 0.990 | 0.948 | 0.958 |
| sweep5 | mos1024_A | 57 | 0.977 | 0.986 | 0.954 | 0.991 |
