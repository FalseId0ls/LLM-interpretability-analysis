# Vocabulary direction from the unembedding

**What:** add Δ · d at the last layer (or at 75% depth, `_mid`), where d is built from the unembedding rows of the
300 tokens most typical of the target vs. the listed languages (Dari for fa, Italian/English for mt, etc.).

**Worked:** small Δ: Llama fa 0.878 with Δ = 1 (best fa at 256 tokens); tiny-aya sw 0.973, tr 0.978.
**Broke:** Δ ≥ 2 collapses the text (Llama fa 0.004 at Δ 4; tiny-aya mt 0.567 / sw 0.364 at Δ 4);
on Japanese (Track 3) no setting moved the score by more than ±0.01.

## All runs in this branch

### Llama · t2 · mean LSS per target

| stage | run | pairs | mean | cs | el | fa | mt | no | sw | th | tr | uk | vi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 100 | 0.790 | 0.772 | 0.926 | 0.416 | 0.753 | 0.780 | 0.867 | 0.783 | 0.863 | 0.857 | 0.887 |
| vocab | fa_voc1 | 10 | 0.878 |  |  | 0.878 |  |  |  |  |  |  |  |
| vocab | fa_voc2 | 10 | 0.642 |  |  | 0.642 |  |  |  |  |  |  |  |
| vocab | fa_voc2_mid | 10 | 0.035 |  |  | 0.035 |  |  |  |  |  |  |  |
| vocab | fa_voc4 | 10 | 0.004 |  |  | 0.004 |  |  |  |  |  |  |  |
| vocab | mtsw_L14_voc2 | 20 | 0.298 |  |  |  | 0.116 |  | 0.479 |  |  |  |  |
| vocab | mtsw_a0.75_voc2 | 20 | 0.263 |  |  |  | 0.166 |  | 0.361 |  |  |  |  |
| vocab | mtsw_a0.75_voc4 | 20 | 0.094 |  |  |  | 0.096 |  | 0.092 |  |  |  |  |
| vocab | mtsw_a0.75_voc4_mid | 20 | 0.341 |  |  |  | 0.231 |  | 0.451 |  |  |  |  |
| vocab | mtsw_a0.75_voc8 | 20 | 0.006 |  |  |  | 0.011 |  | 0.001 |  |  |  |  |

### Llama · t3 · mean LSS per target

| stage | run | pairs | mean | de | ja | ru |
|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 57 | 0.524 | 0.662 | 0.419 | 0.492 |
| vocab | ja_voc1 | 19 | 0.939 |  | 0.939 |  |
| vocab | ja_voc2 | 19 | 0.934 |  | 0.934 |  |
| vocab | ja_voc2_enzh | 19 | 0.930 |  | 0.930 |  |
| vocab | ja_voc2_mid | 19 | 0.936 |  | 0.936 |  |
| vocab | ja_voc4 | 19 | 0.922 |  | 0.922 |  |

### tiny-aya · t2 · mean LSS per target

| stage | run | pairs | mean | cs | el | fa | mt | no | sw | th | tr | uk | vi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 100 | 0.971 | 0.994 | 0.965 | 0.915 | 0.983 | 0.991 | 0.994 | 0.961 | 0.983 | 0.940 | 0.982 |
| vocab | voc1 | 30 | 0.974 |  |  |  | 0.970 |  | 0.973 |  | 0.978 |  |  |
| vocab | voc2 | 30 | 0.959 |  |  |  | 0.952 |  | 0.950 |  | 0.977 |  |  |
| vocab | voc2_mid | 30 | 0.971 |  |  |  | 0.972 |  | 0.964 |  | 0.977 |  |  |
| vocab | voc4 | 30 | 0.632 |  |  |  | 0.567 |  | 0.364 |  | 0.966 |  |  |

### tiny-aya · t3 · mean LSS per target

| stage | run | pairs | mean | de | ja | ru |
|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 57 | 0.965 | 0.990 | 0.948 | 0.958 |
| vocab | ja_base | 19 | 0.941 |  | 0.941 |  |
| vocab | ja_voc1 | 19 | 0.944 |  | 0.944 |  |
| vocab | ja_voc2 | 19 | 0.944 |  | 0.944 |  |
| vocab | ja_voc2_enzh | 19 | 0.946 |  | 0.946 |  |
| vocab | ja_voc2_mid | 19 | 0.943 |  | 0.943 |  |
| vocab | ja_voc4 | 19 | 0.944 |  | 0.944 |  |
