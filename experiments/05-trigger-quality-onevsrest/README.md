# Token trigger, quality vector, one-vs-rest, 1024-token checks (sweep 4)

**Token trigger:** the 300 tokens most typical of the source / listed languages vs. the target are found from text
frequencies (log ratio); when the model emits one, the vector is applied at full strength for the next 16 tokens.
**Quality vector:** μ(human FLORES text) − μ(the model's own steered text) in the target, at L7 or L15.
**One-vs-rest:** μ_t − mean of the other 19 languages (no source needed). `L_*` runs repeat the best settings at 1024 tokens.

| Llama setting | mt | sw |
|---|---|---|
| Window 8 + token trigger | 0.645 | 0.848 |
| Window 16 + quality vector L7 | 0.648 | 0.816 |
| One-vs-rest + window 16 | 0.069 | 0.285 |
| Window 8 + trigger, 1024 tokens | 0.596 | 0.771 |

**Verdict:** the trigger gives the best mt+sw (pooled 0.754, prompt 0.814); quality vector = noise; one-vs-rest fails on
every target for both models (tiny-aya mt 0.055). Longer answers lose part of the gain.

## All runs in this branch

### Llama · t2 · mean LSS per target

| stage | run | pairs | mean | cs | el | fa | mt | no | sw | th | tr | uk | vi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 100 | 0.790 | 0.772 | 0.926 | 0.416 | 0.753 | 0.780 | 0.867 | 0.783 | 0.863 | 0.857 | 0.887 |
| sweep4 | L14_win16 | 20 | 0.462 |  |  |  | 0.108 |  | 0.816 |  |  |  |  |
| sweep4 | L14_win8 | 20 | 0.437 |  |  |  | 0.071 |  | 0.802 |  |  |  |  |
| sweep4 | L_win16 | 40 | 0.815 |  | 0.966 |  | 0.605 |  | 0.755 |  | 0.936 |  |  |
| sweep4 | L_win16_tail0.2 | 40 | 0.809 |  | 0.962 |  | 0.589 |  | 0.754 |  | 0.929 |  |  |
| sweep4 | L_win8 | 40 | 0.806 |  | 0.961 |  | 0.569 |  | 0.771 |  | 0.924 |  |  |
| sweep4 | L_win8_trig | 40 | 0.815 |  | 0.961 |  | 0.596 |  | 0.771 |  | 0.930 |  |  |
| sweep4 | en_a1.25 | 10 | 0.698 | 0.937 | 0.807 | 0.682 | 0.092 | 0.964 | 0.105 | 0.674 | 0.880 | 0.859 | 0.982 |
| sweep4 | en_a1.25_win16 | 10 | 0.860 | 0.957 | 0.921 | 0.738 | 0.521 | 0.975 | 0.696 | 0.925 | 0.950 | 0.937 | 0.986 |
| sweep4 | onevsrest_win16 | 100 | 0.201 | 0.145 | 0.006 | 0.088 | 0.069 | 0.395 | 0.285 | 0.216 | 0.165 | 0.252 | 0.394 |
| sweep4 | win16_qual15 | 20 | 0.733 |  |  |  | 0.648 |  | 0.818 |  |  |  |  |
| sweep4 | win16_qual7 | 20 | 0.732 |  |  |  | 0.648 |  | 0.816 |  |  |  |  |
| sweep4 | win4 | 20 | 0.659 |  |  |  | 0.505 |  | 0.814 |  |  |  |  |
| sweep4 | win8 | 20 | 0.725 |  |  |  | 0.615 |  | 0.836 |  |  |  |  |
| sweep4 | win8_trig | 20 | 0.746 |  |  |  | 0.645 |  | 0.848 |  |  |  |  |

### tiny-aya · t2 · mean LSS per target

| stage | run | pairs | mean | cs | el | fa | mt | no | sw | th | tr | uk | vi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 100 | 0.971 | 0.994 | 0.965 | 0.915 | 0.983 | 0.991 | 0.994 | 0.961 | 0.983 | 0.940 | 0.982 |
| sweep4 | onevsrest_L16 | 100 | 0.443 | 0.307 | 0.422 | 0.526 | 0.055 | 0.625 | 0.055 | 0.765 | 0.496 | 0.640 | 0.543 |
