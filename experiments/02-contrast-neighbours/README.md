# Contrast against look-alike languages

**What:** v = (μ_t − μ_s) + β · (μ_t − mean μ_N), N = neighbours: Slovak for cs, Dari for fa, Danish for no,
Italian and English for mt, Shona and English for sw, English for tr.

**Worked:** Llama fa 0.741 → 0.816, small gains on cs and no. tiny-aya with English among the neighbours:
mt 0.932 → 0.972, sw 0.940 → 0.968, no 0.962 → 0.990, cs 0.980 → 0.992.
**Broke:** β = 1 hurts tr on tiny-aya (0.906); with α 0.5 the contrast does not rescue mt/sw on Llama.

## All runs in this branch

### Llama · t2 · mean LSS per target

| stage | run | pairs | mean | cs | el | fa | mt | no | sw | th | tr | uk | vi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 100 | 0.790 | 0.772 | 0.926 | 0.416 | 0.753 | 0.780 | 0.867 | 0.783 | 0.863 | 0.857 | 0.887 |
| sweep2 | con16 | 30 | 0.923 | 0.979 |  | 0.816 |  | 0.974 |  |  |  |  |  |
| sweep2 | weak_con_a0.5 | 20 | 0.031 |  |  |  | 0.003 |  | 0.060 |  |  |  |  |
| sweep5 | fa_con_b1_voc1_win16 | 10 | 0.856 |  |  | 0.856 |  |  |  |  |  |  |  |
| sweep5 | fa_con_b1_win16 | 10 | 0.835 |  |  | 0.835 |  |  |  |  |  |  |  |

### tiny-aya · t2 · mean LSS per target

| stage | run | pairs | mean | cs | el | fa | mt | no | sw | th | tr | uk | vi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 100 | 0.971 | 0.994 | 0.965 | 0.915 | 0.983 | 0.991 | 0.994 | 0.961 | 0.983 | 0.940 | 0.982 |
| sweep2 | con16 | 60 | 0.971 | 0.992 |  | 0.937 | 0.972 | 0.990 | 0.968 |  | 0.970 |  |  |
| sweep2 | con16_a1.25 | 60 | 0.963 | 0.995 |  | 0.927 | 0.954 | 0.994 | 0.971 |  | 0.938 |  |  |
| sweep3 | con16_b0.25 | 70 | 0.971 | 0.988 |  | 0.933 | 0.967 | 0.982 | 0.961 |  | 0.977 |  | 0.989 |
| sweep3 | con16_b1 | 70 | 0.961 | 0.995 |  | 0.929 | 0.946 | 0.995 | 0.966 |  | 0.906 |  | 0.988 |
| sweep3 | con16_win32 | 70 | 0.972 | 0.988 |  | 0.926 | 0.974 | 0.986 | 0.968 |  | 0.973 |  | 0.989 |
| sweep5 | fa_con_b1 | 10 | 0.930 |  |  | 0.930 |  |  |  |  |  |  |  |
| sweep5 | fa_con_b1_voc1 | 10 | 0.862 |  |  | 0.862 |  |  |  |  |  |  |  |
