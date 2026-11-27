# Track 3: 19 sources → ja / ru / de

| Target | Llama prompt | Llama naive L16 | tiny-aya prompt | tiny-aya naive L20 |
|---|---|---|---|---|
| de | 0.662 | 0.979 | 0.990 | 0.984 |
| ja | 0.419 | 0.937 | 0.948 | 0.941 |
| ru | 0.492 | 0.977 | 0.958 | 0.959 |

Llama with the prompt answers in the target script only 39% of the time (34% English/Latin, 27% source script).
**Worked:** contrast vs bg/uk for ru (tiny-aya 0.959 → 0.992). **Japanese:** contrast vs zh/en, projection,
anti-English vector, vocabulary direction and a 32-token window all land within ±0.01 of 0.94.
**Not tried yet:** short windows and the token trigger — loops are ~45% of Llama's remaining Track 3 error.

## All runs in this branch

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
| sweep2 | con16 | 38 | 0.957 |  | 0.933 | 0.981 |
| sweep3 | de_en | 19 | 0.972 | 0.972 |  |  |
| sweep3 | ja_con_zh_en | 19 | 0.931 |  | 0.931 |  |
| sweep3 | ja_latin0.25 | 19 | 0.939 |  | 0.939 |  |
| sweep3 | ja_latin0.5 | 19 | 0.935 |  | 0.935 |  |
| sweep3 | ja_proj | 19 | 0.945 |  | 0.945 |  |
| sweep3 | ja_win32 | 19 | 0.942 |  | 0.942 |  |
| vocab | ja_voc1 | 19 | 0.939 |  | 0.939 |  |
| vocab | ja_voc2 | 19 | 0.934 |  | 0.934 |  |
| vocab | ja_voc2_enzh | 19 | 0.930 |  | 0.930 |  |
| vocab | ja_voc2_mid | 19 | 0.936 |  | 0.936 |  |
| vocab | ja_voc4 | 19 | 0.922 |  | 0.922 |  |

### tiny-aya · t3 · mean LSS per target

| stage | run | pairs | mean | de | ja | ru |
|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 57 | 0.965 | 0.990 | 0.948 | 0.958 |
| night | L20_a1 | 57 | 0.961 | 0.984 | 0.941 | 0.959 |
| night | t1recipe | 57 | 0.974 | 0.987 | 0.942 | 0.992 |
| sweep2 | ja_L16 | 19 | 0.930 |  | 0.930 |  |
| sweep2 | ja_con16 | 19 | 0.917 |  | 0.917 |  |
| sweep3 | de_en | 19 | 0.985 | 0.985 |  |  |
| sweep3 | ja_con_zh_en | 19 | 0.941 |  | 0.941 |  |
| sweep3 | ja_latin0.25 | 19 | 0.950 |  | 0.950 |  |
| sweep3 | ja_latin0.5 | 19 | 0.945 |  | 0.945 |  |
| sweep3 | ja_proj | 19 | 0.940 |  | 0.940 |  |
| sweep4 | onevsrest_L20 | 57 | 0.810 | 0.921 | 0.885 | 0.625 |
| vocab | ja_base | 19 | 0.941 |  | 0.941 |  |
| vocab | ja_voc1 | 19 | 0.944 |  | 0.944 |  |
| vocab | ja_voc2 | 19 | 0.944 |  | 0.944 |  |
| vocab | ja_voc2_enzh | 19 | 0.946 |  | 0.946 |  |
| vocab | ja_voc2_mid | 19 | 0.943 |  | 0.943 |  |
| vocab | ja_voc4 | 19 | 0.944 |  | 0.944 |  |
