# Steering window, decay, projection, multi-layer spread (sweep 3)

**What:** limit when the vector acts. Window N: steer the prompt and the first N generated tokens, then stop.
Decay: strength falls to 0.3 over 64 / 128 tokens. Projection: set the coordinates on the language axes to the
target mean instead of adding. Spread: α 0.4 at three layers.

| Llama setting | mt | sw |
|---|---|---|
| Naive DiffMean L16 | 0.439 | 0.491 |
| Window 16 | 0.641 | 0.818 |
| Decay 64 | 0.604 | 0.796 |
| Projection L16 | 0.159 | 0.800 |
| Spread L12/14/16 | 0.524 | 0.796 |

**Verdict:** the window is the key fix for Llama mt/sw — loops fall from 55% to 21% of answers. Projection breaks mt.

## All runs in this branch

### Llama · t2 · mean LSS per target

| stage | run | pairs | mean | cs | el | fa | mt | no | sw | th | tr | uk | vi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 100 | 0.790 | 0.772 | 0.926 | 0.416 | 0.753 | 0.780 | 0.867 | 0.783 | 0.863 | 0.857 | 0.887 |
| sweep3 | dec128 | 60 | 0.815 |  | 0.958 | 0.754 | 0.567 |  | 0.713 | 0.954 | 0.945 |  |  |
| sweep3 | dec64 | 60 | 0.835 |  | 0.954 | 0.746 | 0.604 |  | 0.796 | 0.964 | 0.945 |  |  |
| sweep3 | proj16 | 60 | 0.764 |  | 0.951 | 0.767 | 0.159 |  | 0.800 | 0.957 | 0.950 |  |  |
| sweep3 | proj16_nb | 60 | 0.781 |  | 0.952 | 0.840 | 0.176 |  | 0.812 | 0.962 | 0.947 |  |  |
| sweep3 | proj16_win32 | 60 | 0.759 |  | 0.946 | 0.740 | 0.164 |  | 0.794 | 0.963 | 0.950 |  |  |
| sweep3 | spread12_16 | 60 | 0.819 |  | 0.943 | 0.744 | 0.524 |  | 0.796 | 0.956 | 0.950 |  |  |
| sweep3 | spread14_18 | 60 | 0.753 |  | 0.936 | 0.751 | 0.368 |  | 0.581 | 0.941 | 0.940 |  |  |
| sweep3 | win16 | 60 | 0.846 |  | 0.966 | 0.743 | 0.641 |  | 0.818 | 0.963 | 0.944 |  |  |
| sweep3 | win32 | 60 | 0.826 |  | 0.954 | 0.740 | 0.610 |  | 0.752 | 0.958 | 0.941 |  |  |
| sweep3 | win64 | 60 | 0.798 |  | 0.950 | 0.746 | 0.550 |  | 0.658 | 0.948 | 0.938 |  |  |

### tiny-aya · t2 · mean LSS per target

| stage | run | pairs | mean | cs | el | fa | mt | no | sw | th | tr | uk | vi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 100 | 0.971 | 0.994 | 0.965 | 0.915 | 0.983 | 0.991 | 0.994 | 0.961 | 0.983 | 0.940 | 0.982 |
| sweep3 | en_src_a1.25 | 6 | 0.989 | 1.000 |  |  | 0.974 | 0.993 | 0.986 |  | 0.986 |  | 0.996 |
| sweep3 | proj16_nb | 70 | 0.941 | 0.988 |  | 0.901 | 0.867 | 0.963 | 0.916 |  | 0.969 |  | 0.984 |
