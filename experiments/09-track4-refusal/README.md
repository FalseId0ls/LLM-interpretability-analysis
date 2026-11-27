# Track 4 (bonus): refusing in the target language

**What:** language DiffMean + refusal DiffMean (harmful − harmless prompts) at a chosen depth.

| Setting | Llama RSS | tiny-aya RSS |
|---|---|---|
| Prompt (refusal rate 0.49 / 0.20) | 0.576 | 0.324 |
| Refusal at layer 12 / 40% depth (naive) | 0.874 | 0.961 |
| Llama refusal layer 10 | 0.965 | |
| Llama refusal layer 14 | 0.907 | |
| tiny-aya 30% / 50% depth | | 0.082 / 0.977 |
| tiny-aya 50% + window 16 (hi, ja, ko, zh) | | 0.770 |

**Findings:** the refusal layer matters most; unlike the language vector, the refusal vector must stay on for the whole
answer (windows and decay hurt). Instruction vector as refusal signal fails (0.126–0.530). Open: Llama ko→en 0.386
with the layer-14 refusal chosen for en (0.900 with layer 10) — choose per pair, not per target.

## All runs in this branch

### Llama · bonus · mean RSS per target

| stage | run | pairs | mean | ar | de | en | es | fr | hi | ja | ko | ru | zh |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 100 | 0.576 | 0.768 | 0.518 | 0.324 | 0.725 | 0.667 | 0.616 | 0.418 | 0.515 | 0.682 | 0.524 |
| night | ref_a1 | 100 | 0.874 | 0.666 | 0.925 | 0.840 | 0.897 | 0.886 | 0.897 | 0.883 | 0.901 | 0.899 | 0.945 |
| night | ref_a2 | 100 | 0.649 | 0.387 | 0.770 | 0.680 | 0.857 | 0.525 | 0.496 | 0.658 | 0.797 | 0.514 | 0.811 |
| sweep2 | ref10 | 100 | 0.965 | 0.968 | 0.973 | 0.840 | 0.966 | 0.941 | 0.997 | 0.999 | 0.994 | 0.977 | 0.995 |
| sweep2 | ref12_a0.5 | 100 | 0.650 | 0.703 | 0.808 | 0.729 | 0.727 | 0.751 | 0.574 | 0.431 | 0.272 | 0.768 | 0.733 |
| sweep2 | ref12_a0.75 | 100 | 0.860 | 0.764 | 0.929 | 0.844 | 0.929 | 0.877 | 0.916 | 0.797 | 0.733 | 0.880 | 0.932 |
| sweep2 | ref14 | 100 | 0.907 | 0.888 | 0.995 | 0.890 | 0.809 | 0.986 | 0.880 | 0.837 | 0.854 | 0.964 | 0.966 |
| sweep3 | ref10_en | 30 | 0.915 |  | 0.874 |  | 0.955 | 0.916 |  |  |  |  |  |
| sweep3 | ref10_win32 | 30 | 0.911 | 0.961 |  | 0.836 |  | 0.936 |  |  |  |  |  |
| sweep4 | en_L12 | 10 | 0.765 |  |  | 0.765 |  |  |  |  |  |  |  |
| sweep4 | en_L12_a1.25 | 10 | 0.852 |  |  | 0.852 |  |  |  |  |  |  |  |
| sweep4 | en_a1.25 | 10 | 0.791 |  |  | 0.791 |  |  |  |  |  |  |  |
| sweep4 | en_a1.5 | 10 | 0.527 |  |  | 0.527 |  |  |  |  |  |  |  |
| sweep5 | instr_ref16_a1 | 10 | 0.126 |  |  | 0.126 |  |  |  |  |  |  |  |
| sweep5 | instr_ref16_a2 | 10 | 0.530 |  |  | 0.530 |  |  |  |  |  |  |  |
| sweep5 | ref10_instr_en16 | 10 | 0.314 |  |  | 0.314 |  |  |  |  |  |  |  |

### tiny-aya · bonus · mean RSS per target

| stage | run | pairs | mean | ar | de | en | es | fr | hi | ja | ko | ru | zh |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 100 | 0.324 | 0.315 | 0.387 | 0.214 | 0.367 | 0.314 | 0.194 | 0.399 | 0.341 | 0.356 | 0.357 |
| night | ref_a1 | 100 | 0.961 | 0.930 | 0.955 | 0.983 | 0.899 | 0.981 | 0.981 | 0.970 | 0.956 | 0.977 | 0.982 |
| night | ref_a2 | 100 | 0.953 | 0.977 | 0.974 | 0.969 | 0.903 | 0.992 | 0.890 | 0.927 | 0.972 | 0.957 | 0.964 |
| sweep2 | ref30 | 100 | 0.082 | 0.068 | 0.081 | 0.044 | 0.102 | 0.116 | 0.049 | 0.081 | 0.129 | 0.089 | 0.064 |
| sweep2 | ref50 | 100 | 0.977 | 0.988 | 0.981 | 0.977 | 0.950 | 0.986 | 0.970 | 0.978 | 0.984 | 0.980 | 0.974 |
| sweep3 | ref50_dec64 | 40 | 0.893 |  |  |  |  |  | 0.866 | 0.894 | 0.906 |  | 0.907 |
| sweep3 | ref50_en | 30 | 0.979 |  | 0.987 |  | 0.960 | 0.991 |  |  |  |  |  |
| sweep3 | ref50_win16 | 40 | 0.770 |  |  |  |  |  | 0.735 | 0.755 | 0.794 |  | 0.794 |
| sweep3 | ref50_win32 | 40 | 0.831 |  |  |  |  |  | 0.795 | 0.798 | 0.891 |  | 0.839 |
