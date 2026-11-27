# Instruction vector, norm preservation, rotation, repetition neurons (sweep 5)

| Llama setting | mt | sw |
|---|---|---|
| Window 16 (reference) | 0.641 | 0.818 |
| Instruction vector L16 (prompted − unprompted activations) | 0.427 | 0.440 |
| Window 16 + norm preserved | 0.627 | 0.827 |
| Rotation 10° (angular steering) | 0.206 | 0.171 |
| Window 16 + 100 repetition neurons off, L20–31 | 0.533 | 0.816 |
| Window 16 + 100 repetition neurons off, L8–19 | 0.040 | 0.823 |

Repetition neurons: MLP neurons whose activation rises most on looping vs. non-looping steered answers, set to their
mean. **Verdict:** none beats the window; rotation ≥ 20° collapses the text.

## All runs in this branch

### Llama · t2 · mean LSS per target

| stage | run | pairs | mean | cs | el | fa | mt | no | sw | th | tr | uk | vi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prompt (official baseline, 1024 tok) |  | 100 | 0.790 | 0.772 | 0.926 | 0.416 | 0.753 | 0.780 | 0.867 | 0.783 | 0.863 | 0.857 | 0.887 |
| sweep5 | instr12_a1 | 20 | 0.017 |  |  |  | 0.000 |  | 0.034 |  |  |  |  |
| sweep5 | instr16_a1 | 20 | 0.434 |  |  |  | 0.427 |  | 0.440 |  |  |  |  |
| sweep5 | instr16_a2 | 20 | 0.031 |  |  |  | 0.028 |  | 0.034 |  |  |  |  |
| sweep5 | renorm | 40 | 0.691 |  | 0.944 |  | 0.414 |  | 0.466 |  | 0.941 |  |  |
| sweep5 | rot10 | 40 | 0.552 |  | 0.910 |  | 0.206 |  | 0.171 |  | 0.920 |  |  |
| sweep5 | rot20 | 40 | 0.117 |  | 0.055 |  | 0.004 |  | 0.000 |  | 0.409 |  |  |
| sweep5 | rot30 | 40 | 0.003 |  | 0.007 |  | 0.000 |  | 0.000 |  | 0.007 |  |  |
| sweep5 | win16_instr16 | 20 | 0.457 |  |  |  | 0.462 |  | 0.452 |  |  |  |  |
| sweep5 | win16_renorm | 40 | 0.837 |  | 0.956 |  | 0.627 |  | 0.827 |  | 0.939 |  |  |
| sweep5 | win16_replate100 | 40 | 0.811 |  | 0.953 |  | 0.533 |  | 0.816 |  | 0.941 |  |  |
| sweep5 | win16_repmid100 | 40 | 0.690 |  | 0.956 |  | 0.040 |  | 0.823 |  | 0.941 |  |  |
| sweep5 | win16_repmid300 | 40 | 0.694 |  | 0.949 |  | 0.054 |  | 0.825 |  | 0.950 |  |  |
| sweep5 | win16_rot20 | 40 | 0.220 |  | 0.215 |  | 0.020 |  | 0.001 |  | 0.643 |  |  |
