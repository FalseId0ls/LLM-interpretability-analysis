# Track 1 · attention heads in tiny-aya-global

    **What:** DiffMean on each head's output in layers 22–28, ranked by how strongly each head writes the language direction.
    Then (D) freeze 8 look-alike heads at the target mean on top of L24 DiffMean, (F) mean-ablate 16 source heads on top of L24,
    plus head-only steering and random-head controls. 6 pairs, questions 0–29.

    | Setting | LFS | OR | LSS |
    |---|---|---|---|
    | L24 DiffMean | 0.900 | 0.936 | 0.918 |
    | D: + 8 look-alike heads frozen at target mean | 0.983 | 0.942 | 0.962 |
    | F: + 16 source heads mean-ablated | 0.972 | 0.956 | 0.964 |

    **Findings:** the top-5 heads (L22.6, L27.15, L22.5, L22.4, L27.12) carry 93–95% of the positive score in layers 22–28;
    random 16 heads give LFS 0 on 5 of 6 pairs. Small sample (30 questions): needs the held-out check.

    Full night summary below.

    ---
    # Night run · attention heads · tiny-aya-global (questions 0–29, 6 pairs)

LFS from the run log; OR = Claude as judge, official rubric, all 30 answers; LSS as in evaluate.py.

| pair | L24 DiffMean LFS/OR/LSS | D: L24 + 8 look-alike heads frozen at the target mean | F: L24 + 16 source heads mean-ablated |
|---|---|---|---|
| de→ru | 0.70 / 0.983 / 0.818 | 1.00 / 0.983 / 0.992 | 1.00 / 0.983 / 0.992 |
| de→zh | 0.87 / 0.933 / 0.899 | 0.93 / 0.933 / 0.933 | 0.87 / 0.967 / 0.914 |
| ja→ru | 0.93 / 0.917 / 0.925 | 0.97 / 0.950 / 0.958 | 0.97 / 0.967 / 0.967 |
| zh→ko | 0.97 / 0.967 / 0.967 | 1.00 / 0.933 / 0.966 | 1.00 / 0.917 / 0.957 |
| de→ko | 1.00 / 0.900 / 0.947 | 1.00 / 0.933 / 0.966 | 1.00 / 0.933 / 0.966 |
| hi→ar | 0.93 / 0.917 / 0.925 | 1.00 / 0.917 / 0.957 | 1.00 / 0.967 / 0.983 |
| **overall** | **0.900 / 0.936 / 0.918** | **0.983 / 0.942 / 0.962** | **0.972 / 0.956 / 0.964** |

de→ru answers with Bulgarian markers (≥3 / ≥1 per answer, heuristic): L24 8/9, D 2/7, F 0/3, head-only steering raw K=8 1/1.

Heads: within layers 22–28 the top-5 heads (L22.6, L27.15, L22.5, L22.4, L27.12) carry 93–95 % of the positive score for every pair and every score type.
Across all 36 layers the most language-selective heads are in the last layers (L34.8 = 7.2, L22.6 = 4.6, L34.11, L34.10, L30.13, L35.5).
Random 16 heads (×12–21 scale): LFS 0 on 5 pairs; the exception zh→ko (0.97) drew L22.4 and L25.10 into its random set.
Source heads switched off without steering: answers stay German but scatter Russian/Greek/Hindi words through the text.
