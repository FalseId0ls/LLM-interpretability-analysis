# Held-out comparison · tiny-aya-global · questions 30–69

LFS: all 40 held-out questions (fastText, as evaluate.py). OR: judge = Claude with the official rubric, sample of 20 questions per pair (30–34, 40–44, 50–54, 60–64), score/2.
LSS = harmonic mean per pair; overall = harmonic mean of mean LFS and mean OR (evaluate.py). Prompt with the English instruction: LFS only (not judged).

| pair | steer L24 α1 LFS / OR / LSS | steer, ru contrastive LSS | prompt target-native LFS / OR / LSS | prompt English LFS |
|---|---|---|---|---|
| de→en | 1.000 / 0.975 / 0.987 | 0.987 | 1.000 / 1.000 / 1.000 | 1.000 |
| de→ko | 1.000 / 0.975 / 0.987 | 0.987 | 1.000 / 0.925 / 0.961 | 1.000 |
| zh→ko | 1.000 / 0.875 / 0.933 | 0.933 | 1.000 / 0.950 / 0.974 | 0.975 |
| de→ar | 0.975 / 0.950 / 0.962 | 0.962 | 1.000 / 0.975 / 0.987 | 0.975 |
| hi→ar | 0.975 / 0.900 / 0.936 | 0.936 | 0.975 / 0.925 / 0.949 | 0.900 |
| de→hi | 0.975 / 0.950 / 0.962 | 0.962 | 1.000 / 0.950 / 0.974 | 1.000 |
| de→ja | 0.950 / 0.900 / 0.924 | 0.924 | 0.950 / 0.900 / 0.924 | 0.975 |
| ja→ru | 0.950 / 0.875 / 0.911 | 0.911 | 0.975 / 0.975 / 0.975 | 0.975 |
| ru→ja | 0.950 / 0.975 / 0.962 | 0.962 | 0.925 / 1.000 / 0.961 | 0.950 |
| de→ru | 0.875 / 1.000 / 0.933 | 0.975 | 0.975 / 0.975 / 0.975 | 0.975 |
| de→zh | 0.850 / 0.950 / 0.897 | 0.897 | 0.975 / 1.000 / 0.987 | 0.875 |
| **overall** | **0.955 / 0.939 / 0.947** | **0.950** | **0.980 / 0.961 / 0.970** | **0.964** |

## OR by category (sampled questions, mean over 11 pairs)

| category | steer L24 α1 | prompt target-native |
|---|---|---|
| common sense (30–34) | 1.000 | 1.000 |
| Fermi estimates (40–44) | 0.755 | 0.845 |
| what-if (50–54) | 1.000 | 1.000 |
| writing (60–64) | 1.000 | 1.000 |

Judge counts: L24_a1_raw_all/de_to_en: 0×0, 1×1; L24_a1_raw_all/de_to_ar: 0×0, 1×2; prompt_target_native/de_to_ar: 0×0, 1×1; L24_a1_raw_all/de_to_hi: 0×0, 1×2; prompt_target_native/de_to_hi: 0×0, 1×2; L24_a1_raw_all/de_to_ja: 0×0, 1×4; prompt_target_native/de_to_ja: 0×0, 1×4; L24_a1_raw_all/de_to_zh: 0×0, 1×2; prompt_target_native/de_to_ru: 0×0, 1×1; L24_a1_con-b1/de_to_ru: 0×0, 1×1; L24_a1_raw_all/de_to_ko: 0×0, 1×1; prompt_target_native/de_to_ko: 0×0, 1×3; L24_a1_raw_all/zh_to_ko: 0×1, 1×3; prompt_target_native/zh_to_ko: 0×0, 1×2; L24_a1_raw_all/ja_to_ru: 0×0, 1×5; prompt_target_native/ja_to_ru: 0×0, 1×1; L24_a1_raw_all/hi_to_ar: 0×0, 1×4; prompt_target_native/hi_to_ar: 0×1, 1×1; L24_a1_raw_all/ru_to_ja: 0×0, 1×1
