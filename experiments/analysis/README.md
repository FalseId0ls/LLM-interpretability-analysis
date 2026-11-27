# Error analysis

- `scripts/` + `out/`: loops, Latin share, topics, per-target tables and figures for night + sweep 2 and the baselines.
- `error_breakdown/`: where the final system loses points (pie charts) and each pair's share of the error (heatmaps).
  `*_en.png` are the English versions; the others are Russian.
- `track2_table/t2_all.csv`: every Track 2 configuration × target (mean LSS), both models.

**Track 2, final system, share of lost points:**

| Cause | Llama | tiny-aya |
|---|---|---|
| Loops | 47% | 26% |
| Low relevance (judge) | 33% | 34% |
| LID unsure, no label | 8% | 30% (98% of it Persian) |
| Wrong language (source / English / other) | 4% / 0% / 8% | 0% / 5% / 1% |
| Latin-script terms | 1% | 4% |

Llama's error sits in two columns: mt 41% and sw 23% of the total; tiny-aya's in fa (39%).
