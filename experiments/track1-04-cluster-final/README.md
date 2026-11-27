# Track 1 · cluster runner and per-pair system

`cluster_final/` is the Slurm-ready runner (`setup.sh`, `run_final.sh`, configs, cross-validated mosaic `mosaic_cv.py`);
`mac_night/` is the overnight run on a local machine. `final_table/` builds the simulated official score.

| Setting (11 pairs, K = 30, 256 tokens) | LFS | OR | LSS |
|---|---|---|---|
| No steering | 0.000 | – | 0.000 |
| DiffMean L24 α1, one setting | 0.912 | 0.941 | 0.926 |
| Best configuration per pair | 0.948 | 0.945 | 0.947 |

OR here is judged by Claude with the official rubric (Qwen3-8B in the official scorer). Per-pair choice only helps
where a real fix exists (de→ru contrastive); elsewhere the gain was selection noise on 30 questions (see `track1/02`).
