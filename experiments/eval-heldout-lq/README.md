# Held-out questions and the fluency (LQ) judge

- `make_lcb_questions.py` builds a held-out question set not used for any selection.
- `heldout.sbatch` re-runs the final configurations on it (14 array tasks); `move_to_a40.sh` moves pending tasks to a40.
- `evaluate_lq.py` / `lq.sbatch` add the language-quality judge from the Nov 17 official scorer update
  (final score = harmonic mean of LFS, OR and LQ; generic refusals score 1 of 2).
- `reports_v6.py` prints all sweep-6 tables.

**Status:** jobs submitted on Alex; results pending. All numbers in other branches use the old scorer.
