# Term swap: Latin-script terms in Japanese / Chinese answers

`term_swap.py` (used by `steer_v7.py`, config key `"swap"`): at every generation step a hook on the final norm reads the
model's next-token prediction from the last hidden state. If it is a Latin word piece (>= 3 letters, acronyms like DNA kept)
and the target is ja / zh, the hidden state is moved along W_U[t] - W_U[a] until token t wins by `margin` logits:
- `dict`: t = translation from `term_dict.json` (e.g. Python -> パイソン), the rest of the translation follows token by token;
- `script`: t = the model's own most likely token in the target script (no dictionary, works for unseen terms);
- `dict+script`: dictionary first, script otherwise. At most `max` swaps per answer.

Nothing is replaced in the text afterwards. Note: on the last hidden state this acts almost like a logit bias on two tokens;
ask the organisers whether that counts as an internal intervention before using it in a submission.

| Task | Model | Pairs | Configs (256 tokens) |
|---|---|---|---|
| 0 | Llama | Track 3, -> ja (19) | final-mosaic ja config; + swap script / dict / dict+script |
| 1 | tiny-aya | Track 3, -> ja (19) | same |
| 2 | Llama | Track 1, -> zh (9) | DiffMean L16; + swap script / dict+script |
| 3 | tiny-aya | Track 1, -> zh (9) | DiffMean L20; + swap script / dict+script |

```bash
unzip -o ~/steering_swap.zip -d ~/
bash ~/steering_swap/prep_swap.sh          # needs the sweep 6 package installed
bash ~/steering_swap/submit_swap.sh        # separate command; 4 tasks, ~40 min each on a100
$WORK/steering/venv312/bin/python ~/steering_swap/swap_report.py     # LFS/OR/LSS, Latin share, base-vs-swap examples
grep -h "term swap" $WORK/steering-benchmark/logs/steering-swap-*.out | head   # dictionary coverage, number of swaps
```
Scores use the scorer installed on the cluster (the 1 Nov version: LFS + OR). Look at the examples: a swap that turns
"Python" into a snake or an unnatural transliteration may pass LFS but lose relevance / language quality.
