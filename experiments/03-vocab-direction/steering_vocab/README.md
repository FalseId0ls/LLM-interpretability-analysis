# Vocabulary-direction experiment on the problem pairs (results -> generations/vocab)

Idea: tokens typical of the target language (A) vs. tokens typical of the language the model drifts into (B),
both picked from FLORES token frequencies (top 300 by log-ratio, words only). The direction is read from the
model's output embedding: w = g * (mean W_U[A] - mean W_U[B]). It is added at the last layer (or at 75 % depth),
scaled so that the mean logit gap A - B grows by Delta (1 / 2 / 4 / 8), on top of the usual DiffMean vector.
No generation is needed to build it; the log prints the first tokens of A and B for each target, check them.

| Task | Model | Pairs | Base | Vocabulary variants |
|---|---|---|---|---|
| 0 | tiny-aya | T3 -> ja (19) | Track 1 recipe (L20 + contrast zh); `ja_base` reruns it as a control | ja vs en, Delta 1/2/4 last layer, 2 at 75 %, ja vs en+zh |
| 1 | tiny-aya | T2 -> sw, mt, tr (30) | contrast at L16 (sweep2 con16) | sw vs en+Shona, mt vs en+it, tr vs en; Delta 1/2/4, 2 at 75 % |
| 2 | Llama | T3 -> ja (19) | L16 | as task 0 |
| 3 | Llama | T2 -> fa (10); mt, sw (20) | fa: contrast Dari; mt/sw: weak DiffMean alpha 0.75 (keeps quality) or L14 | fa vs Dari Delta 1/2/4, 2 at 75 %; mt vs it+en, sw vs Tswana+en Delta 2/4/8, 4 at 75 % |

Note: at the last layer the shift acts almost like a soft logit bias on the two token sets; the 75 % variants
test whether the same direction works as a genuinely internal intervention (relevant for the rules).

```bash
unzip -o ~/steering_vocab.zip -d ~/
bash ~/steering_vocab/prep_vocab.sh          # login node, seconds
bash ~/steering_vocab/submit_vocab.sh        # separate command; 4 tasks, ~1 h each on a40
$WORK/steering/venv312/bin/python ~/steering_vocab/summarize_sweep.py   # night + sweep2 + vocab vs prompt, per target
grep -A3 "vocab .* vs" $WORK/steering-benchmark/logs/steering-vocab-*_0.out   # which tokens went into A and B
```
