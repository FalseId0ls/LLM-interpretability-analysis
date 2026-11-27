# Term swap: English technical terms in zh / ja answers

**Problem:** correct Chinese/Japanese answers that contain English terms (Python, Google Maps, NaCl) can fail fastText LID.
**What:** a hook on the final norm reads the token the model is about to emit; if it is a Latin word piece, the hidden
state is moved along W_U[t] − W_U[a] by a margin in logits, towards a token in the target script (`script`) or a
dictionary translation (`dict`, `term_dict.json`). Modes: dict / script / dict+script.

`steering_swap/` is the Slurm package (`steer_v7.py`, 4 jobs); `colab/` is a one-hour A100 notebook restricted to the
11 problem questions. **Status:** built, not yet evaluated. Question sent to the organisers on whether Latin
terms in zh/ja answers should count against LID.
