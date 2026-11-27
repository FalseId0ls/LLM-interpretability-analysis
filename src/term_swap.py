"""Term swap: keep Latin-script terms out of CJK (or other non-Latin) answers by an intervention on the last hidden state.

At every generation step a forward hook on the model's final norm reads the next-token prediction from the last hidden
state x (the model's own prediction, logits = scale * W_U x). If the predicted token is a Latin-script word piece and the
row's target language uses another script, x is moved along W_U[t] - W_U[a] (unembedding rows of the wanted token t and
the predicted Latin token a) just far enough that t wins by `margin` logits. Nothing is edited after generation: the model
continues from its own (changed) state.

  mode "dict"        t = first token of the dictionary translation; its remaining tokens are pushed in the next steps
  mode "script"      t = the most likely token written in the target script (no dictionary; works for unseen terms)
  mode "dict+script" dictionary when the term is listed, otherwise script

Config entry (steer_v7.py):  "swap": {"mode": "script", "margin": 3, "max": 30, "min_letters": 3, "keep_acronyms": true}
"""
import json
import re
import unicodedata
from pathlib import Path

import torch

SCRIPT_OF_LANG = {"ja": ("HIRAGANA", "KATAKANA", "CJK"), "zh": ("CJK",), "ko": ("HANGUL",), "ru": ("CYRILLIC",),
                  "uk": ("CYRILLIC",), "el": ("GREEK",), "th": ("THAI",), "fa": ("ARABIC",), "ar": ("ARABIC",),
                  "hi": ("DEVANAGARI",)}
LATIN_PIECE = re.compile(r"^\s?([A-Za-z][A-Za-z'\-]*)$")


def _script(ch):
    try:
        n = unicodedata.name(ch)
    except ValueError:
        return None
    for s in ("HIRAGANA", "KATAKANA", "CJK", "HANGUL", "CYRILLIC", "GREEK", "THAI", "ARABIC", "DEVANAGARI", "LATIN"):
        if n.startswith(s) or (s == "CJK" and "CJK" in n):
            return s
    return None


class TermSwap:
    def __init__(self, model, tok, dict_path=None, log=print):
        self.W = model.lm_head.weight                      # [V, d] (tied to the input embeddings for tiny-aya)
        self.scale = float(getattr(model.config, "logit_scale", None) or 1.0)
        self.dev = self.W.device
        V = self.W.shape[0]
        texts = [tok.decode([i]) for i in range(min(V, len(tok)))] + [""] * max(0, V - len(tok))
        self.letters = torch.zeros(V, dtype=torch.long)
        trig, caps = torch.zeros(V, dtype=torch.bool), torch.zeros(V, dtype=torch.bool)
        scripts = {}
        for i, s in enumerate(texts):
            m = LATIN_PIECE.match(s)
            if m:
                w = m.group(1)
                trig[i] = True
                self.letters[i] = len(w)
                caps[i] = w.isupper()
                continue
            sc = {_script(c) for c in s if c.isalpha()}
            sc.discard(None)
            if sc and "LATIN" not in sc:
                scripts[i] = sc
        self.trig, self.caps = trig.to(self.dev), caps.to(self.dev)
        self.letters = self.letters.to(self.dev)
        self.allowed = {}
        for lang, want in SCRIPT_OF_LANG.items():
            m = torch.zeros(V, dtype=torch.bool)
            for i, sc in scripts.items():
                if sc <= set(want) and (lang != "zh" or not sc & {"HIRAGANA", "KATAKANA"}):
                    m[i] = True
            self.allowed[lang] = m.to(self.dev)
        # dictionary: Latin term -> translation, per target language; only single-token Latin variants can trigger
        self.dmap = {}
        if dict_path and Path(dict_path).exists():
            d = json.loads(Path(dict_path).read_text(encoding="utf-8"))
            for lang, entries in d.items():
                if lang.startswith("_"):
                    continue
                mp, skipped = {}, []
                for term, tr in entries.items():
                    if not tr:
                        continue
                    tids = tok.encode(tr, add_special_tokens=False)
                    hit = False
                    for v in {term, " " + term, term.lower(), " " + term.lower(), term.capitalize(), " " + term.capitalize()}:
                        ids = tok.encode(v, add_special_tokens=False)
                        if len(ids) == 1:
                            mp[ids[0]] = tids
                            hit = True
                    if not hit:
                        skipped.append(term)
                self.dmap[lang] = mp
                log(f"  term swap dictionary {lang}: {len(entries)} terms, {len(mp)} trigger tokens"
                    + (f"; multi-token, left to script mode: {skipped}" if skipped else ""))
        log(f"  term swap: {int(trig.sum())} Latin word tokens; target-script tokens: "
            + ", ".join(f"{k} {int(v.sum())}" for k, v in self.allowed.items() if k in ("ja", "zh", "ko", "ru")))
        self.rows = None
        self.total = 0

    def start(self, cfgs, tgts):
        """cfgs: per-row swap config (dict) or None; tgts: per-row target language."""
        self.rows = [(c, t) if c and t in self.allowed else None for c, t in zip(cfgs, tgts)]
        self.pending = [[] for _ in self.rows]
        self.count = [0] * len(self.rows)
        if not any(self.rows):
            self.rows = None

    def stop(self):
        if self.rows is not None:
            self.total += sum(self.count)
        self.rows = None

    @torch.no_grad()
    def hook(self, module, inputs, output):
        if self.rows is None:
            return None
        x = output[0] if isinstance(output, tuple) else output
        idx = [i for i, r in enumerate(self.rows) if r is not None]
        h = x[idx, -1]                                                    # [n, d] last position
        logits = (h.to(self.W.dtype) @ self.W.T).float() * self.scale    # [n, V]
        top = logits.argmax(-1)
        x2 = None
        for j, i in enumerate(idx):
            cfg, lang = self.rows[i]
            a = int(top[j])
            t = None
            if self.pending[i]:
                t = self.pending[i].pop(0)
            elif self.trig[a] and self.count[i] < cfg.get("max", 30) and int(self.letters[a]) >= cfg.get("min_letters", 3) \
                    and not (cfg.get("keep_acronyms", True) and bool(self.caps[a])):
                mode = cfg.get("mode", "script")
                lst = self.dmap.get(lang, {}).get(a) if mode in ("dict", "dict+script") else None
                if lst:
                    t, self.pending[i] = lst[0], list(lst[1:])
                elif mode in ("script", "dict+script"):
                    t = int(logits[j].masked_fill(~self.allowed[lang], float("-inf")).argmax())
            if t is None or t == a:
                continue
            gap = float(logits[j, a] - logits[j, t]) + float(cfg.get("margin", 3.0))
            dw = (self.W[t].float() - self.W[a].float())
            c = gap / (self.scale * float(dw @ dw) + 1e-6)
            if x2 is None:
                x2 = x.clone()
            x2[i, -1] = (x2[i, -1].float() + c * dw).to(x.dtype)
            self.count[i] += 1
        if x2 is None:
            return None
        return (x2,) + tuple(output[1:]) if isinstance(output, tuple) else x2
