"""Fast text metrics: degeneration (loops), Latin-script share, code / LaTeX markers."""
import re
import zlib

WORD = re.compile(r"\w+", re.U)
SEG = re.compile(r"[\n。！？!?]+|(?<=[.;])\s+")
CHARRUN = re.compile(r"(.{1,12}?)\1{7,}", re.S)   # e.g. żżżżżżżż, haqdejhaqdej...


def latin_share(t):
    letters = [c for c in t if c.isalpha()]
    if not letters:
        return 0.0
    return sum(("a" <= c.lower() <= "z") for c in letters) / len(letters)


def loop_info(t):
    """(is_loop, kind, unit). kind: 'ngram' = an n-gram (n<=6 words) repeated back-to-back,
    'segment' = one sentence/line (>=15 chars) repeated 3+ times anywhere."""
    toks = [w.lower() for w in WORD.findall(t)]
    m = CHARRUN.search(t)
    while m:
        if any(c not in " -=_*#.|~:\n\t" for c in m.group(1)):
            return True, "chars", m.group(1)[:60]
        m = CHARRUN.search(t, m.end())
    for n in range(1, 13):
        need = 6 if n == 1 else 4
        i, L = 0, len(toks)
        while i + n * need <= L:
            unit = toks[i:i + n]
            k = 1
            while i + (k + 1) * n <= L and toks[i + k * n:i + (k + 1) * n] == unit:
                k += 1
            if k >= need:
                return True, "ngram", " ".join(unit)[:60]
            i += max(1, (k - 1) * n) if k > 1 else 1
    segs = [s.strip() for s in SEG.split(t) if len(s.strip()) >= 15]
    seen = {}
    for s in segs:
        seen[s] = seen.get(s, 0) + 1
        if seen[s] >= 3:
            return True, "segment", s[:60]
    return False, "", ""


def metrics(t):
    b = t.encode("utf-8")
    loop, kind, unit = loop_info(t)
    return {
        "n_chars": len(t),
        "latin": latin_share(t),
        "loop": kind in ("chars", "ngram"), "rep_segment": kind == "segment", "loop_kind": kind, "loop_unit": unit,
        "zratio": (len(zlib.compress(b)) / len(b)) if b else 1.0,
        "has_code": "```" in t,
        "has_latex": bool(re.search(r"\\\(|\\\[|\\frac|\\text|\$\$", t)),
    }
