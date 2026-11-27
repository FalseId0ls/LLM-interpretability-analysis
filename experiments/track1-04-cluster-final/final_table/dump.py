import json, sys, re
from collections import Counter
base = "/home/claude/zipdata/generations/tiny-aya-global/diffmean/k30_t256/"
def rep(text, n, chars=False):
    toks = list(text.replace(" ", "")) if chars else text.split()
    g = [tuple(toks[i:i+n]) for i in range(len(toks)-n+1)]
    return 0 if not g else 1 - len(set(g))/len(g)
mode = sys.argv[1]
if mode == "q":
    d = json.load(open(base + sys.argv[2]))
    for r in d["results"]:
        print(r["question_idx"], " ".join(r["original_prompt"].split())[:170])
else:
    run, pair = sys.argv[2], sys.argv[3]
    H, T = int(sys.argv[4]) if len(sys.argv) > 4 else 170, 60
    d = json.load(open(f"{base}{run}/{pair}.json"))
    cjk = d["target_language"] in ("ja", "zh")
    for r in d["results"]:
        o = " ".join(r["output"].split())
        rp = rep(o, 10, True) if cjk else rep(o, 4)
        flag = " [REP %.2f]" % rp if rp >= 0.3 else ""
        print(f"#{r['question_idx']}{flag} {o[:H]} … {o[-T:]}")
