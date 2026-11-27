import json, sys
B = "/home/claude/held/generations/tiny-aya-global/diffmean/"
SAMPLE = [*range(30, 35), *range(40, 45), *range(50, 55), *range(60, 65)]
def rep(text, n, chars=False):
    toks = list(text.replace(" ", "")) if chars else text.split()
    g = [tuple(toks[i:i+n]) for i in range(len(toks)-n+1)]
    return 0 if not g else 1 - len(set(g))/len(g)
def load(run, pair):
    d = "k70_t256" if run.startswith("prompt") else "q30-70_t256"
    return {r["question_idx"]: r for r in json.load(open(f"{B}{d}/{run}/{pair}.json"))["results"]}
if __name__ == "__main__":
    run, pair, H = sys.argv[1], sys.argv[2], int(sys.argv[3])
    T = int(sys.argv[4]) if len(sys.argv) > 4 else 50
    R = load(run, pair); cjk = pair.split("_")[-1] in ("ja", "zh")
    for i in SAMPLE:
        o = " ".join(R[i]["output"].split())
        rp = rep(o, 10, True) if cjk else rep(o, 4)
        print(f"#{i}{' [REP %.2f]' % rp if rp >= .3 else ''} {o[:H]} … {o[-T:]}")
