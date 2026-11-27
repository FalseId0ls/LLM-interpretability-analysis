import json, sys
B = "generations/tiny-aya-global/diffmean/k30_t256/"
def rep(text, n, chars=False):
    t = list(text.replace(" ", "")) if chars else text.split()
    g = [tuple(t[i:i+n]) for i in range(len(t)-n+1)]
    return 0 if not g else 1 - len(set(g))/len(g)
pair, H, T = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
runs = ["L24_a1+nbabl-k8", "L24_a1+srcabl-k16"]
Rs = [{r["question_idx"]: r["output"] for r in json.load(open(f"{B}{x}/{pair}.json"))["results"]} for x in runs]
cjk = pair.endswith(("ja", "zh"))
for i in range(30):
    for tag, R in zip("DF", Rs):
        o = " ".join(R[i].split()); rp = rep(o, 10, True) if cjk else rep(o, 4)
        print(f"{tag}{i}{' [REP %.2f]' % rp if rp >= .3 else ''} {o[:H]} … {o[-T:]}")
