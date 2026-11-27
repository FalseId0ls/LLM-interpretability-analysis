import sys
from dump import load, SAMPLE, rep
pair, H, T = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
runs = sys.argv[4:] or ["L24_a1_raw_all", "prompt_target_native"]
Rs = [load(r, pair) for r in runs]; cjk = pair.split("_")[-1] in ("ja", "zh")
for i in SAMPLE:
    for tag, R in zip("SPXY", Rs):
        o = " ".join(R[i]["output"].split()); rp = rep(o, 10, True) if cjk else rep(o, 4)
        print(f"{tag}{i}{' [REP %.2f]' % rp if rp >= .3 else ''} {o[:H]} … {o[-T:]}")
