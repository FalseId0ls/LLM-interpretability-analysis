import json, glob
from collections import defaultdict
P = "analysis/data"
def m(d): return d.get("lss", d.get("rss"))
runs = defaultdict(dict); paths = {}
for f in glob.glob(f"{P}/generations/*/*/*/*/scores.json"):
    st, model, tr, run = f.split("/")[-5:-1]
    if st == "full-kall" or run.startswith("L_"): continue
    runs[(model, tr)][f"{st}:{run}"] = json.load(open(f))["by_pair"]
    paths[(model, tr, f"{st}:{run}")] = f.rsplit("/", 1)[0]
base = defaultdict(dict)
for f in glob.glob(f"{P}/reports/full-kall/**/full/scores.json", recursive=True):
    rel = f.split("full-kall/")[1].split("/")
    base[(rel[0], rel[1])].update(json.load(open(f))["by_pair"])
GROUPS = {("Llama-3.1-8B-Instruct", "t2"): [["cs", "el", "fa"], ["mt", "no", "sw"], ["th", "tr"], ["uk", "vi"]],
          ("Llama-3.1-8B-Instruct", "t3"): [["ja"], ["ru"], ["de"]],
          ("Llama-3.1-8B-Instruct", "bonus"): [["ar", "de", "en", "es", "fr"], ["hi", "ja", "ko", "ru", "zh"]],
          ("tiny-aya-global", "t2"): [["cs", "el", "fa", "mt", "no"], ["sw", "th", "tr", "uk", "vi"]],
          ("tiny-aya-global", "t3"): [["de", "ja", "ru"]],
          ("tiny-aya-global", "bonus"): [["ar", "de", "en", "es", "fr", "hi", "ja", "ko", "ru", "zh"]]}
DROP = {"neighbors_used", "refusal_layer", "vocab_layer", "pairs", "targets", "out", "name"}
tasks = []
for key, groups in GROUPS.items():
    model, tr = key
    need = defaultdict(set)
    for p, v in base[key].items(): need[v["target"]].add(p)
    cfgs = []
    for gi, grp in enumerate(groups):
        out = f"mos1024_{'ABCD'[gi]}"
        for t in grp:
            full = {r: v for r, v in runs[key].items() if need[t] <= set(v)}
            r = max(full, key=lambda r: sum(m(full[r][p]) for p in need[t]))
            f = sorted(glob.glob(f"{paths[(model, tr, r)]}/*_to_{t}.json"))[0]
            st = json.load(open(f))["steering"]
            c = {k: v for k, v in st.items() if k not in DROP}
            c.update(name=f"mos_{t}", out=out, targets=[t], chosen_from=r)
            cfgs.append(c)
            print(f"{model[:8]} {tr:<6}{t}: {r}")
        tasks.append((model, tr, out))
    short = "llama" if model.startswith("Llama") else "aya"
    json.dump(cfgs, open(f"sweep5/steering_sweep5/configs/{short}_{tr}_mosaic.json", "w"), indent=1, ensure_ascii=False)
print(tasks)
