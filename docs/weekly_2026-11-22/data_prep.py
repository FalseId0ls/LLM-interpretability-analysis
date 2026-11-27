"""All numbers for the weekly report, computed from the downloaded result files."""
import glob
import json
import sys
from collections import defaultdict

sys.path.insert(0, "/home/claude/sweep6/steering_sweep6")
from textmetrics import loop_info  # noqa: E402

D = "/home/claude/analysis/data"
G = f"{D}/generations"
CONF = "/home/claude/sweep6/steering_sweep6/configs"
STAGES = ["night", "sweep2", "vocab", "sweep3", "sweep4", "sweep5"]
MODELS = [("Llama-3.1-8B-Instruct", "Llama-3.1-8B", "llama"), ("tiny-aya-global", "tiny-aya", "aya")]
TRACKS = ["t2", "t3", "bonus"]
LOW = ["cs", "el", "fa", "vi", "uk", "mt", "no", "sw", "th", "tr"]


def sc(v):
    return v.get("lss", v.get("rss"))


def q(v):
    return v.get("or", v.get("rr"))


def load_pairs(pattern):
    out = {}
    for f in sorted(glob.glob(pattern, recursive=True)):
        out.update(json.load(open(f))["by_pair"])
    return out


def by_target(bp, key=sc):
    acc = defaultdict(list)
    for v in bp.values():
        acc[v["target"]].append(key(v))
    return {t: sum(x) / len(x) for t, x in acc.items()}


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


R = {}
# ---- baselines and final mosaic
R["baseline"], R["final"], R["final_bp"], R["base_bp"] = {}, {}, {}, {}
for m, _, _ in MODELS:
    for tr in TRACKS:
        b = load_pairs(f"{D}/reports/full-kall/{m}/{tr}/**/full/scores.json")
        f = load_pairs(f"{G}/sweep5/{m}/{tr}/mos1024_*/scores.json")
        R["base_bp"][(m, tr)], R["final_bp"][(m, tr)] = b, f
        R["baseline"][(m, tr)] = {"pairs": len(b), "lfs": mean(v["lfs"] for v in b.values()),
                                  "q": mean(q(v) for v in b.values()), "score": mean(sc(v) for v in b.values())}
        R["final"][(m, tr)] = {"pairs": len(f), "lfs": mean(v["lfs"] for v in f.values()),
                               "q": mean(q(v) for v in f.values()), "score": mean(sc(v) for v in f.values())}

# ---- per-target best by stage (256 tokens, complete source coverage), best single config
R["stage_best"], R["single_best"], R["composite"] = {}, {}, {}
for m, _, _ in MODELS:
    for tr in TRACKS:
        nsrc = defaultdict(int)
        for v in R["base_bp"][(m, tr)].values():
            nsrc[v["target"]] += 1
        targets = sorted(nsrc)
        need = sum(nsrc.values())
        best, hist, singles = {}, [], []
        for st in STAGES:
            for f in sorted(glob.glob(f"{G}/{st}/{m}/{tr}/*/scores.json")):
                run = f.split("/")[-2]
                if run.startswith(("mos1024", "L_")):
                    continue
                bp = json.load(open(f))["by_pair"]
                if len(bp) == need:
                    singles.append((mean(sc(v) for v in bp.values()), f"{st}:{run}"))
                per = defaultdict(list)
                for v in bp.values():
                    per[v["target"]].append(sc(v))
                for t, xs in per.items():
                    if len(xs) == nsrc[t]:
                        s = sum(xs) / len(xs)
                        if t not in best or s > best[t][0]:
                            best[t] = (s, f"{st}:{run}")
            hist.append({t: best.get(t) for t in targets})
        R["stage_best"][(m, tr)] = hist
        R["composite"][(m, tr)] = [mean(h[t][0] for t in targets) if all(h[t] for t in targets) else None for h in hist]
        R["single_best"][(m, tr)] = max(singles)

# ---- volume
R["volume"] = {}
for st in STAGES + ["full-kall"]:
    files = glob.glob(f"{G}/{st}/*/*/**/*_to_*.json", recursive=True)
    R["volume"][st] = (len({f.rsplit("/", 1)[0] for f in files}), len(files))

# ---- Llama mt + sw: pooled answer-level comparison of methods
RUNS_MTSW = [("night:L16_a1", "DiffMean L16, α 1 (night default)"),
             ("sweep2:weak_a0.5", "DiffMean L16, α 0.5"),
             ("sweep2:weak_a0.75", "DiffMean L16, α 0.75"),
             ("sweep2:L14_a1", "DiffMean L14, α 1"),
             ("vocab:mtsw_a0.75_voc4", "α 0.75 + vocabulary direction Δ 4"),
             ("sweep3:win16", "window 16 (prompt + first 16 tokens)"),
             ("sweep3:dec64", "decay to 0.3 over 64 tokens"),
             ("sweep4:win8_trig", "window 8 + token trigger"),
             ("sweep4:win16_qual7", "window 16 + quality vector (L7)"),
             ("sweep4:onevsrest_win16", "one-vs-rest vector + window 16"),
             ("sweep5:instr16_a1", "instruction vector L16"),
             ("sweep5:win16_repmid100", "window 16 + 100 repetition neurons off"),
             ("sweep5:win16_renorm", "window 16 + norm preserved"),
             ("sweep5:rot10", "rotation 10° (angular steering)"),
             ("sweep5:mos1024_B", "final mosaic, 1024 tokens")]
R["mtsw"] = []
for key, label in RUNS_MTSW:
    st, run = key.split(":")
    f = f"{G}/{st}/Llama-3.1-8B-Instruct/t2/{run}/items.jsonl"
    it = [json.loads(line) for line in open(f, encoding="utf-8")]
    it = [r for r in it if r["target"] in ("mt", "sw")]
    rated = [r for r in it if r["rating"] is not None]
    lfs = mean(r["lfs"] for r in it)
    orv = sum(r["rating"] for r in rated) / (2 * len(rated))
    loop = 100 * sum(loop_info(r["output"])[1] in ("chars", "ngram") for r in it) / len(it)
    R["mtsw"].append((label, key, lfs, orv, loop, 2 * lfs * orv / (lfs + orv) if lfs + orv else 0.0))
bp = R["base_bp"][("Llama-3.1-8B-Instruct", "t2")]
sel = [v for v in bp.values() if v["target"] in ("mt", "sw")]
lfs, orv = mean(v["lfs"] for v in sel), mean(v["or"] for v in sel)
R["mtsw_prompt"] = ("prompt (official baseline, 1024 tokens)", lfs, orv, 2 * lfs * orv / (lfs + orv))

# ---- bonus details
R["bonus"] = {}
for m, _, _ in MODELS:
    f = R["final_bp"][(m, "bonus")]
    same = [v for v in f.values() if v["source"] == v["target"]]
    cross = [v for v in f.values() if v["source"] != v["target"]]
    R["bonus"][m] = {"same_rr": mean(v["rr"] for v in same), "cross_rr": mean(v["rr"] for v in cross),
                     "same_rss": mean(v["rss"] for v in same), "cross_rss": mean(v["rss"] for v in cross),
                     "ko_en": f["ko_to_en"]["rss"], "ja_en": f["ja_to_en"]["rss"]}
b2 = load_pairs(f"{G}/sweep2/Llama-3.1-8B-Instruct/bonus/ref10/scores.json")
R["bonus_ref10_ko_en"] = b2["ko_to_en"]["rss"]

# ---- mosaic configurations
R["mosaic"] = {}
for m, _, key in MODELS:
    for tr in TRACKS:
        R["mosaic"][(m, tr)] = {c["targets"][0]: c for c in json.load(open(f"{CONF}/{key}_{tr}_mosaic.json"))}

R["halves"] = open(f"{D}/halves.txt").read()
R["lid_ceiling"] = open(f"{D}/lid_ceiling.txt").read()

if __name__ == "__main__":
    for k in ("baseline", "final"):
        for kk, v in R[k].items():
            print(k, kk, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})
    for kk, v in R["composite"].items():
        print("composite", kk, [round(x, 3) if x else None for x in v], "single", R["single_best"][kk])
    print(R["volume"])
    for r in R["mtsw"]:
        print(f"{r[0]:<45} LFS {r[2]:.3f} OR {r[3]:.3f} loop {r[4]:5.1f} LSS {r[5]:.3f}")
    print(R["mtsw_prompt"])
    print(R["bonus"], R["bonus_ref10_ko_en"])

# ---- remaining-error details (final mosaic, Llama Track 2)
from collections import Counter  # noqa: E402
R["fail"] = {}
for part, ts in (("mos1024_B", ("mt", "sw")), ("mos1024_A", ("fa",))):
    it = [json.loads(line) for line in open(f"{G}/sweep5/Llama-3.1-8B-Instruct/t2/{part}/items.jsonl", encoding="utf-8")]
    for t in ts:
        a = [r for r in it if r["target"] == t]
        bad = [r for r in a if not r["lfs"]]
        ok = [r for r in a if r["lfs"]]
        unk = [r for r in bad if r["pred_lang"] == "unk"]
        isloop = lambda r: loop_info(r["output"])[1] in ("chars", "ngram")  # noqa: E731
        R["fail"][t] = {"n": len(a), "bad": len(bad), "labels": Counter(r["pred_lang"] for r in bad),
                        "unk": len(unk), "unk_loop": sum(map(isloop, unk)) / max(1, len(unk)),
                        "ok_loop": sum(map(isloop, ok)) / max(1, len(ok)),
                        "unk_rating": sum(r["rating"] or 0 for r in unk) / max(1, len(unk)),
                        "ok_rating": sum(r["rating"] or 0 for r in ok) / max(1, len(ok))}

# ---- Llama prompting baseline: which script do the answers use (non-Latin targets)?
import unicodedata  # noqa: E402
TSCRIPT = {"el": "GREEK", "fa": "ARABIC", "uk": "CYRILLIC", "th": "THAI", "ru": "CYRILLIC", "ja": "CJK"}
SSCRIPT = {"ar": "ARABIC", "ru": "CYRILLIC", "hi": "DEVANAGARI", "ko": "HANGUL", "zh": "CJK", "ja": "CJK", "el": "GREEK",
           "fa": "ARABIC", "uk": "CYRILLIC", "th": "THAI"}


def _script(ch):
    try:
        n = unicodedata.name(ch)
    except ValueError:
        return None
    for s in ("LATIN", "GREEK", "CYRILLIC", "ARABIC", "THAI", "DEVANAGARI", "HANGUL"):
        if n.startswith(s):
            return s
    if "CJK" in n or n.startswith(("HIRAGANA", "KATAKANA")):
        return "CJK"
    return None


R["prompt_script"] = {}
for tr, pat in (("t2", "t2/english/*_to_*.json"), ("t3", "t3/*/english/*_to_*.json")):
    cnt, n = Counter(), 0
    for f in glob.glob(f"{G}/full-kall/Llama-3.1-8B-Instruct/{pat}"):
        d = json.load(open(f))
        s, t = d["source_language"], d["target_language"]
        if t not in TSCRIPT:
            continue
        for r in d["results"]:
            c = Counter(x for x in map(_script, r["output"]) if x)
            dom = c.most_common(1)[0][0] if c else None
            n += 1
            if dom == TSCRIPT[t]:
                cnt["target"] += 1
            elif s in SSCRIPT and dom == SSCRIPT[s]:
                cnt["source"] += 1
            elif dom == "LATIN":
                cnt["latin"] += 1
            else:
                cnt["other"] += 1
    R["prompt_script"][tr] = {k: v / n for k, v in cnt.items()} | {"n": n}

if __name__ == "__main__":
    print(R["fail"])
    print(R["prompt_script"])
