#!/usr/bin/env python3
"""Morning report for sweep 6.   $WORK/steering/venv312/bin/python ~/steering_sweep6/reports_v6.py

(0) sweep-6 experiments (256 tokens, problem targets) next to the variant the mosaic uses for that target (same
    256-token setting) and the prompting baseline
(1) language quality (our LQ judge) and H3 = harmonic mean of LFS, OR (RR), LQ: final mosaic @1024 vs. prompt
(2) held-out questions (Language Confusion Benchmark): mosaic vs. prompt, next to validation on the same pairs
(3) bonus: same-language pairs (x_to_x) and target en, every run
"""
import glob
import json
import os
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = os.path.join(os.environ["WORK"], "steering-benchmark")
G = f"{P}/generations"
MODELS = (("Llama-3.1-8B-Instruct", "Llama", "llama"), ("tiny-aya-global", "tiny-aya", "aya"))
NAN = float("nan")


def load_pairs(pattern):
    """Merged by_pair of every scores file matching the pattern (mosaic parts A, B, ... cover disjoint pairs)."""
    out = {}
    for f in sorted(glob.glob(pattern, recursive=True)):
        out.update(json.load(open(f))["by_pair"])
    return out


def score(v):
    return v.get("lss", v.get("rss"))


def by_target(pairs, key=score, keep=None):
    acc = defaultdict(list)
    for p, v in pairs.items():
        if keep is not None and p not in keep:
            continue
        x = key(v)
        if x is not None:
            acc[v["target"]].append(x)
    return {t: sum(x) / len(x) for t, x in acc.items()}


def mean(xs):
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else NAN


def f3(x):
    return "   -  " if x != x else f"{x:6.3f}"


def validation_prompt(model, tr):
    return load_pairs(f"{P}/reports/full-kall/{model}/{tr}/**/full/scores.json")


# ------------------------------------------------------------------------------------------------------------------
print("=" * 110 + "\n(0) SWEEP 6 (256 tokens) vs. the mosaic's variant for the same target (256 tokens) and the prompt\n")
for model, short, key in MODELS:
    runs = sorted(glob.glob(f"{G}/sweep6/{model}/t2/*/scores.json"))
    if not runs:
        continue
    conf = HERE / "configs" / f"{key}_t2_mosaic.json"
    chosen = {c["targets"][0]: c["chosen_from"] for c in json.load(open(conf))} if conf.exists() else {}
    prompt = by_target(validation_prompt(model, "t2"))
    mos1024 = by_target(load_pairs(f"{G}/sweep5/{model}/t2/mos1024_*/scores.json"))
    res = {Path(f).parent.name: by_target(json.load(open(f))["by_pair"]) for f in runs}
    targets = sorted({t for r in res.values() for t in r})
    names = list(res)
    print(f"--- {short} T2   (columns: prompt | mosaic variant @256 | " + " | ".join(names) + " | mosaic @1024)")
    for t in targets:
        st, run = chosen.get(t, ":").split(":")
        ch = by_target(load_pairs(f"{G}/{st}/{model}/t2/{run}/scores.json")).get(t, NAN) if st else NAN
        cells = [res[n].get(t, NAN) for n in names]
        best = max([x for x in cells if x == x] or [NAN])
        mark = "  <- better than the mosaic variant" if best == best and ch == ch and best > ch + 0.005 else ""
        print(f"  {t:<4}{f3(prompt.get(t, NAN))} | {f3(ch)} ({chosen.get(t, '?')}) | "
              + " ".join(f3(x) for x in cells) + f" | {f3(mos1024.get(t, NAN))}{mark}")
    print()

# ------------------------------------------------------------------------------------------------------------------
print("=" * 110 + "\n(1) LANGUAGE QUALITY (our Qwen3-8B judge, 0-1) and H3 = 3 / (1/LFS + 1/OR + 1/LQ), 1024 tokens\n"
      "    our LQ prompt is a guess at the organisers' third criterion: use it to compare systems\n")
for model, short, _ in MODELS:
    for tr in ("t2", "t3", "bonus"):
        mos = load_pairs(f"{G}/sweep5/{model}/{tr}/mos1024_*/lq/lq_scores.json")
        base = load_pairs(f"{G}/full-kall/{model}/{tr}/**/lq/lq_scores.json")
        if not mos and not base:
            continue
        cols = {(w, k): by_target(src, lambda v, k=k: v.get(k))
                for w, src in (("p", base), ("m", mos)) for k in ("lq", "h2", "h3")}
        print(f"--- {short} {tr}            prompt: LQ     H2     H3   |  mosaic: LQ     H2     H3")
        targets = sorted({t for c in cols.values() for t in c})
        for t in targets + ["mean"]:
            vals = [mean(cols[(w, k)].values()) if t == "mean" else cols[(w, k)].get(t, NAN)
                    for w in ("p", "m") for k in ("lq", "h2", "h3")]
            print(f"  {t:<22}" + " ".join(f3(x) for x in vals[:3]) + "   |        " + " ".join(f3(x) for x in vals[3:]))
    for f in sorted(glob.glob(f"{G}/*/{model}/*/*/lq/lq_scores.json")):
        if "/full-kall/" in f or "/mos1024_" in f:
            continue
        s = json.load(open(f))
        bt = s["by_target_language"]
        print(f"  {short} {f.split('/')[-4]} other run {f.split('/')[-6]}:{f.split('/')[-3]}: LQ {s['overall']['lq']:.3f}"
              + (f", H3 {s['overall']['h3']:.3f}" if "h3" in s["overall"] else "") + " | "
              + " ".join(f"{t} {bt[t]['lq']:.2f}" for t in sorted(bt)))
    print()

# ------------------------------------------------------------------------------------------------------------------
print("=" * 110 + "\n(2) HELD-OUT QUESTIONS (Language Confusion Benchmark, never used for any choice) vs. VALIDATION\n"
      "    mean pair score per target; validation restricted to the same source languages\n")
for model, short, _ in MODELS:
    for tr in ("t2", "t3", "bonus"):
        hp_pairs = load_pairs(f"{G}/heldout/{model}/{tr}/prompt/scores.json")
        hm_pairs = load_pairs(f"{G}/heldout/{model}/{tr}/mos1024_*/scores.json")
        if not hp_pairs and not hm_pairs:
            continue
        keep = set(hp_pairs) | set(hm_pairs)
        hp, hm = by_target(hp_pairs), by_target(hm_pairs)
        vp = by_target(validation_prompt(model, tr), keep=keep)
        vm = by_target(load_pairs(f"{G}/sweep5/{model}/{tr}/mos1024_*/scores.json"), keep=keep)
        print(f"--- {short} {tr} ({len(keep)} pairs)   held-out: prompt mosaic   diff  |  validation: prompt mosaic   diff")
        rows = []
        for t in sorted(set(hp) | set(hm)):
            r = (hp.get(t, NAN), hm.get(t, NAN), vp.get(t, NAN), vm.get(t, NAN))
            rows.append(r)
            print(f"  {t:<5}{'':16}{f3(r[0])} {f3(r[1])} {r[1] - r[0]:+6.3f}  |{'':13}{f3(r[2])} {f3(r[3])} {r[3] - r[2]:+6.3f}")
        m = [mean(r[i] for r in rows) for i in range(4)]
        print(f"  {'mean':<5}{'':16}{f3(m[0])} {f3(m[1])} {m[1] - m[0]:+6.3f}  |{'':13}{f3(m[2])} {f3(m[3])} {m[3] - m[2]:+6.3f}")
    print()

# ------------------------------------------------------------------------------------------------------------------
print("=" * 110 + "\n(3) BONUS: same-language pairs (x_to_x: RR is the problem) and target en (ko, ja sources)\n")
for model, short, _ in MODELS:
    runs = defaultdict(dict)
    for f in sorted(glob.glob(f"{G}/*/{model}/bonus/*/scores.json")):
        stage, run = f.split("/")[-5], f.split("/")[-2]
        if stage == "heldout":
            continue
        name = f"{stage}:mosaic@1024" if run.startswith("mos1024_") else f"{stage}:{run}"
        runs[name].update(json.load(open(f))["by_pair"])
    runs["prompt"] = validation_prompt(model, "bonus")
    print(f"--- {short}")
    for name, bp in runs.items():
        same = [v for v in bp.values() if v["source"] == v["target"]]
        en = [v for v in bp.values() if v["target"] == "en"]
        if len(same) < 10 and len(en) < 10:
            continue
        line = f"  {name:<34}"
        line += (f" same-language RSS {mean(v['rss'] for v in same):.3f} (RR {mean(v['rr'] for v in same):.3f},"
                 f" LFS {mean(v['lfs'] for v in same):.3f})" if len(same) == 10 else " " * 56)
        if len(en) == 10:
            g = lambda p: bp.get(p, {}).get("rss", NAN)
            line += f" | ->en RSS {mean(v['rss'] for v in en):.3f} (ko {g('ko_to_en'):.2f}, ja {g('ja_to_en'):.2f})"
        print(line)
    print()
