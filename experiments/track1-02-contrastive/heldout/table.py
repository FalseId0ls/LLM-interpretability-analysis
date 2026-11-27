import json
exec(open('scores.py').read())
H = lambda a, b: 0 if a + b == 0 else 2*a*b/(a+b)
P = ["de_to_en","de_to_ko","zh_to_ko","de_to_ar","hi_to_ar","de_to_hi","de_to_ja","ja_to_ru","ru_to_ja","de_to_ru","de_to_zh"]
LFS = {  # questions 30–69, n = 40, from the run logs
 "L24_a1_raw_all": dict(de_to_en=1, de_to_ko=1, zh_to_ko=1, de_to_ar=.975, hi_to_ar=.975, de_to_hi=.975, de_to_ja=.95, ja_to_ru=.95, ru_to_ja=.95, de_to_ru=.875, de_to_zh=.85),
 "prompt_target_native": dict(de_to_en=1, de_to_ko=1, zh_to_ko=1, de_to_ar=1, hi_to_ar=.975, de_to_hi=1, de_to_ja=.95, ja_to_ru=.975, ru_to_ja=.925, de_to_ru=.975, de_to_zh=.975),
 "prompt_english": dict(de_to_en=1, de_to_ko=1, zh_to_ko=.975, de_to_ar=.975, hi_to_ar=.90, de_to_hi=1, de_to_ja=.975, ja_to_ru=.975, ru_to_ja=.95, de_to_ru=.975, de_to_zh=.875),
 "L24_a1_con-b1": dict(de_to_ru=.975)}
OR = {k: sum(v)/(2*len(v)) for k, v in S.items()}
def method(run, override=None):
    rows = {}
    for p in P:
        r = override if (override and p == "de_to_ru") else run
        l = LFS[r][p]; o = OR.get(f"{r}/{p}")
        rows[p] = (l, o, H(l, o) if o is not None else None)
    ml = sum(x[0] for x in rows.values())/len(P)
    os_ = [x[1] for x in rows.values() if x[1] is not None]
    mo = sum(os_)/len(os_) if len(os_) == len(P) else None
    return rows, ml, mo, (H(ml, mo) if mo is not None else None)
M = {"steer": method("L24_a1_raw_all"), "steer+con": method("L24_a1_raw_all", "L24_a1_con-b1"),
     "prompt_tn": method("prompt_target_native"), "prompt_en": method("prompt_english")}
f = lambda x: "–" if x is None else f"{x:.3f}"
L = ["# Held-out comparison · tiny-aya-global · questions 30–69", "",
     "LFS: all 40 held-out questions (fastText, as evaluate.py). OR: judge = Claude with the official rubric, sample of 20 questions per pair (30–34, 40–44, 50–54, 60–64), score/2.",
     "LSS = harmonic mean per pair; overall = harmonic mean of mean LFS and mean OR (evaluate.py). Prompt with the English instruction: LFS only (not judged).", "",
     "| pair | steer L24 α1 LFS / OR / LSS | steer, ru contrastive LSS | prompt target-native LFS / OR / LSS | prompt English LFS |", "|---|---|---|---|---|"]
for p in P:
    s, c, t, e = (M[k][0][p] for k in ("steer", "steer+con", "prompt_tn", "prompt_en"))
    L.append(f"| {p.replace('_to_','→')} | {s[0]:.3f} / {f(s[1])} / {f(s[2])} | {f(c[2])} | {t[0]:.3f} / {f(t[1])} / {f(t[2])} | {e[0]:.3f} |")
L.append(f"| **overall** | **{M['steer'][1]:.3f} / {f(M['steer'][2])} / {f(M['steer'][3])}** | **{f(M['steer+con'][3])}** | **{M['prompt_tn'][1]:.3f} / {f(M['prompt_tn'][2])} / {f(M['prompt_tn'][3])}** | **{M['prompt_en'][1]:.3f}** |")
cats = {"common sense (30–34)": range(0,5), "Fermi estimates (40–44)": range(5,10), "what-if (50–54)": range(10,15), "writing (60–64)": range(15,20)}
L += ["", "## OR by category (sampled questions, mean over 11 pairs)", "", "| category | steer L24 α1 | prompt target-native |", "|---|---|---|"]
for c, rg in cats.items():
    vals = [sum(S[f"{r}/{p}"][i] for p in P for i in rg)/(2*5*len(P)) for r in ("L24_a1_raw_all", "prompt_target_native")]
    L.append(f"| {c} | {vals[0]:.3f} | {vals[1]:.3f} |")
L += ["", "Judge counts: " + "; ".join(f"{k}: 0×{v.count(0)}, 1×{v.count(1)}" for k, v in S.items() if v.count(0) or v.count(1))]
open("Steering_heldout_q30-69_tiny-aya.md", "w").write("\n".join(L) + "\n")
json.dump({"sample_idx": [*range(30,35),*range(40,45),*range(50,55),*range(60,65)], "scores": S}, open("claude_judge_heldout.json", "w"), indent=1)
print("\n".join(L))
