import json, csv
exec(open('scores.py').read())
old = json.load(open('/home/claude/judge/claude_judge_scores.json'))['runs']
S["L24_a1_raw_all/de_to_ru"] = [i['score'] for i in old['steer_de_ru_L24_a1']['items']]
S["L24_a1_raw_all/de_to_ko"] = [i['score'] for i in old['steer_de_ko_L24_a1']['items']]
S["L24_a1_con-b1/de_to_ru"] = [i['score'] for i in old['steer_de_ru_L24_a1_con-b1']['items']]
S["L24_a1_con-b1/de_to_ar"] = [i['score'] for i in old['steer_de_ar_L24_a1_con-b1']['items']]
S["L24_a0.75_raw_all/de_to_ja"] = [i['score'] for i in old['steer_de_ja_L24_a0.75']['items']]
lfs = {}
for r in csv.DictReader(open('/mnt/user-data/attachments/ecd9b4be-f1ad-50dc-bced-fd5eb3e484fb/6a08f8a8-diffmean_sweep_tiny-aya-global.csv')):
    if r['k'] == '30': lfs[f"{r['run']}/{r['src']}_to_{r['tgt']}"] = float(r['LFS'])
H = lambda a, b: 0 if a + b == 0 else 2*a*b/(a+b)
rows = {}
for k, v in S.items():
    o = sum(v)/(2*len(v)); l = lfs[k]
    rows[k] = dict(LFS=l, OR=o, LSS=H(l, o), n0=v.count(0), n1=v.count(1))
pairs = ["de_to_en","de_to_ko","de_to_hi","de_to_ru","zh_to_ko","de_to_ar","ja_to_ru","hi_to_ar","de_to_ja","de_to_zh","ru_to_ja"]
def overall(keys):
    L_ = sum(rows[k]['LFS'] for k in keys)/len(keys); O = sum(rows[k]['OR'] for k in keys)/len(keys)
    return L_, O, H(L_, O), sum(rows[k]['LSS'] for k in keys)/len(keys)
fixed = [f"L24_a1_raw_all/{p}" for p in pairs]
best = []
for p in pairs:
    c = [k for k in rows if k.endswith("/"+p)]
    b = max(c, key=lambda k: rows[k]['LSS']); best.append(b)
    print(p, " | ".join(f"{k.split('/')[0]} L{rows[k]['LFS']:.2f} O{rows[k]['OR']:.3f} S{rows[k]['LSS']:.3f} (0:{rows[k]['n0']},1:{rows[k]['n1']})" for k in sorted(c)), "-> BEST", b.split('/')[0])
print("fixed", overall(fixed)); print("best", overall(best))
best_noc = [b if 'con' not in b else "L28_a1_raw_all/de_to_ru" for b in best]; print("best w/o contrastive", overall(best_noc))
json.dump({"rows": rows, "fixed": fixed, "best": best}, open("final_rows.json", "w"), indent=1)
