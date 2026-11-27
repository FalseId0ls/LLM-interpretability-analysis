# Разбивка оставшейся потери LSS steering по причинам и парам (лучший вариант для каждой пары, как в оценке ≈ 0.979)
import pandas as pd
from IPython.display import Markdown, display
H = lambda a, b: 0.0 if a + b == 0 else 2 * a * b / (a + b)

cands = {"04 L24": GEN / "diffmean90" / "L24_a1" / "items.jsonl",
         "05 L24+контр. (вопр. 30–69)": GEN / "diffmean90" / "q30-70" / "L24_a1_con-b0.5" / "items.jsonl"}
for nb, d in (("06", "steer_es_fr"), ("07", "steer_hard13"), ("08", "steer_lagging"), ("09", "steer_lagging2")):
    if (GEN / d).exists():
        for sub in sorted((GEN / d).iterdir()):
            if (sub / "items.jsonl").exists():
                cands[f"{nb} {sub.name}"] = sub / "items.jsonl"
parts = []
for label, p in cands.items():
    if p.exists():
        x = pd.read_json(p, lines=True)
        parts.append(x[["pair", "source", "target", "question_idx", "lfs", "rating", "pred_lang", "output"]].assign(src=label))
X = pd.concat(parts, ignore_index=True)
print(f"источников: {len(parts)}, пар: {X.pair.nunique()}")

# лучший вариант для каждой пары по LSS
def pair_lss(g):
    return H(g.lfs.mean(), g.rating.mean() / 2)
score = X.groupby(["pair", "src"]).apply(pair_lss).rename("LSS").reset_index()
best = score.loc[score.groupby("pair").LSS.idxmax()].set_index("pair")
B = X.merge(best[["src"]].reset_index(), on=["pair", "src"])

def latin_share(t):
    letters = [c for c in str(t) if c.isalpha()]
    return sum(c.isascii() for c in letters) / max(len(letters), 1)

def lang_err(r):
    if r.lfs == 1:
        return None
    if r.pred_lang == "unk":
        return "язык: unk (латиница в CJK)" if r.target in ("zh", "ja") and latin_share(r.output) > 0.10 else "язык: unk (прочее)"
    if r.pred_lang == "en":
        return "язык: английский"
    return "язык: другой язык"

B["ошибка языка"] = B.apply(lang_err, axis=1)
n_q = B.groupby("pair").question_idx.transform("size")
n_pairs = B.pair.nunique()
# вклад каждого ответа в (1 − LSS) среднего по парам: ½·(1−lfs)/n_q/n_pairs + ½·(1 − rating/2)/n_q/n_pairs
B["w"] = 1 / (2 * n_q * n_pairs)
rows = []
for _, r in B.iterrows():
    if isinstance(r["ошибка языка"], str):
        rows.append((r.pair, r.target, r["ошибка языка"], r.w))
    if pd.notna(r.rating) and r.rating < 2:
        rows.append((r.pair, r.target, "качество: оценка 1" if r.rating == 1 else "качество: оценка 0",
                     r.w * (1 - r.rating / 2)))
C = pd.DataFrame(rows, columns=["pair", "target", "причина", "потеря"])

total = 1 - best.LSS.mean()
display(Markdown(f"### Потеря steering: 1 − LSS = {total:.4f} ({n_pairs} пар). "
                 f"Сумма вкладов (линейное приближение) = {C['потеря'].sum():.4f}"))
by_cause = C.groupby("причина")["потеря"].sum().sort_values(ascending=False)
display((by_cause.to_frame("потеря LSS").assign(**{"доля": by_cause / by_cause.sum()}))
        .style.format({"потеря LSS": "{:.4f}", "доля": "{:.0%}"}))

display(Markdown("### По целевому языку (потеря LSS по причинам)"))
display(C.pivot_table(index="target", columns="причина", values="потеря", aggfunc="sum", fill_value=0)
        .assign(всего=lambda d: d.sum(axis=1)).sort_values("всего", ascending=False).style.format("{:.4f}"))

display(Markdown("### 20 пар с наибольшей потерей"))
P = C.pivot_table(index="pair", columns="причина", values="потеря", aggfunc="sum", fill_value=0)
P = P.assign(всего=P.sum(axis=1)).sort_values("всего", ascending=False)
P = P.join(best[["src", "LSS"]])
display(P.head(20).style.format({c: "{:.4f}" for c in P.columns if c not in ("src",)}))
print(f"20 худших пар дают {P.head(20)['всего'].sum() / P['всего'].sum():.0%} всей потери")

display(Markdown("### Какие «другие языки»"))
o = B[B["ошибка языка"] == "язык: другой язык"]
display(o.groupby(["target", "pred_lang"]).size().sort_values(ascending=False).head(15).to_frame("ответов"))
