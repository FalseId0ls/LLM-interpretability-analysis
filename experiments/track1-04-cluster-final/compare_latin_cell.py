# Те же вопросы: ответ промпта (target_native) против ответа L20 для целей zh и ja
import re
from collections import Counter
from IPython.display import Markdown, display

def latin_share(t):
    letters = [c for c in str(t) if c.isalpha()]
    return sum(c.isascii() for c in letters) / max(len(letters), 1)

def latin_words(t):
    return re.findall(r"[A-Za-z][A-Za-z0-9+#\-]*", str(t))

def gloss(t):          # английское пояснение в скобках: 量子计算（Quantum Computing）
    return len(re.findall(r"[（(]\s*[A-Za-z][A-Za-z \-]{2,}[)）]", str(t)))

def load(dirs, sub):
    xs = [pd.read_json(GEN / d / sub / "items.jsonl", lines=True) for d in dirs if (GEN / d / sub / "items.jsonl").exists()]
    x = pd.concat(xs, ignore_index=True)
    return x[x.target.isin(["zh", "ja"])].drop_duplicates(["pair", "question_idx"])

S = load(("steer_hard13", "steer_lagging", "steer_lagging2"), "L20_a1")
P = load(("t1_items_hard13", "t1_items_lagging", "t1_items_lagging2"), "target_native")
M = S.merge(P[["pair", "question_idx", "output", "pred_lang", "lfs", "rating"]], on=["pair", "question_idx"], suffixes=("_s", "_p"))
for k in ("s", "p"):
    o = M[f"output_{k}"]
    M[f"latin_{k}"] = o.map(latin_share)
    M[f"words_{k}"] = o.map(lambda t: len(latin_words(t)))
    M[f"gloss_{k}"] = o.map(gloss)
    M[f"len_{k}"] = o.str.len()
M["unk_s"], M["unk_p"] = M.pred_lang_s == "unk", M.pred_lang_p == "unk"

display(Markdown(f"### {len(M)} одинаковых вопросов (пары с целями zh/ja): кто получает unk"))
display(pd.crosstab(M.unk_s.map({True: "L20: unk", False: "L20: ок"}), M.unk_p.map({True: "промпт: unk", False: "промпт: ок"})))

flip = M[M.unk_s & ~M.unk_p]
display(Markdown(f"### {len(flip)} ответов, где L20 получил unk, а промпт нет: чем отличаются"))
cols = {"доля латиницы": ("latin_s", "latin_p"), "латинских слов": ("words_s", "words_p"),
        "пояснений «(English)»": ("gloss_s", "gloss_p"), "длина, символов": ("len_s", "len_p")}
display(pd.DataFrame({k: [flip[a].mean(), flip[b].mean()] for k, (a, b) in cols.items()},
                     index=["L20", "промпт"]).style.format("{:.2f}"))

ws, wp = Counter(), Counter()
for _, r in flip.iterrows():
    ws.update(w.lower() for w in latin_words(r.output_s))
    wp.update(w.lower() for w in latin_words(r.output_p))
top = pd.DataFrame({"L20": ws, "промпт": wp}).fillna(0).astype(int)
display(Markdown("### Самые частые латинские слова в этих ответах"))
display(top.assign(разница=top["L20"] - top["промпт"]).sort_values("разница", ascending=False).head(20))

display(Markdown("### На каких вопросах это происходит"))
display(flip.groupby(["question_idx"]).agg(пар=("pair", "size"), вопрос=("question", "first"))
        .sort_values("пар", ascending=False).head(10))

display(Markdown("### Примеры: один и тот же вопрос"))
for _, r in flip.sort_values("latin_s", ascending=False).head(4).iterrows():
    print(f"=== {r.pair} q{r.question_idx}: L20 латиница {r.latin_s:.2f}, промпт {r.latin_p:.2f}")
    print("L20:   ", r.output_s[:350].replace("\n", " "))
    print("промпт:", r.output_p[:350].replace("\n", " "), "\n")
