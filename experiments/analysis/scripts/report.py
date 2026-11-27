"""Tables (CSV + Markdown) and paper figures (PDF + PNG) from answers.pkl."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_pickle(sys.argv[1])
OUT = Path(sys.argv[2]); (OUT / "tables").mkdir(parents=True, exist_ok=True); (OUT / "figures").mkdir(exist_ok=True)
EN = [l.strip() for l in open(sys.argv[3], encoding="utf-8")]

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 200})
df["bin"] = pd.cut(df.latin, [-1, 0.10, 0.5, 2], labels=["clean", "mixed", "latin"])
DEFAULT = {("Llama-3.1-8B", "t2"): "L16_a1", ("tiny-aya", "t2"): "L16_a1",
           ("Llama-3.1-8B", "t3"): "L16_a1", ("tiny-aya", "t3"): "t1recipe",
           ("Llama-3.1-8B", "bonus"): "ref10", ("tiny-aya", "bonus"): "ref50"}


def save(t, name, index=True):
    t.to_csv(OUT / "tables" / f"{name}.csv", index=index)
    (OUT / "tables" / f"{name}.md").write_text(t.to_markdown(index=index, floatfmt=".3f"), encoding="utf-8")


def pct(x):
    return (100 * x).round(1)


# 1. loops per run (+ prompt on a comparable prefix and on the full 1024-token answer)
g = df.groupby(["model", "track", "kind", "run"]).agg(
    answers=("loop", "size"), loop_pct=("loop", "mean"), repeated_sentence_pct=("rep_segment", "mean"),
    loop_full_answer_pct=("loop_full", lambda x: x.astype(float).mean()), mean_rating=("rating", "mean")).reset_index()
for c in ("loop_pct", "repeated_sentence_pct", "loop_full_answer_pct"):
    g[c] = pct(g[c])
save(g.round(3), "loops_by_run", index=False)

s = df[(df.kind == "steer") & df.track.isin(["t2", "t3"])]
lr = s.groupby("loop").agg(answers=("rating", "size"), mean_rating=("rating", "mean"),
                           rating0_pct=("rating", lambda r: (r == 0).mean()), lfs=("lfs", "mean"))
lr["rating0_pct"] = pct(lr["rating0_pct"]); save(lr.round(3), "rating_given_loop")

# 2. loops per target: default steering vs prompt, Tracks 2 and bonus
rows = []
for (m, tr), run in DEFAULT.items():
    if tr == "t3":
        continue
    for kind, r in (("steering " + run, run), ("prompt", "prompt")):
        x = df[(df.model == m) & (df.track == tr) & (df.run == r)]
        for t, v in x.groupby("target").loop.mean().items():
            rows.append({"model": m, "track": tr, "method": kind, "target": t, "loop_pct": round(100 * v, 1)})
lt = pd.DataFrame(rows).pivot_table(index=["model", "track", "method"], columns="target", values="loop_pct")
save(lt, "loops_by_target")

# 3. Latin script in non-Latin targets: clean / mixed / whole answer in Latin script
rows = []
for (m, tr), run in DEFAULT.items():
    for kind, r in (("steering", run), ("prompt", "prompt")):
        x = df[(df.model == m) & (df.track == tr) & (df.run == r) & df.nonlatin_target]
        b = x.bin.value_counts(normalize=True)
        rows.append({"model": m, "track": tr, "method": kind, "answers": len(x),
                     "clean_pct": pct(b.get("clean", 0)), "mixed_10_50_pct": pct(b.get("mixed", 0)),
                     "latin_over_50_pct": pct(b.get("latin", 0))})
save(pd.DataFrame(rows), "latin_script_nonlatin_targets", index=False)

x = s[s.nonlatin_target]
lfs_bin = x.groupby(["model", "bin"], observed=True).agg(answers=("lfs", "size"), lfs=("lfs", "mean"),
                                                          mean_rating=("rating", "mean")).round(3)
save(lfs_bin, "lfs_by_script_mix")
mix_t = x[x.bin == "mixed"].groupby(["model", "target"]).lfs.mean().unstack().round(2)
save(mix_t, "lfs_of_mixed_answers_by_target")

dq = x[x.run.isin(["L16_a1", "t1recipe"])]
qm = dq.groupby("q").apply(lambda gg: (gg.bin == "mixed").mean(), include_groups=False).sort_values(ascending=False)
qt = pd.DataFrame({"question": [EN[i] for i in qm.index], "category": [["generic", "knowledge", "roleplay",
                   "common-sense", "fermi", "counterfactual", "writing"][i // 10] for i in qm.index],
                   "mixed_script_pct": pct(qm.values)}, index=[f"q{i}" for i in qm.index])
save(qt.head(15), "mixed_script_top_questions")

# 4. topics: default steering run, LFS / OR / loops / rating-0 by category
rows = []
for (m, tr), run in DEFAULT.items():
    if tr == "bonus":
        continue
    xx = df[(df.model == m) & (df.track == tr) & (df.run == run)]
    for c, gg in xx.groupby("cat"):
        rows.append({"model": m, "track": tr, "run": run, "category": c, "LFS": gg.lfs.mean(), "OR": gg.rating.mean() / 2,
                     "loop_pct": 100 * gg.loop.mean(), "rating0_pct": 100 * (gg.rating == 0).mean(),
                     "mixed_script_pct_nonlatin": 100 * (gg[gg.nonlatin_target].bin == "mixed").mean()
                     if gg.nonlatin_target.any() else None})
save(pd.DataFrame(rows).round(3), "topics_default_runs", index=False)

# English answers for Latin-script targets
y = s[~s.nonlatin_target].assign(english=lambda d: d.pred_lang == "en")
en_t = y.groupby(["model", "run"]).english.mean().mul(100).round(2).unstack(0)
save(en_t, "english_answers_by_run")
en_c = y[y.run.isin(["L16_a1", "t1recipe", "con16"])].groupby(["model", "cat"]).english.mean().mul(100).round(2).unstack(0)
save(en_c, "english_answers_by_topic")

# 5. bonus: loops per target for every refusal run
bl = df[df.track == "bonus"].pivot_table(index=["model", "run"], columns="target", values="loop").mul(100).round(1)
save(bl, "bonus_loops_by_target")

# ---------- figures ----------
def fig_layers():
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for m, color, runs in (("Llama-3.1-8B", BLUE, ["L12_a1", "L14_a1", "L15_a1", "L16_a1", "L17_a1", "L18_a1", "L20_a1"]),
                           ("tiny-aya", ORANGE, ["L12_a1", "L14_a1", "L16_a1", "L20_a1"])):
        xx = df[(df.model == m) & (df.track == "t2") & df.run.isin(runs)]
        v = xx.groupby("run").loop.mean().mul(100)
        layers = [int(r[1:3]) for r in runs]
        ax.plot(layers, [v[r] for r in runs], color=color, lw=2, marker="o", ms=4.5, label=f"{m}: steering, α = 1")
        p = 100 * df[(df.model == m) & (df.track == "t2") & (df.run == "prompt")].loop.mean()
        ax.axhline(p, color=color, lw=1.2, ls=(0, (3, 3)), label=f"{m}: prompt ({p:.1f}%)")
    ax.set_xlabel("steering layer (Track 2, all 100 pairs)")
    ax.set_ylabel("answers with a loop, %")
    ax.set_xlim(11.5, 20.5); ax.set_ylim(0, None)
    ax.legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / "figures" / f"fig1_loops_vs_layer.{ext}")
    plt.close(fig)


def fig_targets():
    m = "Llama-3.1-8B"
    st = df[(df.model == m) & (df.track == "t2") & (df.run == "L16_a1")].groupby("target").loop.mean().mul(100)
    pr = df[(df.model == m) & (df.track == "t2") & (df.run == "prompt")].groupby("target").loop.mean().mul(100)
    order = st.sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    xs = range(len(order)); w = 0.38
    ax.bar([i - w / 2 - 0.01 for i in xs], [st[t] for t in order], w, color=BLUE, label="steering (L16, α = 1)")
    ax.bar([i + w / 2 + 0.01 for i in xs], [pr[t] for t in order], w, color=ORANGE, label="prompt (first 256 tokens)")
    for i, t in enumerate(order[:2]):
        ax.text(i - w / 2, st[t] + 1.5, f"{st[t]:.0f}%", ha="center", fontsize=7, color=INK)
    ax.set_xticks(list(xs)); ax.set_xticklabels(order)
    ax.set_ylabel("answers with a loop, %"); ax.set_xlabel("target language (Llama-3.1-8B, Track 2)")
    ax.legend(fontsize=7.5); fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / "figures" / f"fig2_llama_loops_by_target.{ext}")
    plt.close(fig)


def fig_mixed_questions():
    top = qt.head(8).iloc[::-1]
    labels = [f"{i}: {q[:46]}{'…' if len(q) > 46 else ''}" for i, q in zip(top.index, top.question)]
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    ax.barh(range(len(top)), top.mixed_script_pct, color=BLUE, height=0.62)
    for i, v in enumerate(top.mixed_script_pct):
        ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=7, color=INK)
    ax.set_yticks(range(len(top))); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("answers with 10–50% Latin letters, %")
    ax.grid(axis="y", visible=False); ax.set_xlim(0, 100); fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / "figures" / f"fig3_mixed_script_questions.{ext}")
    plt.close(fig)


def fig_alpha():
    xx = df[(df.model == "Llama-3.1-8B") & (df.track == "t2") & df.target.isin(["mt", "sw"])]
    runs = [("weak_a0.25", 0.25), ("weak_a0.5", 0.5), ("weak_a0.75", 0.75), ("L16_a1", 1.0)]
    lfs = [xx[xx.run == r].lfs.mean() for r, _ in runs]
    orv = [xx[xx.run == r].rating.mean() / 2 for r, _ in runs]
    a = [v for _, v in runs]
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    ax.plot(a, lfs, color=BLUE, lw=2, marker="o", ms=4.5, label="language (LFS)")
    ax.plot(a, orv, color=ORANGE, lw=2, marker="o", ms=4.5, label="relevance (OR)")
    ax.set_xlabel("steering strength α (layer 16)"); ax.set_ylabel("score")
    ax.set_ylim(0, 1.05); ax.set_xticks(a)
    ax.set_title("Llama-3.1-8B, targets mt + sw", fontsize=8.5, color=INK, loc="left")
    ax.legend(fontsize=7.5, loc="center left"); fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / "figures" / f"fig4_llama_mt_sw_alpha.{ext}")
    plt.close(fig)


fig_layers(); fig_targets(); fig_mixed_questions(); fig_alpha()
print(sorted(p.name for p in (OUT / "tables").glob("*.md")))
print(sorted(p.name for p in (OUT / "figures").glob("*.png")))
