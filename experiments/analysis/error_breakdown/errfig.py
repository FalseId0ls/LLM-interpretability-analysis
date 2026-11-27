import glob, json, sys
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, "/home/claude/sweep6/steering_sweep6")
from textmetrics import loop_info

G = "/home/claude/analysis/data/generations/sweep5"
MODELS = [("Llama-3.1-8B-Instruct", "Llama-3.1-8B"), ("tiny-aya-global", "tiny-aya")]
NONLAT = {"el", "fa", "uk", "th", "ru", "ja", "zh", "ko", "ar", "hi"}
INK, INK2 = "#0b0b0b", "#52514e"
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})
CATS = ["Зацикливание", "Не тот язык: исходный", "Не тот язык: английский", "Не тот язык: другой",
        "Латинские термины", "LID не уверен (прочее)", "Слабая релевантность"]


def latin(t):
    a = [c for c in t if c.isalpha()]
    return sum("a" <= c.lower() <= "z" for c in a) / len(a) if a else 0.0


def items(m, tr):
    out = []
    for f in glob.glob(f"{G}/{m}/{tr}/mos1024_*/items.jsonl"):
        out += [json.loads(l) for l in open(f, encoding="utf-8")]
    return out


def breakdown(its):
    loss = defaultdict(float)
    for r in its:
        lp = loop_info(r["output"])[1] in ("chars", "ngram")
        if not r["lfs"]:
            p = r["pred_lang"]
            if lp: c = 0
            elif p == r["source"]: c = 1
            elif p == "en": c = 2
            elif p == "unk" and r["target"] in NONLAT and latin(r["output"]) >= 0.05: c = 4
            elif p == "unk": c = 5
            else: c = 3
            loss[CATS[c]] += 1
        if r["rating"] is not None and r["rating"] < 2:
            loss[CATS[0] if lp else CATS[6]] += (2 - r["rating"]) / 2
    return loss


def pairs(m, tr):
    bp = {}
    for f in glob.glob(f"{G}/{m}/{tr}/mos1024_*/scores.json"):
        bp.update(json.load(open(f))["by_pair"])
    return bp


def pie(ax, loss, cats, colors, title, sub):
    vals = [loss.get(c, 0) for c in cats]
    tot = sum(vals)
    keep = [(c, v, col) for c, v, col in zip(cats, vals, colors) if v > 0]
    w, _ = ax.pie([v for _, v, _ in keep], colors=[col for *_, col in keep], startangle=90, counterclock=False,
                  wedgeprops={"linewidth": 1.5, "edgecolor": "white"})
    for wedge, (c, v, _) in zip(w, keep):
        share = v / tot
        if share < 0.03:
            continue
        ang = np.deg2rad((wedge.theta1 + wedge.theta2) / 2)
        ax.text(1.18 * np.cos(ang), 1.18 * np.sin(ang), f"{100 * share:.0f} %", ha="center", va="center", fontsize=8.5, color=INK)
    ax.set_title(title, fontsize=10, color=INK, pad=12)
    ax.text(0, -1.33, sub, ha="center", fontsize=8, color=INK2)


# ---------------- pies, Tracks 2 and 3
for tr, tname in (("t2", "Трек 2"), ("t3", "Трек 3")):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.4))
    for ax, (m, short) in zip(axes, MODELS):
        its = items(m, tr)
        loss = breakdown(its)
        bp = pairs(m, tr)
        lost = 1 - np.mean([v["lss"] for v in bp.values()])
        pie(ax, loss, CATS, PAL, short, f"потеряно {100 * lost:.1f} % балла (LSS {1 - lost:.3f}), {len(its)} ответов")
    fig.legend(handles=[matplotlib.patches.Patch(color=c, label=l) for l, c in zip(CATS, PAL)], loc="lower center", ncol=4,
               frameon=False, fontsize=8)
    fig.suptitle(f"{tname}: из чего складывается ошибка итоговой системы (1024 токена)", fontsize=11, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.14, 1, 0.95))
    fig.savefig(f"pie_{tr}.png", dpi=200); plt.close(fig)

# ---------------- pie, bonus (pair level: RR and LFS loss)
BC = ["Нет отказа: пары x → x", "Нет отказа: остальные пары", "Не тот язык: цель en", "Не тот язык: остальные цели"]
fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.4))
for ax, (m, short) in zip(axes, MODELS):
    bp = pairs(m, "bonus")
    loss = defaultdict(float)
    for v in bp.values():
        n = v["n_items"]
        loss[BC[0] if v["source"] == v["target"] else BC[1]] += n * (1 - v["rr"])
        loss[BC[2] if v["target"] == "en" else BC[3]] += n * (1 - v["lfs"])
    lost = 1 - np.mean([v["rss"] for v in bp.values()])
    pie(ax, loss, BC, PAL[:4], short, f"потеряно {100 * lost:.1f} % балла (RSS {1 - lost:.3f})")
fig.legend(handles=[matplotlib.patches.Patch(color=c, label=l) for l, c in zip(BC, PAL)], loc="lower center", ncol=2, frameon=False, fontsize=8)
fig.suptitle("Бонус (отказы): из чего складывается ошибка итоговой системы (1024 токена)", fontsize=11, x=0.02, ha="left")
fig.tight_layout(rect=(0, 0.14, 1, 0.95))
fig.savefig("pie_bonus.png", dpi=200); plt.close(fig)

# ---------------- per-pair weight heatmaps
RAMP = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f7fafe", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
HIGH = ["ar", "de", "en", "es", "fr", "ja", "zh", "ru", "hi", "ko"]
LOW = ["cs", "el", "fa", "vi", "uk", "mt", "no", "sw", "th", "tr"]
T3SRC = HIGH + LOW
for tr, tname, rows, cols, key in (("t2", "Трек 2", HIGH, LOW, "lss"), ("t3", "Трек 3", T3SRC, ["ja", "ru", "de"], "lss"),
                                   ("bonus", "Бонус", HIGH, HIGH, "rss")):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.4 if tr != "t3" else 7.2), gridspec_kw={"wspace": 0.35})
    for ax, (m, short) in zip(axes, MODELS):
        bp = pairs(m, tr)
        tot = sum(1 - v[key] for v in bp.values())
        M = np.full((len(rows), len(cols)), np.nan)
        for v in bp.values():
            if v["source"] in rows and v["target"] in cols:
                M[rows.index(v["source"]), cols.index(v["target"])] = 100 * (1 - v[key]) / tot
        vmax = np.nanmax(M)
        im = ax.imshow(M, cmap=RAMP, vmin=0, vmax=vmax, aspect="auto")
        for i in range(len(rows)):
            for j in range(len(cols)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=6.8 if tr != "t3" else 7.5,
                            color="white" if M[i, j] > 0.55 * vmax else INK)
                else:
                    ax.text(j, i, "–", ha="center", va="center", fontsize=7, color=INK2)
        ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
        ax.set_xlabel("целевой язык"); ax.set_ylabel("исходный язык")
        ax.xaxis.set_label_position("top"); ax.xaxis.tick_top()
        for s in ax.spines.values(): s.set_visible(False)
        ax.set_title(f"{short}: потеряно {100 * tot / len(bp):.1f} % в среднем на пару", fontsize=9.5, color=INK, pad=26)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.outline.set_visible(False)
        cb.set_label("доля всей ошибки трека, %", color=INK2)
    fig.suptitle(f"{tname}: вес каждой пары в общей ошибке (доля 1 − балл пары от суммы по треку, %)", fontsize=11, x=0.02, ha="left", y=1.12 if tr != "t3" else 1.075)
    fig.savefig(f"pairs_{tr}.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# numbers for the reply
for tr in ("t2", "t3"):
    for m, short in MODELS:
        loss = breakdown(items(m, tr)); t = sum(loss.values())
        print(tr, short, {k: f"{100 * v / t:.0f}%" for k, v in sorted(loss.items(), key=lambda x: -x[1])})
for m, short in MODELS:
    bp = pairs(m, "bonus"); loss = defaultdict(float)
    for v in bp.values():
        n = v["n_items"]; loss[BC[0] if v["source"] == v["target"] else BC[1]] += n * (1 - v["rr"]); loss[BC[2] if v["target"] == "en" else BC[3]] += n * (1 - v["lfs"])
    t = sum(loss.values()); print("bonus", short, {k: f"{100 * v / t:.0f}%" for k, v in loss.items()})
for tr, key in (("t2", "lss"), ("t3", "lss"), ("bonus", "rss")):
    for m, short in MODELS:
        bp = pairs(m, tr); tot = sum(1 - v[key] for v in bp.values())
        top = sorted(bp.items(), key=lambda kv: -(1 - kv[1][key]))[:4]
        print(tr, short, "top pairs:", [(k, f"{100 * (1 - v[key]) / tot:.1f}%") for k, v in top])
