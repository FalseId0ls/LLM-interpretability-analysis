import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#E4E3DF", "axes.axisbelow": True, "font.size": 10})
INK, INK2 = "#0b0b0b", "#52514e"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

# ---- Figure 1: LFS for 11 pairs, layer 24 vs 28 (alpha = 1)
pairs = ["de→en", "de→ko", "zh→ko", "de→ar", "de→hi", "ja→ru", "hi→ar", "de→ja", "de→zh", "ru→ja", "de→ru"]
l24 = [1.00, 1.00, 0.97, 0.93, 0.93, 0.93, 0.93, 0.90, 0.87, 0.87, 0.70]
l28 = [1.00, 0.80, 0.97, 0.93, 0.93, 0.90, 0.77, 0.80, 0.90, 0.70, 0.93]
y = np.arange(len(pairs))[::-1]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for yi, a, b in zip(y, l24, l28):
    ax.plot([a, b], [yi + 0.13, yi - 0.13], color="#C9CBC5", lw=2, zorder=1)
ax.scatter(l24, y + 0.13, s=60, color=BLUE, label="layer 24", zorder=3, edgecolor="white", linewidth=1.5)
ax.scatter(l28, y - 0.13, s=60, color=ORANGE, marker="s", label="layer 28", zorder=3, edgecolor="white", linewidth=1.5)
ax.scatter([0] * len(y), y, s=40, color="#9A9993", marker="x", label="no steering (α = 0)", zorder=3)
ax.set_yticks(y, pairs)
ax.set_xlim(-0.04, 1.06)
ax.set_xlabel("LFS (share of 30 answers in the target language)", color=INK2)
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.25, 0.5), fontsize=9)
ax.tick_params(colors=INK2)
ax.set_title("DiffMean, α = 1, K = 30, 256 new tokens", fontsize=10, color=INK, loc="left")
fig.tight_layout()
fig.savefig("/home/claude/report2/fig_pairs.png", dpi=220)

# ---- Figure 2: contrastive vs diff — LFS and degenerate answers per target
targets = ["ru", "ar", "ja", "zh", "ko"]
lfs = {"DiffMean": [0.70, 0.93, 0.90, 0.87, 1.00], "contrastive β=1": [1.00, 0.73, 0.90, 0.83, 1.00],
       "contrastive β=2": [0.47, 0.57, 0.90, 0.73, 0.97]}
deg = {"DiffMean": [0, 1, 0, 1, 2], "contrastive β=1": [0, 11, 1, 1, 5], "contrastive β=2": [5, 24, 4, 6, 20]}
fsc = {"DiffMean": [1, 3, 2, 1, 2], "contrastive β=1": [14, 15, 0, 1, 0], "contrastive β=2": [27, 17, 1, 0, 1]}
cols = [BLUE, AQUA, ORANGE]
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
x = np.arange(len(targets)); w = 0.26
for k, (name, c) in enumerate(zip(lfs, cols)):
    axes[0].bar(x + (k - 1) * w, lfs[name], w - 0.03, color=c, label=name)
    axes[1].bar(x + (k - 1) * w, deg[name], w - 0.03, color=c)
    axes[2].bar(x + (k - 1) * w, fsc[name], w - 0.03, color=c)
titles = ["LFS", "degenerate answers (of 30)", "answers with foreign-script letters (of 30)"]
for ax, t in zip(axes, titles):
    ax.set_xticks(x, [f"de→{t_}" for t_ in targets], fontsize=8.5)
    ax.set_title(t, fontsize=10, loc="left", color=INK)
    ax.tick_params(colors=INK2)
axes[0].set_ylim(0, 1.08)
axes[1].set_ylim(0, 30); axes[2].set_ylim(0, 30)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper center", ncol=3)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig("/home/claude/report2/fig_contrastive.png", dpi=220)
print("ok")
