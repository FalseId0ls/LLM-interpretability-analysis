import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

c = json.load(open("collected.json"))
BLUE, ORANGE, INK, INK2, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5e0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})

def mean(d): return sum(v["score"] for v in d.values()) / len(d)

# ---------------- Figure: progress over the week (per-target best composite, 256 tokens) + final @1024
stages = ["night", "sweep2", "vocab", "sweep3", "sweep4", "sweep5"]
xl = ["night", "sweep 2", "vocab", "sweep 3", "sweep 4", "sweep 5", "final @1024"]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9))
for ax, tr, title, ylim in zip(axes, ["t2", "t3", "bonus"], ["Track 2 (100 pairs)", "Track 3 (57 pairs)", "Bonus: refusal (100 pairs)"],
                               [(0.75, 1.0), (0.4, 1.0), (0.3, 1.0)]):
    for m, col, lab in [("Llama-3.1-8B-Instruct", BLUE, "Llama-3.1-8B"), ("tiny-aya-global", ORANGE, "tiny-aya")]:
        k = f"{m}|{tr}"
        ys = [p["per_target_best"] for p in c["progress"][k]]
        ax.plot(range(6), ys, color=col, lw=2, marker="o", ms=4, label=f"{lab}: steering")
        ax.plot([6], [mean(c["final"][k])], color=col, marker="D", ms=5, ls="none")
        ax.plot([5, 6], [ys[-1], mean(c["final"][k])], color=col, lw=1, ls=":")
        pm = mean(c["prompt"][k])
        ax.axhline(pm, color=col, lw=1.2, ls="--", label=f"{lab}: prompt")
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    ax.set_xticks(range(7)); ax.set_xticklabels(xl, fontsize=6.5, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylim(*ylim)
axes[0].set_ylabel("mean pair score (LSS / RSS)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("fig/progress.png", dpi=220); fig.savefig("fig/progress.pdf")

# ---------------- Figure: Llama Track 2 per target, prompt vs final mosaic @1024
k = "Llama-3.1-8B-Instruct|t2"
P, F = c["prompt"][k], c["final"][k]
ts = sorted(F, key=lambda t: F[t]["score"] - P[t]["score"])
fig, ax = plt.subplots(figsize=(7.0, 2.7))
for i, t in enumerate(ts):
    ax.plot([P[t]["score"], F[t]["score"]], [i, i], color="#b5b4ad", lw=1.5, zorder=1)
ax.scatter([P[t]["score"] for t in ts], range(len(ts)), s=36, color=ORANGE, zorder=2, label="prompt (official baseline, 1024 tokens)")
ax.scatter([F[t]["score"] for t in ts], range(len(ts)), s=36, color=BLUE, zorder=3, label="steering: final mosaic (1024 tokens)")
for i, t in enumerate(ts):
    d = F[t]["score"] - P[t]["score"]
    ax.text(1.005, i, f"{d:+.3f}", va="center", fontsize=7, color=INK if d < 0 else INK2,
            fontweight="bold" if d < 0 else "normal", transform=ax.get_yaxis_transform())
ax.set_yticks(range(len(ts))); ax.set_yticklabels(ts)
ax.set_xlim(0.38, 1.0); ax.set_xlabel("mean pair score over the 10 source languages (LSS)")
ax.grid(axis="y", visible=False)
ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.52), frameon=False, fontsize=7)
fig.tight_layout(rect=(0, 0, 0.94, 1))
fig.savefig("fig/llama_t2_targets.png", dpi=220); fig.savefig("fig/llama_t2_targets.pdf")
print("ok")
