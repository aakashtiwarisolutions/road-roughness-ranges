import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, F = sys.argv[1], sys.argv[2]
BLUE = "#2F5496"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

s = json.load(open(f"{R}/prediction_summary.json"))["per_seed"]
names = {"same": "Assume no\nchange", "linear": "Straight-line\nmodel", "gb": "Boosted\ntrees"}
mae = {m: [x[f"mae_{m}"] for x in s] for m in names}
fig, ax = plt.subplots(figsize=(4.6, 3.0))
ax.bar(range(3), [np.mean(mae[m]) for m in names], color=["#B0B0B0", "#7F7F7F", BLUE])
ax.set_xticks(range(3))
ax.set_xticklabels(names.values())
ax.set_ylabel("Average error (IRI, m/km)")
for i, m in enumerate(names):
    ax.text(i, np.mean(mae[m]) + 0.002, f"{np.mean(mae[m]):.3f}", ha="center", fontsize=9)
fig.tight_layout()
fig.savefig(f"{F}/fig1_error.png", dpi=200)

fig, ax = plt.subplots(figsize=(5.4, 3.1))
groups = ["start=good", "start=fair", "start=poor"]
labels = ["Good now", "Fair now", "Poor now"]
x = np.arange(3)
for off, m, col, lab in [(-0.18, "plain_90", "#9A9A9A", "One range for all roads"), (0.18, "cond_90", BLUE, "Range set by current condition")]:
    vals = [np.mean([seed["coverage"][m][g][0] for seed in s]) * 100 for g in groups]
    ax.bar(x + off, vals, 0.36, color=col, label=lab)
    for xi, v in zip(x + off, vals):
        ax.text(xi, v + 1, f"{v:.0f}%", ha="center", fontsize=8.5)
ax.axhline(90, color="black", ls="--", lw=1)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("How often the range held\nthe real value (%)")
ax.set_ylim(0, 125)
ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout()
fig.savefig(f"{F}/fig2_coverage.png", dpi=200)

c = json.load(open(f"{R}/climate_summary.json"))
p = pd.read_csv(sys.argv[3])
sm = p.groupby(["SECTION_ID", "CLIMATE"])["GROWTH_PER_YEAR"].mean().reset_index()
fig, ax = plt.subplots(figsize=(4.6, 3.0))
data = [sm[sm.CLIMATE == k]["GROWTH_PER_YEAR"].values for k in ["no freeze", "freeze"]]
ax.boxplot(data, showfliers=False, widths=0.5, medianprops={"color": BLUE, "lw": 2})
ax.set_xticks([1, 2])
ax.set_xticklabels([f"No freeze\n({len(data[0])} sections)", f"Freeze\n({len(data[1])} sections)"])
ax.set_ylabel("Roughness added per year\n(IRI, m/km)")
ax.axhline(0, color="gray", lw=0.8)
fig.tight_layout()
fig.savefig(f"{F}/fig3_climate.png", dpi=200)
print("ok")
