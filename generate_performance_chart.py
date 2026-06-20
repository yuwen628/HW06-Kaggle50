import os

os.environ.setdefault("MPLCONFIGDIR", ".matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


# Data shown in the example figure. You can replace these values with your own.
feature_counts = [1, 2, 3, 4, 5]
selected_features = [
    "[R&D Spend]",
    "[R&D Spend, Marketing Spend]",
    "[R&D Spend, Marketing Spend, State_New York]",
    "[R&D Spend, Marketing Spend, State_New York, State_Florida]",
    "[R&D Spend, Marketing Spend, State_New York, State_Florida, State_California]",
]
rmse_values = [8274.868018, 8198.797191, 8309.059683, 8409.916714, 9137.990153]
r2_values = [0.946459, 0.947439, 0.946015, 0.944697, 0.934707]


fig = plt.figure(figsize=(10.5, 7.5), facecolor="white")
gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 0.8], hspace=0.45, wspace=0.25)
fig.subplots_adjust(top=0.92, bottom=0.08, left=0.08, right=0.92)

ax_rmse = fig.add_subplot(gs[0, 0])
ax_r2 = fig.add_subplot(gs[0, 1])
ax_table = fig.add_subplot(gs[1, :])


def style_line_chart(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors="#333333")
    ax.grid(False)
    ax.set_xlim(0.8, 5.2)
    ax.set_xticks(np.arange(1, 5.5, 0.5))
    ax.set_xlabel("Number of Features")


ax_rmse.plot(feature_counts, rmse_values, marker="o", linewidth=2, color="#1f77b4")
ax_rmse.set_title("RMSE by Number of Features", fontsize=14, pad=12)
ax_rmse.set_ylabel("RMSE")
ax_rmse.set_ylim(8100, 9200)
style_line_chart(ax_rmse)

ax_r2.plot(feature_counts, r2_values, marker="o", linewidth=2, color="#1f77b4")
ax_r2.set_ylabel("R-squared")
ax_r2.set_ylim(0.934, 0.949)
style_line_chart(ax_r2)


ax_table.axis("off")
ax_table.set_xlim(0, 1)
ax_table.set_ylim(0, 1)

headers = ["Number of Features", "Selected Features", "RMSE", "R-squared"]
rows = [
    [count, features, f"{rmse:.6f}", f"{r2:.6f}"]
    for count, features, rmse, r2 in zip(
        feature_counts, selected_features, rmse_values, r2_values
    )
]

col_x = [0.01, 0.24, 0.85, 0.99]
alignments = ["left", "left", "right", "right"]

ax_table.axhline(y=0.92, xmin=0.01, xmax=0.99, color="#dddddd", linewidth=1)

for header, x, align in zip(headers, col_x, alignments):
    ax_table.text(
        x, 0.83, header, weight="bold", fontsize=10, ha=align, va="center",
        color="#333333"
    )

ax_table.axhline(y=0.74, xmin=0.01, xmax=0.99, color="#dddddd", linewidth=1.5)

row_y = [0.61, 0.48, 0.35, 0.22, 0.09]
for idx, (row, y) in enumerate(zip(rows, row_y)):
    bg_color = "#ffffff" if idx % 2 == 0 else "#f8f8f8"
    ax_table.add_patch(
        plt.Rectangle((0.01, y - 0.065), 0.98, 0.13, color=bg_color, zorder=-1)
    )
    ax_table.axhline(
        y=y - 0.065, xmin=0.01, xmax=0.99, color="#eeeeee", linewidth=0.5
    )

    for value, x, align in zip(row, col_x, alignments):
        ax_table.text(x, y, value, fontsize=8, ha=align, va="center", color="#333333")

ax_table.axhline(y=0.025, xmin=0.01, xmax=0.99, color="#dddddd", linewidth=1)


plt.savefig("similar_50_Startups.png", dpi=300, bbox_inches="tight")
print("Saved similar_50_Startups.png")
