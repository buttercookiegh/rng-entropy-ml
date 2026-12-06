"""Plot the dataset distribution, feature ablation and seed variability."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


out = Path("results/figures")
paper_figures = Path("paper/figures")
out.mkdir(parents=True, exist_ok=True)
paper_figures.mkdir(parents=True, exist_ok=True)


def save(fig, stem, in_paper=False):
    fig.savefig(out / f"{stem}.pdf", metadata={"CreationDate": None})
    fig.savefig(out / f"{stem}.png", dpi=300)
    if in_paper:
        fig.savefig(paper_figures / f"{stem}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


with np.load("data/processed/features.npz") as data:
    ones_per_row = data["X_raw"].sum(axis=1)
    labels = data["y"]
    sequence_length = data["X_raw"].shape[1]

# Align the one-bit-wide bins across all source groups.
bins = (np.arange(ones_per_row.min(), ones_per_row.max() + 2) - 0.5) / sequence_length
fig, ax = plt.subplots(figsize=(3.5, 2.35), layout="constrained")
for label, color in zip(np.unique(labels), ("#3E7CB1", "#B65A2C", "#168783")):
    ax.hist(
        ones_per_row[labels == label] / sequence_length,
        bins=bins, histtype="step", linewidth=1.3, density=True,
        color=color, label=f"Source {label}",
    )
ax.set(xlabel="Fraction of ones per sequence", ylabel="Density")
ax.tick_params(labelsize=8)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=7)
save(fig, "dataset_distribution", in_paper=True)

ablation = pd.read_csv("results/ablation_results.csv")
model_names = ["Logistic Regression", "Random Forest", "MLP"]
feature_sets = ["Raw (100)", "Basic (3)", "Expanded (8)"]
table = ablation.pivot(
    index="Model", columns="Feature Set", values="Mean Macro-F1",
).loc[model_names, feature_sets]
fig, ax = plt.subplots(figsize=(3.5, 1.65), layout="constrained")
heatmap = ax.imshow(table.to_numpy(), cmap="Blues", vmin=0.46, vmax=0.58, aspect="auto")
for (row, col), score in np.ndenumerate(table.to_numpy()):
    shade = heatmap.cmap(heatmap.norm(score))
    luminance = np.dot(shade[:3], (0.2126, 0.7152, 0.0722))
    ax.text(col, row, f"{score:.4f}", ha="center", va="center", fontsize=8.5,
            color="white" if luminance < 0.52 else "#17365B", fontweight="bold")
ax.set_xticks(range(len(feature_sets)), feature_sets, fontsize=7.5)
ax.set_yticks(range(len(model_names)), ["LR", "RF", "MLP"], fontsize=8)
ax.set_xticks(np.arange(len(feature_sets) + 1) - 0.5, minor=True)
ax.set_yticks(np.arange(len(model_names) + 1) - 0.5, minor=True)
ax.grid(which="minor", color="white", lw=1.25)
ax.tick_params(axis="both", which="both", length=0)
ax.spines[:].set_visible(False)
save(fig, "feature_ablation", in_paper=True)

runs = pd.read_csv("results/repeated_seeds.csv")
fig, ax = plt.subplots(figsize=(7, 4))
for model, group in runs.groupby("Model"):
    ax.plot(group["Seed"].astype(str), group["CV Macro-F1"], marker="o", label=model)
ax.set(xlabel="Training seed", ylabel="CV Macro-F1", title="Training Variability")
ax.legend()
fig.tight_layout()
save(fig, "repeated_seeds")

print("Saved dataset distribution and ablation in paper/figures/ and all three plots in results/figures/.")
