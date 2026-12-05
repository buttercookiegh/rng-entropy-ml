
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

out = Path("results/figures")
out.mkdir(parents=True, exist_ok=True)

# Figure 1: Dataset frequency distribution
data = np.load("data/processed/features.npz")
frequencies = data["X_basic"][:, 0]
labels = data["y"]

fig, ax = plt.subplots(figsize=(7, 4))

for source in [1, 2, 3]:
    values = frequencies[labels == source]
    ax.hist(
        values,
        bins=20,
        histtype="step",
        linewidth=1.8,
        density=True,
        label=f"Source {source}"
    )

ax.set_xlabel("Frequency of ones")
ax.set_ylabel("Density")
ax.set_title("RNG Dataset Distribution")
ax.legend()

fig.tight_layout()
fig.savefig(out / "dataset_distribution.pdf")
fig.savefig(out / "dataset_distribution.png", dpi=300)
plt.close(fig)


# Figure 2: Feature ablation results
ablation = pd.read_csv("results/ablation_results.csv")

table = ablation.pivot(
    index="Feature Set",
    columns="Model",
    values="Mean Macro-F1"
)

table = table.reindex([
    "Raw (100)",
    "Basic (3)",
    "Expanded (8)"
])

ax = table.plot(kind="bar", figsize=(8, 4))

ax.set_xlabel("Feature representation")
ax.set_ylabel("CV Macro-F1")
ax.set_ylim(0, 0.65)
ax.set_title("Feature Ablation Study")
ax.tick_params(axis="x", rotation=0)

plt.tight_layout()
plt.savefig(out / "feature_ablation.pdf")
plt.savefig(out / "feature_ablation.png", dpi=300)
plt.close()


# Figure 3: Repeated-seed results
runs = pd.read_csv("results/repeated_seeds.csv")

fig, ax = plt.subplots(figsize=(7, 4))

for model, group in runs.groupby("Model"):
    ax.plot(
        group["Seed"].astype(str),
        group["CV Macro-F1"],
        marker="o",
        label=model
    )

ax.set_xlabel("Training seed")
ax.set_ylabel("CV Macro-F1")
ax.set_title("Training Variability")
ax.legend()

fig.tight_layout()
fig.savefig(out / "repeated_seeds.pdf")
fig.savefig(out / "repeated_seeds.png", dpi=300)
plt.close(fig)

print("All three figures saved in results/figures/")
