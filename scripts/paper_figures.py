"""Create the paper figures that are not made by other scripts.

Writes to paper/figures/:
  workflow.pdf               experimental-flow diagram
  positional_fingerprint.pdf training-only P(bit=1) by position
  confusion_matrix.pdf       held-out LR confusion matrix
  seed_variability.pdf       RF/MLP macro-F1 across training seeds

Other paper figures come from:
  create_figures.py          dataset_distribution.pdf, feature_ablation.pdf
  plot_reference_paired_ci.py reference_paired_ci.pdf
  learning_curve.py, lr_weights.py
  study_diagnostics.py       data_and_split.pdf, model_anatomy.pdf, fit_diagnostics.pdf

Needs results/final_predictions.csv (final_evaluation.py) and
results/repeated_seeds.csv (repeated_seeds.py).

Run from the repository root:
    uv run python scripts/paper_figures.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path
from sklearn.metrics import confusion_matrix

out = Path("paper/figures")
out.mkdir(parents=True, exist_ok=True)

NAVY, TEAL, ORANGE, BLUE = "#17365B", "#168783", "#CD7849", "#3E7CB1"
SOURCE_COLORS = {1: BLUE, 2: ORANGE, 3: TEAL}

def clean_axes(ax):
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
    ax.grid(alpha=0.12)

# Figure 1: workflow diagram
steps = [
    ("Original dataset", "6,000 × 100 bits"),
    ("Fixed split", "4,800 / 1,200"),
    ("Representation", "raw · basic · expanded"),
    ("Model selection", "3-fold CV; tuning"),
    ("Final assessment", "test + 95% CI"),
]
fig, ax = plt.subplots(figsize=(10, 1.5))
ax.set_xlim(0, 10.25)
ax.set_ylim(0, 1.5)
ax.axis("off")
width, gap = 1.75, 0.3
for i, (title, subtitle) in enumerate(steps):
    x = 0.1 + i * (width + gap)
    last = i == len(steps) - 1
    ax.add_patch(FancyBboxPatch(
        (x, 0.55), width, 0.8, boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor="#DDEFEC" if last else "#E9F1F6",
        edgecolor=TEAL if last else "#9FB6C8", linewidth=1.4 if last else 1.0))
    ax.text(x + width / 2, 1.04, title, ha="center", va="center",
            fontsize=10, fontweight="bold", color=NAVY)
    ax.text(x + width / 2, 0.78, subtitle, ha="center", va="center",
            fontsize=8, color="#4A5A6A")
    if not last:
        ax.annotate("", xy=(x + width + gap - 0.02, 0.95), xytext=(x + width + 0.02, 0.95),
                    arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.2))
ax.text(5, 0.25, "All feature comparisons and tuning use training folds only  ·  "
        "Held-out labels are reserved for the final selected model",
        ha="center", va="center", fontsize=8, color="#5B6B7B")
fig.savefig(out / "workflow.pdf", bbox_inches="tight")
plt.close(fig)

# Figure 4: positional fingerprint (training rows only)
data = np.load("data/processed/features.npz")
split = np.load("data/processed/split_indices.npz")
train_idx = split["train_idx"]
X_train = data["X_raw"][train_idx].astype(float)
y_train = data["y"][train_idx]

positions = np.arange(1, 101)
fig, ax = plt.subplots(figsize=(9, 2.6))
for source in (1, 2, 3):
    p = X_train[y_train == source].mean(axis=0)
    smooth = pd.Series(p).rolling(7, center=True, min_periods=1).mean()
    c = SOURCE_COLORS[source]
    ax.plot(positions, p, color=c, alpha=0.25, linewidth=0.8)
    ax.plot(positions, smooth, color=c, linewidth=2,
            label=f"Source {source}; mean {p.mean():.3f}")
ax.set_xlim(1, 100)
ax.set_xlabel("Bit position in the 100-bit sequence")
ax.set_ylabel("Estimated P(bit = 1)")
ax.legend(ncol=3, frameon=False, fontsize=8, loc="lower center",
          bbox_to_anchor=(0.5, 1.0))
clean_axes(ax)
fig.tight_layout()
fig.savefig(out / "positional_fingerprint.pdf")
plt.close(fig)

# Figure 5: held-out LR confusion matrix
pred = pd.read_csv("results/final_predictions.csv")
cm = confusion_matrix(pred["Actual"], pred["Predicted"], labels=[1, 2, 3])
assert np.trace(cm) == (pred["Actual"] == pred["Predicted"]).sum()
fig, ax = plt.subplots(figsize=(3.4, 2.8))
image = ax.imshow(cm, cmap="Blues", vmin=0)
for i in range(3):
    for j in range(3):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=10,
                fontweight="bold", color="white" if cm[i, j] > cm.max() / 2 else NAVY)
ax.set_xticks(range(3), ["1", "2", "3"])
ax.set_yticks(range(3), ["1", "2", "3"])
ax.set_xlabel("Predicted source")
ax.set_ylabel("True source")
fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(out / "confusion_matrix.pdf")
plt.close(fig)

# Figure 6: seed variability
seeds = pd.read_csv("results/repeated_seeds.csv")
order = [42, 7, 21, 55, 99]
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for name, c, m in (("MLP", TEAL, "o"), ("Random Forest", ORANGE, "s")):
    s = seeds[seeds["Model"] == name].set_index("Seed").loc[order, "CV Macro-F1"]
    ax.plot([str(v) for v in order], s.values, marker=m, color=c, label=name)
ax.set_xlabel("Training random seed")
ax.set_ylabel("Mean CV macro-F1")
ax.legend(frameon=False, fontsize=8)
clean_axes(ax)
fig.tight_layout()
fig.savefig(out / "seed_variability.pdf")
plt.close(fig)

print("Saved workflow, positional_fingerprint, confusion_matrix and "
      "seed_variability PDFs in paper/figures/")
