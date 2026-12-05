"""Plot paired bootstrap confidence intervals from the R2 matched-summary JSON.

Run from rng-entropy-ml repository root:
    uv run python scripts/plot_reference_paired_ci.py

Requires results/reproduction/matched/matched_summary.json created by
scripts/compare_reference.py. Never substitute R1 scores for R2 scores.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SOURCE = Path("results/reproduction/matched/matched_summary.json")
DEST = Path("paper/figures/reference_paired_ci.pdf")

if not SOURCE.exists():
    raise FileNotFoundError(f"Missing {SOURCE}; run compare_reference.py first.")

summary = json.loads(SOURCE.read_text())
metrics = [
    (
        "Macro-F1",
        float(summary["macro_f1_delta"]),
        summary["macro_f1_delta_95pct_paired_bootstrap_CI"],
        "#168783",
    ),
    (
        "Accuracy",
        float(summary["accuracy_delta"]),
        summary["accuracy_delta_95pct_paired_bootstrap_CI"],
        "#17365B",
    ),
]

fig, ax = plt.subplots(figsize=(5.2, 2.4))
for row, (name, value, bounds, color) in enumerate(metrics):
    low, high = map(float, bounds)
    if not low <= value <= high:
        print(f"Note: point estimate of {name} lies outside empirical interval.")
    ax.plot([low, high], [row, row], color=color, lw=3.7, solid_capstyle="round")
    ax.plot([low, low], [row - 0.085, row + 0.085], color=color, lw=1.3)
    ax.plot([high, high], [row - 0.085, row + 0.085], color=color, lw=1.3)
    ax.scatter([value], [row], s=72, color=color, marker="D",
               edgecolors="white", linewidths=0.8, zorder=5)

ax.axvline(0, color="#7C858F", linestyle="--", linewidth=1.3)
ax.set_yticks([0, 1], ["Macro-F1", "Accuracy"])
ax.set_xlabel("Difference: reference MLP - Logistic Regression")
ax.set_ylim(-0.6, 1.6)
all_edges = [float(b) for _, _, interval, _ in metrics for b in interval]
margin = 0.008
ax.set_xlim(min(all_edges) - margin, max(0.0, max(all_edges)) + margin)
ax.grid(axis="x", alpha=0.12)
for edge in ("top", "right", "left"):
    ax.spines[edge].set_visible(False)
ax.spines["bottom"].set_color("#CBD5E1")
ax.tick_params(axis="y", length=0)
fig.tight_layout()
DEST.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(DEST, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {DEST}")
