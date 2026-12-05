"""Learning curve for the selected LR model (training data only).

Trains on 25%, 50%, 75%, and 100% of each CV training fold and reports
training and validation macro-F1. A validation curve that is still rising at
100% suggests that more data would help more than a bigger model.

Run from the repository root:
    uv run python scripts/learning_curve.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

# Step 1: Load training rows only
data = np.load("data/processed/features.npz")
split = np.load("data/processed/split_indices.npz")

train_idx = split["train_idx"]
X_train = data["X_raw"][train_idx].astype(float)
y_train = data["y"][train_idx]

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
fractions = [0.25, 0.50, 0.75, 1.00]

# Step 2: Models (selected settings from tune_models.py)
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1, max_iter=1000)
    ),
    "MLP (64)": make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64,), max_iter=150,
                      early_stopping=True, random_state=42)
    ),
}

# Step 3: Compute the curves
rows = []
for name, model in models.items():
    sizes, train_scores, val_scores = learning_curve(
        model, X_train, y_train, cv=cv,
        train_sizes=fractions, scoring="f1_macro", n_jobs=1
    )
    for n, tr, va in zip(sizes, train_scores, val_scores):
        rows.append({
            "Model": name,
            "Training Sequences": int(n),
            "Train Macro-F1": tr.mean(),
            "Validation Macro-F1": va.mean(),
            "Validation Std": va.std(),
        })
        print(f"{name:20s} n={n:5d}  train={tr.mean():.4f}  val={va.mean():.4f}")

Path("results").mkdir(exist_ok=True)
table = pd.DataFrame(rows)
table.to_csv("results/learning_curve.csv", index=False)

# Step 4: Plot
colors = {"Logistic Regression": "#17365B", "MLP (64)": "#168783"}
fig, ax = plt.subplots(figsize=(3.5, 3.0))
for name, group in table.groupby("Model", sort=False):
    c = colors[name]
    ax.plot(group["Training Sequences"], group["Validation Macro-F1"],
            marker="o", color=c, label=f"{name} (validation)")
    ax.fill_between(group["Training Sequences"],
                    group["Validation Macro-F1"] - group["Validation Std"],
                    group["Validation Macro-F1"] + group["Validation Std"],
                    color=c, alpha=0.15, linewidth=0)
    ax.plot(group["Training Sequences"], group["Train Macro-F1"],
            linestyle="--", color=c, alpha=0.7, label=f"{name} (train)")
ax.set_xlabel("Training sequences per CV fit")
ax.set_ylabel("Macro-F1")
ax.set_xticks(sorted(table["Training Sequences"].unique()))
ax.grid(alpha=0.15)
for edge in ("top", "right"):
    ax.spines[edge].set_visible(False)
ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="upper center",
          bbox_to_anchor=(0.45, -0.25))
fig.tight_layout()

out = Path("paper/figures")
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "learning_curve.pdf")
plt.close(fig)

print("\nSaved results/learning_curve.csv and paper/figures/learning_curve.pdf")
