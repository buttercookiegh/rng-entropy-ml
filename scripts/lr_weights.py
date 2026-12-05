"""What did the selected LR model learn? (training data only)

Fits the selected LR pipeline (StandardScaler + LR, C=1) on the 4,800 training
sequences and plots its coefficient for each bit position and class. It also
compares the coefficients with the training-only positional frequencies.

Run from the repository root:
    uv run python scripts/lr_weights.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Step 1: Load training rows only
data = np.load("data/processed/features.npz")
split = np.load("data/processed/split_indices.npz")

train_idx = split["train_idx"]
X_train = data["X_raw"][train_idx].astype(float)
y_train = data["y"][train_idx]

# Step 2: Fit the same model as final_evaluation.py
model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
model.fit(X_train, y_train)
lr = model.named_steps["logisticregression"]
weights = lr.coef_                     # shape (3 classes, 100 positions)
classes = lr.classes_

# Step 3: Compare with positional frequency of ones (training only)
overall = X_train.mean(axis=0)
rows = []
for k, source in enumerate(classes):
    p_source = X_train[y_train == source].mean(axis=0)
    r = np.corrcoef(weights[k], p_source - overall)[0, 1]
    top = np.argsort(-np.abs(weights[k]))[:5] + 1      # 1-based positions
    rows.append({
        "Source": int(source),
        "Mean Weight": weights[k].mean(),
        "Max |Weight|": np.abs(weights[k]).max(),
        "Top-5 Positions": " ".join(map(str, top)),
        "Corr(weight, P_source - P_all)": r,
    })
    print(f"Source {source}: corr with positional frequency difference = {r:.3f};"
          f" largest |weights| at positions {top.tolist()}")

Path("results").mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv("results/lr_weights_summary.csv", index=False)
pd.DataFrame(weights.T, columns=[f"Source {c}" for c in classes],
             index=pd.RangeIndex(1, 101, name="Position")).to_csv(
    "results/lr_weights.csv")

# Step 4: Plot coefficients by position
colors = {1: "#3E7CB1", 2: "#CD7849", 3: "#168783"}
fig, ax = plt.subplots(figsize=(7.2, 2.2))
positions = np.arange(1, 101)
for k, source in enumerate(classes):
    ax.plot(positions, weights[k], color=colors[int(source)], linewidth=1.3,
            label=f"Source {source}")
ax.axhline(0, color="#7C858F", linewidth=0.8, linestyle="--")
ax.set_xlim(1, 100)
ax.set_xlabel("Bit position in the 100-bit sequence")
ax.set_ylabel("LR coefficient\n(standardized input)")
ax.grid(alpha=0.12)
for edge in ("top", "right"):
    ax.spines[edge].set_visible(False)
ax.legend(ncol=3, fontsize=7, frameon=False, loc="lower center",
          bbox_to_anchor=(0.5, 1.0))
fig.tight_layout()

out = Path("paper/figures")
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "lr_weights.pdf")
plt.close(fig)
print("\nSaved results/lr_weights*.csv and paper/figures/lr_weights.pdf")
