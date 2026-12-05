"""Position-shuffle control (training data only; the test set is not used).

Question: does Logistic Regression rely on *where* each bit is, or only on
how many ones/zeros a sequence contains?

  - Original:            raw 100 bits in their real order
  - Same column shuffle: one permutation applied to every row (sanity check;
                         LR should not change because it ignores column order)
  - Within-row shuffle:  each sequence's bits are shuffled independently, which
                         keeps the count of ones but destroys bit positions
  - Parity-kept shuffle: odd positions are shuffled among odd positions and even
                         among even, which keeps odd/even structure but destroys
                         the exact position inside each parity group

Run from the repository root:
    uv run python scripts/shuffle_control.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Step 1: Load training rows only
data = np.load("data/processed/features.npz")
split = np.load("data/processed/split_indices.npz")

train_idx = split["train_idx"]
X_train = data["X_raw"][train_idx].astype(float)
y_train = data["y"][train_idx]

# Step 2: Same model and folds as the main study
def make_lr():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1, max_iter=1000)
    )

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

def cv_macro_f1(X):
    scores = cross_val_score(make_lr(), X, y_train, cv=cv, scoring="f1_macro")
    return scores.mean(), scores.std()

# Step 3: Evaluate the three conditions
seeds = [0, 1, 2, 3, 4]
rows = []

mean, std = cv_macro_f1(X_train)
rows.append({"Condition": "Original order", "Seed": "-",
             "CV Macro-F1": mean, "F1 Std": std})
print(f"Original order           : {mean:.4f}")

for seed in seeds:
    rng = np.random.default_rng(seed)

    column_order = rng.permutation(100)
    mean, std = cv_macro_f1(X_train[:, column_order])
    rows.append({"Condition": "Same column shuffle", "Seed": seed,
                 "CV Macro-F1": mean, "F1 Std": std})
    print(f"Same column shuffle  s={seed}: {mean:.4f}")

    X_shuffled = np.array([rng.permutation(row) for row in X_train])
    assert np.array_equal(X_shuffled.sum(axis=1), X_train.sum(axis=1))
    mean, std = cv_macro_f1(X_shuffled)
    rows.append({"Condition": "Within-row shuffle", "Seed": seed,
                 "CV Macro-F1": mean, "F1 Std": std})
    print(f"Within-row shuffle   s={seed}: {mean:.4f}")

    X_parity = X_train.copy()
    for row in X_parity:
        row[0::2] = rng.permutation(row[0::2])   # positions 1, 3, 5, ...
        row[1::2] = rng.permutation(row[1::2])   # positions 2, 4, 6, ...
    mean, std = cv_macro_f1(X_parity)
    rows.append({"Condition": "Parity-kept shuffle", "Seed": seed,
                 "CV Macro-F1": mean, "F1 Std": std})
    print(f"Parity-kept shuffle  s={seed}: {mean:.4f}")

# Step 4: Save detail and summary
Path("results").mkdir(exist_ok=True)
detail = pd.DataFrame(rows)
detail.to_csv("results/shuffle_control.csv", index=False)

summary = (detail.groupby("Condition")["CV Macro-F1"]
           .agg(["mean", "std", "count"])
           .reindex(["Original order", "Same column shuffle",
                    "Parity-kept shuffle", "Within-row shuffle"]))
summary.to_csv("results/shuffle_control_summary.csv")

print("\nSHUFFLE CONTROL SUMMARY (mean over shuffle seeds)")
print(summary.round(4))
print("\nSaved to results/shuffle_control.csv and results/shuffle_control_summary.csv")
