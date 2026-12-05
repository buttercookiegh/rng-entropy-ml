
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

# Load the raw 100-bit features
data = np.load("data/processed/features.npz")
split = np.load("data/processed/split_indices.npz")

train_idx = split["train_idx"]

X_train = data["X_raw"][train_idx]
y_train = data["y"][train_idx]

# Use the same cross-validation folds
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

# Five different training seeds
seeds = [42, 7, 21, 55, 99]

results = []

for seed in seeds:

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            min_samples_leaf=5,
            random_state=seed
        ),

        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64,),
                max_iter=150,
                early_stopping=True,
                random_state=seed
            )
        )
    }

    for name, model in models.items():

        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="f1_macro",
            n_jobs=1
        )

        mean_f1 = scores.mean()

        print(
            f"{name} | Seed {seed} | "
            f"Macro-F1: {mean_f1:.4f}",
            flush=True
        )

        results.append({
            "Model": name,
            "Seed": seed,
            "CV Macro-F1": mean_f1
        })

# Save individual runs
Path("results").mkdir(exist_ok=True)

df = pd.DataFrame(results)
df.to_csv(
    "results/repeated_seeds.csv",
    index=False
)

# Calculate mean and standard deviation across seeds
summary = df.groupby("Model")["CV Macro-F1"].agg(
    ["mean", "std"]
)

summary.to_csv("results/repeated_seeds_summary.csv")

print("\nREPEATED TRAINING SUMMARY")
print(summary.round(4))
