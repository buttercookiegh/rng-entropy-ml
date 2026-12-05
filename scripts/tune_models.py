
import numpy as np
import pandas as pd

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

# Load prepared features
data = np.load("data/processed/features.npz")
X = data["X_raw"]
y = data["y"]

# Use only training indices
split = np.load("data/processed/split_indices.npz")
train_idx = split["train_idx"]

X_train = X[train_idx]
y_train = y[train_idx]

# Define cross-validation
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

# Models and parameter choices
experiments = {
    "Logistic Regression": (
        Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000))
        ]),
        {"model__C": [0.1, 1, 10]}
    ),

    "Random Forest": (
        Pipeline([
            ("model", RandomForestClassifier(
                n_estimators=100,
                min_samples_leaf=5,
                random_state=42
            ))
        ]),
        {"model__max_depth": [5, 8, 12]}
    ),

    "MLP": (
        Pipeline([
            ("scale", StandardScaler()),
            ("model", MLPClassifier(
                max_iter=150,
                early_stopping=True,
                random_state=42
            ))
        ]),
        {
            "model__hidden_layer_sizes": [
                (16,), (30, 20), (64,)
            ]
        }
    )
}

results = []

# Find the best parameters
for name, (model, parameters) in experiments.items():

    print("\nTuning:", name, flush=True)

    search = GridSearchCV(
        model,
        parameters,
        cv=cv,
        scoring="f1_macro",
        n_jobs=1
    )

    search.fit(X_train, y_train)

    print("Best parameters:", search.best_params_)
    print("Best CV macro-F1:", round(search.best_score_, 4))

    # Save every parameter result for the paper
    for i, params in enumerate(search.cv_results_["params"]):
        results.append({
            "Model": name,
            "Parameters": str(params),
            "CV Macro-F1": search.cv_results_["mean_test_score"][i],
            "F1 Std": search.cv_results_["std_test_score"][i]
        })

# Save tuning results
df = pd.DataFrame(results)
df.to_csv("results/tuning_raw.csv", index=False)

print("\nTUNING COMPLETED")
print(df.to_string(index=False))
print("\nSaved to results/tuning_raw.csv")
