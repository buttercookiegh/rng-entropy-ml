
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

# 1. Load features and saved split
data = np.load("data/processed/features.npz")
split = np.load("data/processed/split_indices.npz")

train_idx = split["train_idx"]
y_train = data["y"][train_idx]

# 2. Three feature representations
feature_sets = {
    "Raw (100)": data["X_raw"],
    "Basic (3)": data["X_basic"],
    "Expanded (8)": data["X_expanded"]
}

# 3. Use the best parameters from our earlier tuning
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1, max_iter=1000)
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        min_samples_leaf=5,
        random_state=42
    ),

    "MLP": make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(64,),
            max_iter=150,
            early_stopping=True,
            random_state=42
        )
    )
}

# 4. Same 3-fold CV for all experiments
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

results = []

# 5. Compare each model across three feature sets
for feature_name, X in feature_sets.items():

    X_train = X[train_idx]

    for model_name, model in models.items():

        print(f"Running: {model_name} | {feature_name}", flush=True)

        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="f1_macro",
            n_jobs=1
        )

        results.append({
            "Feature Set": feature_name,
            "Model": model_name,
            "Mean Macro-F1": scores.mean(),
            "F1 Std": scores.std()
        })

# 6. Save results
Path("results").mkdir(exist_ok=True)

df = pd.DataFrame(results)
df.to_csv("results/ablation_results.csv", index=False)

# 7. Display comparison
table = df.pivot(
    index="Model",
    columns="Feature Set",
    values="Mean Macro-F1"
)

print("\nFEATURE ABLATION RESULTS")
print(table.round(4))

print("\nSaved to results/ablation_results.csv")
