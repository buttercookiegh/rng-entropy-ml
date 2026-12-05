
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

# 1. Load feature data
data = np.load("data/processed/features.npz")

X = data["X_raw"]
y = data["y"]

# 2. Load the saved train/test indices
split = np.load("data/processed/split_indices.npz")

train_idx = split["train_idx"]
test_idx = split["test_idx"]

X_train = X[train_idx]
y_train = y[train_idx]

print("Training shape:", X_train.shape)
print("Reserved test samples:", len(test_idx))

# 3. Define four models
models = {
    "Dummy": DummyClassifier(strategy="most_frequent"),

    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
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
            hidden_layer_sizes=(30, 20),
            max_iter=150,
            early_stopping=True,
            random_state=42
        )
    )
}

# 4. Create 3-fold cross-validation
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

# 5. Train and evaluate each model
results = []

for name, model in models.items():

    print("\nTraining:", name)

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "macro_f1": "f1_macro"
        },
        n_jobs=1
    )

    mean_accuracy = scores["test_accuracy"].mean()
    mean_f1 = scores["test_macro_f1"].mean()

    print("CV Accuracy:", round(mean_accuracy, 4))
    print("CV Macro-F1:", round(mean_f1, 4))

    results.append({
        "Model": name,
        "CV Accuracy": mean_accuracy,
        "CV Macro-F1": mean_f1,
        "F1 Std": scores["test_macro_f1"].std()
    })

# 6. Save results
Path("results").mkdir(exist_ok=True)

df = pd.DataFrame(results)
df.to_csv("results/cv_baselines.csv", index=False)

print("\nMODEL COMPARISON")
print(df.to_string(index=False))

print("\nSaved to results/cv_baselines.csv")
