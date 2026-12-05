"""Additional candidate models ("did anything stronger help?").

Every model is tuned with a small grid using the SAME three training folds as
tune_models.py. The held-out test set is NOT used; these results are reported
as training-CV comparisons only, so the single final test of LR stays clean.

Run from the repository root:
    uv run python scripts/extra_models.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.neural_network import MLPClassifier

# Step 1: Load training rows only
data = np.load("data/processed/features.npz")
split = np.load("data/processed/split_indices.npz")

train_idx = split["train_idx"]
X_raw = data["X_raw"][train_idx].astype(float)
y_train = data["y"][train_idx]

# Step 2: n-gram (pattern-count) features, computed per sequence
def ngram_frequencies(X, max_k=4):
    """Fraction of each k-bit pattern (k = 1..max_k) inside each sequence.
    Gives 2 + 4 + 8 + 16 = 30 features. Each row uses only its own bits."""
    bits = X.astype(int)
    columns = []
    for k in range(1, max_k + 1):
        windows = bits.shape[1] - k + 1
        code = np.zeros((bits.shape[0], windows), dtype=int)
        for offset in range(k):
            code = code * 2 + bits[:, offset:offset + windows]
        for pattern in range(2 ** k):
            columns.append((code == pattern).mean(axis=1))
    return np.column_stack(columns)

def parity_features(X):
    """Fraction of ones at odd positions (1, 3, ..., 99) and at even
    positions (2, 4, ..., 100). The data file is named for two qubits, so this
    tests whether the bits behave like two interleaved streams."""
    return np.column_stack([X[:, 0::2].mean(axis=1), X[:, 1::2].mean(axis=1)])

def pair_pattern_features(X):
    """Frequency of each pattern 00, 01, 10, 11 over the 50 non-overlapping
    (odd, even) position pairs of a sequence."""
    code = 2 * X[:, 0::2].astype(int) + X[:, 1::2].astype(int)
    return np.column_stack([(code == v).mean(axis=1) for v in range(4)])

X_ngram = ngram_frequencies(X_raw)
X_parity = parity_features(X_raw)
X_pairs = pair_pattern_features(X_raw)
X_raw_ngram = np.hstack([X_raw, X_ngram])

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))

# Step 3: Candidates (name, features, model, small grid)
candidates = [
    ("Logistic Regression (reference)", "Raw (100)", X_raw, lr(),
     {"logisticregression__C": [1]}),
    ("SVM, RBF kernel", "Raw (100)", X_raw,
     make_pipeline(StandardScaler(), SVC()),
     {"svc__C": [0.3, 1, 3]}),
    ("Gradient boosting", "Raw (100)", X_raw,
     HistGradientBoostingClassifier(max_iter=200, random_state=42),
     {"learning_rate": [0.03, 0.1], "max_depth": [3, None]}),
    ("Logistic Regression", "n-gram counts (30)", X_ngram, lr(),
     {"logisticregression__C": [0.1, 1, 10]}),
    ("Logistic Regression", "Raw + n-gram (130)", X_raw_ngram, lr(),
     {"logisticregression__C": [0.1, 1, 10]}),
    ("Logistic Regression", "Odd/even fractions (2)", X_parity, lr(),
     {"logisticregression__C": [0.1, 1, 10]}),
    ("Logistic Regression", "Pair patterns (4)", X_pairs, lr(),
     {"logisticregression__C": [0.1, 1, 10]}),
    ("Random Forest", "Pair patterns (4)", X_pairs,
     RandomForestClassifier(n_estimators=100, min_samples_leaf=5, random_state=42),
     {"max_depth": [3, 5, 8]}),
    ("MLP", "Pair patterns (4)", X_pairs,
     make_pipeline(StandardScaler(),
                   MLPClassifier(max_iter=300, early_stopping=True, random_state=42)),
     {"mlpclassifier__hidden_layer_sizes": [(8,), (16,), (32,)]}),
    ("Logistic Regression", "Raw + pair patterns (104)", np.hstack([X_raw, X_pairs]), lr(),
     {"logisticregression__C": [0.1, 1, 10]}),
    ("Soft-vote ensemble (LR + MLP + RF)", "Raw (100)", X_raw,
     VotingClassifier([
         ("lr", make_pipeline(StandardScaler(),
                              LogisticRegression(C=1, max_iter=1000))),
         ("mlp", make_pipeline(StandardScaler(),
                               MLPClassifier(hidden_layer_sizes=(64,), max_iter=150,
                                             early_stopping=True, random_state=42))),
         ("rf", RandomForestClassifier(n_estimators=100, max_depth=8,
                                       min_samples_leaf=5, random_state=42)),
     ], voting="soft"),
     {}),
]

# Step 4: Tune each candidate on the training folds
rows = []
for name, features, X, model, grid in candidates:
    print(f"Running: {name} | {features}", flush=True)
    search = GridSearchCV(model, grid, cv=cv, scoring="f1_macro", n_jobs=1)
    search.fit(X, y_train)
    best = search.best_index_
    rows.append({
        "Model": name,
        "Features": features,
        "Best Parameters": search.best_params_,
        "CV Macro-F1": search.cv_results_["mean_test_score"][best],
        "F1 Std": search.cv_results_["std_test_score"][best],
    })

Path("results").mkdir(exist_ok=True)
table = pd.DataFrame(rows)
table.to_csv("results/extra_models.csv", index=False)

print("\nADDITIONAL MODELS (three-fold training CV, best setting per model)")
print(table.to_string(index=False))
print("\nSaved to results/extra_models.csv")
