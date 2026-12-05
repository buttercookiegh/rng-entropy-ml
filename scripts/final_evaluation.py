
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

# Step 1: Load our saved data
data = np.load("data/processed/features.npz")
split = np.load("data/processed/split_indices.npz")

X = data["X_raw"]
y = data["y"]

train_idx = split["train_idx"]
test_idx = split["test_idx"]

X_train = X[train_idx]
X_test = X[test_idx]

y_train = y[train_idx]
y_test = y[test_idx]

# Step 2: Create the selected model
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(C=1, max_iter=1000)
)

# Step 3: Train on all training observations
model.fit(X_train, y_train)

# Step 4: Predict unseen test observations
predictions = model.predict(X_test)

# Step 5: Calculate final test metrics
accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(
    y_test, predictions, average="macro"
)

print("\nFINAL TEST RESULTS")
print("Test accuracy:", round(accuracy, 4))
print("Test macro-F1:", round(macro_f1, 4))

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test, predictions, digits=4
))

# Step 6: Bootstrap confidence intervals
rng = np.random.default_rng(42)

accuracy_samples = []
f1_samples = []

n = len(y_test)

for _ in range(1000):
    sample = rng.choice(n, size=n, replace=True)

    true = y_test[sample]
    pred = predictions[sample]

    accuracy_samples.append(
        accuracy_score(true, pred)
    )

    f1_samples.append(
        f1_score(
            true, pred,
            labels=[1, 2, 3],
            average="macro",
            zero_division=0
        )
    )

accuracy_ci = np.percentile(
    accuracy_samples, [2.5, 97.5]
)

f1_ci = np.percentile(
    f1_samples, [2.5, 97.5]
)

print("\n95% BOOTSTRAP CONFIDENCE INTERVALS")
print("Accuracy CI:", accuracy_ci)
print("Macro-F1 CI:", f1_ci)

# Step 7: Save final results
Path("results/figures").mkdir(
    parents=True, exist_ok=True
)

pd.DataFrame([{
    "Model": "Logistic Regression",
    "Features": "Raw 100 bits",
    "Test Accuracy": accuracy,
    "Test Macro-F1": macro_f1,
    "Accuracy CI Low": accuracy_ci[0],
    "Accuracy CI High": accuracy_ci[1],
    "F1 CI Low": f1_ci[0],
    "F1 CI High": f1_ci[1]
}]).to_csv(
    "results/final_test_results.csv",
    index=False
)

pd.DataFrame({
    "Original Row": test_idx,
    "Actual": y_test,
    "Predicted": predictions
}).to_csv(
    "results/final_predictions.csv",
    index=False
)

# Step 8: Save confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    labels=[1, 2, 3],
    cmap="Blues"
)

plt.title("Logistic Regression - RNG Source Classification")
plt.tight_layout()
plt.savefig(
    "results/figures/final_confusion_matrix.png",
    dpi=300
)

plt.close()

print("\nFinal results and figure saved!")
