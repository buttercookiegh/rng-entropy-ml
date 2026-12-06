"""Model settings selected on the raw inputs and shared by the study plots."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def study_models():
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(C=1, max_iter=1000)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=8, min_samples_leaf=5, random_state=42
        ),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64,), max_iter=150,
                early_stopping=True, random_state=42,
            ),
        ),
    }


def study_folds():
    return StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
