"""Plot train and validation macro-F1 as CV training-set size increases."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import learning_curve

from study_models import study_folds, study_models


def calculate_learning_curves(x_train, y_train, models):
    rows = []
    for name, model in models.items():
        sizes, train_scores, val_scores = learning_curve(
            model, x_train, y_train, cv=study_folds(),
            train_sizes=[0.25, 0.50, 0.75, 1.00], scoring="f1_macro", n_jobs=1,
        )
        for size, train, val in zip(sizes, train_scores, val_scores):
            rows.append({
                "Model": name,
                "Training Sequences": int(size),
                "Train Macro-F1": train.mean(),
                "Validation Macro-F1": val.mean(),
                "Validation Std": val.std(),
            })
    return pd.DataFrame(rows)


def main():
    with np.load("data/processed/features.npz") as data, np.load(
        "data/processed/split_indices.npz"
    ) as split:
        train_idx = split["train_idx"]
        x_train = data["X_raw"][train_idx].astype(float)
        y_train = data["y"][train_idx]
    selected = study_models()
    models = {"Logistic Regression": selected["Logistic Regression"], "MLP (64)": selected["MLP"]}
    table = calculate_learning_curves(x_train, y_train, models)
    Path("results").mkdir(exist_ok=True)
    table.to_csv("results/learning_curve.csv", index=False)
    print(table.to_string(index=False))

    colors = {"Logistic Regression": "#17365B", "MLP (64)": "#168783"}
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    for name, group in table.groupby("Model", sort=False):
        color = colors[name]
        sizes = group["Training Sequences"]
        val = group["Validation Macro-F1"]
        sd = group["Validation Std"]
        ax.plot(sizes, val, marker="o", color=color, label=f"{name} (validation)")
        ax.fill_between(sizes, val - sd, val + sd, color=color, alpha=0.15, linewidth=0)
        ax.plot(sizes, group["Train Macro-F1"], linestyle="--", color=color,
                alpha=0.7, label=f"{name} (train)")
    ax.set_xlabel("Training sequences per CV fit")
    ax.set_ylabel("Macro-F1")
    ax.set_xticks(sorted(table["Training Sequences"].unique()))
    ax.grid(alpha=0.15)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="upper center",
              bbox_to_anchor=(0.45, -0.25))
    fig.tight_layout()

    out = Path("paper/figures")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "learning_curve.pdf")
    plt.close(fig)
    print("Saved results/learning_curve.csv and paper/figures/learning_curve.pdf")


if __name__ == "__main__":
    main()
