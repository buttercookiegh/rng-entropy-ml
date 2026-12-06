"""Render the data, model and fit diagnostics with the saved project split."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import log_loss
from sklearn.tree import plot_tree
from threadpoolctl import threadpool_limits

from learning_curve import calculate_learning_curves
from study_models import study_folds, study_models


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "paper/figures"
RESULTS = ROOT / "results/diagnostics"
NAVY = "#17365B"
TEAL = "#168783"
ORANGE = "#B65A2C"
SLATE = "#435669"
GRAY = "#64748B"
PALE_BLUE = "#E9F1F6"
PALE_TEAL = "#DDEFEC"


def save_figure(fig, stem):
    fig.savefig(FIGURES / f"{stem}.pdf", metadata={"CreationDate": None}, facecolor="white")
    fig.savefig(FIGURES / f"{stem}.png", dpi=180, facecolor="white")
    plt.close(fig)


def clean_axes(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=axis, alpha=0.18)
    ax.set_axisbelow(True)


def panel_title(ax, label):
    ax.set_title(label, loc="left", fontsize=10, fontweight="bold", color=NAVY, pad=8)


def plot_data(x, basic, expanded, y, train_idx, test_idx):
    sources = np.unique(y)
    counts = pd.DataFrame({
        "Source": sources,
        "Development": [(y[train_idx] == source).sum() for source in sources],
        "Held-out test": [(y[test_idx] == source).sum() for source in sources],
    })
    counts.to_csv(RESULTS / "split_counts.csv", index=False)

    row = int(train_idx.min())
    fig, (record, split) = plt.subplots(
        1, 2, figsize=(7.15, 2.65), layout="constrained",
        gridspec_kw={"width_ratios": [1.18, 1.0]},
    )
    panel_title(record, "A. One record, three representations")
    record.axis("off")
    record.text(0, 0.96, f"File row {row + 1:,}   /   Source {y[row]}",
                va="top", fontsize=8, color=SLATE)
    for block, bits in enumerate(np.split(x[row], 4)):
        y_pos = 0.79 - block * 0.10
        start = block * len(bits) + 1
        end = start + len(bits) - 1
        record.text(0, y_pos, f"{start:>2}–{end:<3}", va="center",
                    fontfamily="monospace", fontsize=7, color=GRAY)
        record.text(0.20, y_pos, "".join(map(str, bits)), va="center",
                    fontfamily="monospace", fontsize=8.5, color=NAVY,
                    bbox={"facecolor": PALE_BLUE if block % 2 == 0 else PALE_TEAL,
                          "edgecolor": "none", "pad": 2})
    ones, transitions, run = basic[row]
    lag2, *blocks = expanded[row, 3:]
    block_values = ", ".join(f"{value:.2f}" for value in blocks)
    details = (
        ("Raw · 100", f"Ordered positions   |   {len(y):,} × {x.shape[1]}"),
        ("Basic · 3", f"Ones {ones:.2f} · transitions {transitions:.3f} · run {run:.0f}"),
        ("Expanded · 8", f"Add lag-2 {lag2:.3f} and blocks\n[{block_values}]"),
    )
    for pos, (name, detail) in zip((0.40, 0.27, 0.14), details):
        record.text(0, pos, name, va="top", fontsize=7.5, fontweight="bold", color=NAVY)
        record.text(0.32, pos, detail, va="top", fontsize=7.3, color=SLATE)

    panel_title(split, "B. Stratified 80/20 split")
    positions = np.arange(len(sources))
    develop = counts["Development"].to_numpy()
    test = counts["Held-out test"].to_numpy()
    split.barh(positions, develop, height=0.52, color=NAVY)
    split.barh(positions, test, left=develop, height=0.52, color=PALE_TEAL)
    for pos, n_train, n_test in zip(positions, develop, test):
        split.text(n_train / 2, pos, f"{n_train:,} development", va="center", ha="center",
                   color="white", fontsize=7.5, fontweight="bold")
        split.text(n_train + n_test / 2, pos, f"{n_test:,} test", va="center", ha="center",
                   color=NAVY, fontsize=7.3, fontweight="bold")
    split.set_yticks(positions, [f"Source {source}" for source in sources], fontsize=8)
    split.set_ylim(len(sources) - 0.45, -0.55)
    split.set_xlim(0, (develop + test).max())
    split.set_xticks([])
    split.tick_params(left=False)
    split.spines[:].set_visible(False)
    cv_train, cv_valid = next(study_folds().split(x[train_idx], y[train_idx]))
    split.set_xlabel(
        f"{develop.sum():,} development   /   {test.sum():,} held out\n"
        f"Per CV fold   {len(cv_train):,} fit   +   {len(cv_valid):,} validate",
        fontsize=7.8, color=SLATE, labelpad=6,
    )
    save_figure(fig, "data_and_split")


def plot_models(mlp, forest, input_width):
    fig, (network, tree) = plt.subplots(
        1, 2, figsize=(7.15, 3.00), layout="constrained",
        gridspec_kw={"width_ratios": [0.8, 1.3]},
    )
    panel_title(network, "A. Study MLP")
    network.axis("off")
    hidden_width, = mlp.hidden_layer_sizes
    output_width = len(forest.classes_)
    layers = (
        (f"{input_width} inputs", "standardized bit positions"),
        (f"{hidden_width} hidden units", "dense layer + ReLU"),
        (f"{output_width} outputs", "softmax class probabilities"),
    )
    for center, (name, detail) in zip((0.81, 0.53, 0.25), layers):
        network.add_patch(FancyBboxPatch(
            (0.02, center - 0.092), 0.92, 0.184,
            boxstyle="round,pad=0.01,rounding_size=0.025",
            facecolor=PALE_BLUE if center > 0.3 else PALE_TEAL, edgecolor="none",
        ))
        network.text(0.48, center + 0.024, name, va="center", ha="center",
                     fontsize=9, fontweight="bold", color=NAVY)
        network.text(0.48, center - 0.038, detail, va="center", ha="center",
                     fontsize=7.7, color=SLATE)
    for top in (0.81, 0.53):
        network.annotate("", xy=(0.48, top - 0.177), xytext=(0.48, top - 0.102),
                         arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.15})
    count = (input_width + 1) * hidden_width + (hidden_width + 1) * output_width
    network.text(0.48, 0.044, f"{count:,} trainable weights and biases", ha="center",
                 fontsize=7.8, color=SLATE)

    annotations = plot_tree(
        forest.estimators_[0], ax=tree, max_depth=1,
        feature_names=[f"Bit {idx}" for idx in range(1, input_width + 1)],
        class_names=[f"Source {source}" for source in forest.classes_],
        impurity=False, label="root", proportion=True, rounded=True, filled=True, fontsize=7,
    )
    for annotation in annotations:
        if annotation.get_text().strip() == "(...)":
            annotation.get_bbox_patch().set(facecolor="#F1F5F9", edgecolor="#9FB6C8")
    panel_title(tree, f"B. Random Forest · tree 1 of {len(forest.estimators_)}")
    tree.text(0.50, 0.012, "Each tree estimates class probabilities. The forest averages them.",
              transform=tree.transAxes, ha="center", fontsize=6.9, color=SLATE)
    save_figure(fig, "model_anatomy")


def mlp_loss_history(mlp_pipeline, x_train, y_train):
    """Track predictive loss using fixed epochs and external CV validation."""
    scaler, mlp = (step for _, step in mlp_pipeline.steps)
    classes = np.unique(y_train)
    rows = []
    for fold, (fit, val) in enumerate(study_folds().split(x_train, y_train), start=1):
        fold_scaler = clone(scaler)
        x_fit = fold_scaler.fit_transform(x_train[fit])
        x_val = fold_scaler.transform(x_train[val])
        y_fit, y_val = y_train[fit], y_train[val]
        model = clone(mlp).set_params(
            early_stopping=False, random_state=np.random.RandomState(mlp.random_state),
        )
        for epoch in range(1, mlp.max_iter + 1):
            model.partial_fit(x_fit, y_fit, classes=classes)
            rows.append({
                "Fold": fold,
                "Epoch": epoch,
                "Train Log Loss": log_loss(y_fit, model.predict_proba(x_fit), labels=classes),
                "Validation Log Loss": log_loss(y_val, model.predict_proba(x_val), labels=classes),
            })
    return pd.DataFrame(rows)


def plot_fit(size_history, loss_history, uniform_loss):
    fig, (sizes, epochs) = plt.subplots(1, 2, figsize=(7.15, 2.85), layout="constrained")
    panel_title(sizes, "A. Fitting gap as sample size increases")
    panel_title(epochs, "B. MLP loss across epochs")
    colors = {"Logistic Regression": NAVY, "Random Forest": ORANGE, "MLP": TEAL}
    names = {"Logistic Regression": "LR", "Random Forest": "RF", "MLP": "MLP"}
    for (name, group), marker in zip(size_history.groupby("Model", sort=False), ("o", "s", "^")):
        n = group["Training Sequences"]
        sizes.plot(n, group["Train Macro-F1"], color=colors[name], ls="--", lw=1.25)
        sizes.plot(n, group["Validation Macro-F1"], color=colors[name], lw=1.65,
                   marker=marker, ms=3.5, label=names[name])
    sizes.set_xticks(size_history["Training Sequences"].unique())
    sizes.set_xlabel("Training sequences per fold", fontsize=8)
    sizes.set_ylabel("Macro-F1", fontsize=8)
    sizes.legend(title="Solid validation · dashed training", title_fontsize=7.2,
                 frameon=False, ncol=3, loc="center", bbox_to_anchor=(0.52, 0.76), fontsize=7.5)
    sizes.margins(y=0.15)
    clean_axes(sizes)

    loss = loss_history.groupby("Epoch")[["Train Log Loss", "Validation Log Loss"]].mean()
    best = loss["Validation Log Loss"].idxmin()
    epochs.axhline(uniform_loss, ls=":", lw=1.1, color=GRAY, label="Uniform probabilities")
    epochs.plot(loss.index, loss["Train Log Loss"], color=NAVY, ls="--", label="Training")
    epochs.plot(loss.index, loss["Validation Log Loss"], color=TEAL, lw=1.65, label="Validation")
    epochs.scatter(best, loss.loc[best, "Validation Log Loss"], color=TEAL, s=16, zorder=4)
    epochs.annotate(f"Min. at epoch {best}", (best, loss.loc[best, "Validation Log Loss"]),
                    xytext=(best + 9, uniform_loss + 0.31), fontsize=7.2, color=TEAL,
                    arrowprops={"arrowstyle": "-", "color": TEAL, "lw": 0.8})
    epochs.set_xticks([1, 30, 60, 90, 120, int(loss.index.max())])
    epochs.set_xlabel("Epoch · fixed-epoch diagnostic", fontsize=8)
    epochs.set_ylabel("Mean cross-entropy (nats)", fontsize=8)
    epochs.margins(y=0.12)
    epochs.set_ylim(bottom=0)
    epochs.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(0.05, 0.82))
    clean_axes(epochs)
    for ax in (sizes, epochs):
        ax.tick_params(labelsize=7.5)
    save_figure(fig, "fit_diagnostics")


def main():
    with np.load(ROOT / "data/processed/features.npz") as data, np.load(
        ROOT / "data/processed/split_indices.npz"
    ) as split:
        x, basic, expanded, y = (data[key] for key in ("X_raw", "X_basic", "X_expanded", "y"))
        train_idx, test_idx = split["train_idx"], split["test_idx"]
    if not np.array_equal(np.sort(np.r_[train_idx, test_idx]), np.arange(len(y))):
        raise ValueError("The saved split must contain each dataset row exactly once.")

    FIGURES.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42})
    plot_data(x, basic, expanded, y, train_idx, test_idx)

    x_train, y_train = x[train_idx].astype(float), y[train_idx]
    models = study_models()
    with threadpool_limits(limits=1):
        forest = models["Random Forest"].fit(x_train, y_train)
        plot_models(models["MLP"].steps[-1][1], forest, x_train.shape[1])
        size_history = calculate_learning_curves(x_train, y_train, models)
        loss_history = mlp_loss_history(models["MLP"], x_train, y_train)
    size_history.to_csv(RESULTS / "learning_curves.csv", index=False)
    loss_history.to_csv(RESULTS / "mlp_loss_history.csv", index=False)
    plot_fit(size_history, loss_history, np.log(len(np.unique(y_train))))

    largest = size_history["Training Sequences"].max()
    summary = size_history[size_history["Training Sequences"] == largest]
    print(f"\nTrain versus validation at {largest:,} development rows per CV fit")
    print(summary[["Model", "Train Macro-F1", "Validation Macro-F1"]].to_string(index=False))
    losses = loss_history.groupby("Epoch")[["Train Log Loss", "Validation Log Loss"]].mean()
    best = losses["Validation Log Loss"].idxmin()
    print(f"\nLowest mean validation log loss at epoch {best}: {losses.loc[best, 'Validation Log Loss']:.4f}")
    print(f"At epoch {losses.index.max()}: training {losses.iloc[-1, 0]:.4f}, validation {losses.iloc[-1, 1]:.4f}")
    print("\nSaved data_and_split, model_anatomy, and fit_diagnostics in paper/figures/.")


if __name__ == "__main__":
    main()
