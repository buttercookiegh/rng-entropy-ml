"""R2: Match the reference PyTorch MLP to the project's saved test split.

Run from the root of rng-entropy-ml, after R1 and final_evaluation.py:
    uv run python scripts/compare_reference.py --epochs 2 --output-dir results/reproduction/matched_smoke
    uv run python scripts/compare_reference.py

Inputs (existing; do NOT regenerate after seeing held-out results):
    data/processed/features.npz
    data/processed/split_indices.npz
    results/final_predictions.csv
    scripts/reference_model.py

Outputs are always saved separately from R1 and the original LR evaluation.
"""

import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, f1_score,
)
from torch.utils.data import DataLoader, Subset, TensorDataset

from reference_model import Net


def training_accuracy(loader, net):
    """Mirror R1's train-mode accuracy call, including its RNG consumption."""
    num_correct, num_seen = 0, 0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            pred = net(X_batch).argmax(dim=1)
            num_correct += int((pred == y_batch).sum().item())
            num_seen += len(y_batch)
    return num_correct / num_seen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--output-dir", default="results/reproduction/matched")
    p.add_argument("--bootstrap", type=int, default=1000)
    args = p.parse_args()
    if args.epochs < 1 or args.bootstrap < 1:
        p.error("epochs and bootstrap must be positive")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    data = np.load("data/processed/features.npz")
    split = np.load("data/processed/split_indices.npz")
    raw, y = data["X_raw"], data["y"].astype(int)
    train_idx, test_idx = split["train_idx"], split["test_idx"]
    assert raw.shape == (6000, 100), f"Unexpected features: {raw.shape}"
    assert y.shape == (6000,) and set(y) == {1, 2, 3}
    assert len(train_idx) == 4800 and len(test_idx) == 1200
    assert len(set(train_idx) & set(test_idx)) == 0

    # Load the previous LR predictions instead of retraining/selecting LR on test data.
    lr_file = Path("results/final_predictions.csv")
    if not lr_file.exists():
        raise FileNotFoundError(
            f"{lr_file} is missing. Run your original scripts/final_evaluation.py first."
        )
    lr = pd.read_csv(lr_file)
    required = {"Original Row", "Actual", "Predicted"}
    if not required.issubset(lr.columns):
        raise ValueError(f"{lr_file} needs columns: {sorted(required)}")
    if not lr["Original Row"].is_unique:
        raise ValueError("Duplicate row indices in original LR predictions")
    lr = lr.set_index("Original Row").reindex(test_idx)
    if lr[["Actual", "Predicted"]].isna().any().any():
        raise ValueError("LR predictions do not cover every saved test row")
    y_test = y[test_idx]
    if not np.array_equal(lr["Actual"].to_numpy().astype(int), y_test):
        raise ValueError("LR saved true labels do not match the saved test split")
    pred_lr = lr["Predicted"].to_numpy().astype(int)

    # Match R1 architecture and training procedure; only the split is changed.
    torch.manual_seed(0)
    net = Net().to("cpu")
    assert sum(p.numel() for p in net.parameters()) == 3713
    torch.manual_seed(89)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)

    tensor_data = TensorDataset(
        torch.from_numpy(raw).to(torch.float32),
        torch.from_numpy(y - 1).to(torch.long),
    )
    train_loader = DataLoader(Subset(tensor_data, train_idx.tolist()),
                              batch_size=8, shuffle=True)

    history = []
    start = time.perf_counter()
    net.train()
    for epoch in range(args.epochs):
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = net(xb)
            loss = criterion(logits, yb)
            l1_penalty = sum(p.abs().sum() for p in net.parameters())
            loss = loss + 0.002 * l1_penalty
            loss.backward()
            optimizer.step()

        if epoch % 10 == 0 or epoch == args.epochs - 1:
            # R1 logs last mini-batch loss and a train-mode accuracy.
            train_acc = training_accuracy(train_loader, net)
            history.append({
                "epoch": epoch,
                "last_batch_penalized_loss": float(loss.item()),
                "training_accuracy": train_acc,
            })
            print(f"Epoch {epoch:4d} | loss {loss.item():.6f} | train accuracy {train_acc:.4f}",
                  flush=True)
    elapsed = time.perf_counter() - start

    net.eval()
    with torch.no_grad():
        logits = net(torch.from_numpy(raw[test_idx]).to(torch.float32))
        pred_ref = logits.argmax(dim=1).numpy() + 1

    scores = {
        "Logistic Regression (existing result)": {
            "accuracy": float(accuracy_score(y_test, pred_lr)),
            "macro_f1": float(f1_score(y_test, pred_lr, average="macro", labels=[1, 2, 3])),
        },
        "Reference MLP (matched split)": {
            "accuracy": float(accuracy_score(y_test, pred_ref)),
            "macro_f1": float(f1_score(y_test, pred_ref, average="macro", labels=[1, 2, 3])),
        },
    }

    # Paired bootstrap compares the classifiers on *the same* sampled rows.
    rng = np.random.default_rng(2026)
    delta_acc, delta_f1 = [], []
    for _ in range(args.bootstrap):
        sample = rng.integers(0, len(test_idx), len(test_idx))
        yt, r, l = y_test[sample], pred_ref[sample], pred_lr[sample]
        delta_acc.append(accuracy_score(yt, r) - accuracy_score(yt, l))
        delta_f1.append(
            f1_score(yt, r, average="macro", labels=[1, 2, 3], zero_division=0)
            - f1_score(yt, l, average="macro", labels=[1, 2, 3], zero_division=0)
        )
    ci_acc = np.percentile(delta_acc, [2.5, 97.5]).tolist()
    ci_f1 = np.percentile(delta_f1, [2.5, 97.5]).tolist()

    pd.DataFrame(history).to_csv(out / "matched_training_history.csv", index=False)
    pd.DataFrame({
        "Original Row": test_idx,
        "Actual": y_test,
        "LR Predicted": pred_lr,
        "Reference MLP Predicted": pred_ref,
    }).to_csv(out / "matched_predictions.csv", index=False)
    pd.DataFrame([{"Model": name, **val} for name, val in scores.items()]).to_csv(
        out / "matched_comparison.csv", index=False)
    summary = {
        "experiment": "R2 matched test split (post-hoc comparison)",
        "architecture": [100, 30, 20, 3],
        "epochs": args.epochs,
        "optimizer": "Adam, lr=0.001",
        "batch_size": 8,
        "L1": 0.002,
        "dropout": "outputs discarded to mirror the original notebook",
        "initialization_seed": 0,
        "training_seed": 89,
        "train_count": len(train_idx),
        "test_count": len(test_idx),
        "scores": scores,
        "delta_definition": "Reference MLP minus Logistic Regression",
        "accuracy_delta": scores["Reference MLP (matched split)"]["accuracy"] - scores["Logistic Regression (existing result)"]["accuracy"],
        "accuracy_delta_95pct_paired_bootstrap_CI": ci_acc,
        "macro_f1_delta": scores["Reference MLP (matched split)"]["macro_f1"] - scores["Logistic Regression (existing result)"]["macro_f1"],
        "macro_f1_delta_95pct_paired_bootstrap_CI": ci_f1,
        "bootstrap_resamples": args.bootstrap,
        "training_seconds_reference_mlp": elapsed,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "note": "Final test set was previously inspected in project development; label this extension post-hoc. Paired CIs assume sequence-level independence.",
    }
    (out / "matched_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot([row["epoch"] for row in history],
            [row["last_batch_penalized_loss"] for row in history])
    ax.set(xlabel="Epoch", ylabel="Last-batch cross-entropy + L1",
           title="Reference MLP Training on the Matched Split")
    fig.tight_layout()
    fig.savefig(out / "matched_training_curve.pdf")
    plt.close(fig)

    ConfusionMatrixDisplay.from_predictions(y_test, pred_ref, labels=[1, 2, 3], cmap="Blues")
    plt.title("Reference MLP: Matched Test Split")
    plt.tight_layout()
    plt.savefig(out / "matched_reference_confusion_matrix.pdf")
    plt.close()

    print("\nMATCHED REFERENCE COMPARISON (R2)")
    for name, result in scores.items():
        print(f"{name}: accuracy={result['accuracy']:.4f}, macro-F1={result['macro_f1']:.4f}")
    print(f"Reference MLP - LR accuracy difference: {summary['accuracy_delta']:+.4f}")
    print(f"95% paired bootstrap CI for accuracy difference: {ci_acc}")
    print(f"Reference MLP - LR macro-F1 difference: {summary['macro_f1_delta']:+.4f}")
    print(f"95% paired bootstrap CI for macro-F1 difference: {ci_f1}")
    print(f"Saved R2 evidence to: {out}")


if __name__ == "__main__":
    main()
