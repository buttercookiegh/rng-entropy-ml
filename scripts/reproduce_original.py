"""Historical reproduction (R1) of NoiseVsRandomness/notebooks/ML_solution.ipynb.

Run from the root of rng-entropy-ml:
  uv run python scripts/reproduce_original.py --epochs 2 --output-dir results/reproduction/smoke
  uv run python scripts/reproduce_original.py

Requires scripts/reference_model.py containing the original Net class.
"""

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset, random_split

from reference_model import Net


def get_accuracy(loader, model, device):
    """Match the notebook: no automatic model.eval() call here."""
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            predicted = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--output-dir", default="results/reproduction")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be a positive integer")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")  # Mac: matches the notebook's CPU path (no CUDA)

    # Match the original notebook's initialization RNG state.
    torch.manual_seed(0)

    rows = np.loadtxt("data/raw/AI_2qubits_training_data.txt", dtype=str)
    assert rows.shape == (6000, 2), f"Unexpected dataset shape: {rows.shape}"
    assert all(len(b) == 100 and set(b) <= {"0", "1"} for b in rows[:, 0])
    assert set(rows[:, 1]) == {"1", "2", "3"}

    X = torch.tensor(
        np.array([[int(bit) for bit in bits] for bits in rows[:, 0]]),
        dtype=torch.float32,
    )
    Y = torch.tensor(rows[:, 1].astype(int) - 1, dtype=torch.long)

    # Instantiate Net *before* setting seed 89, as in the notebook.
    net = Net().to(device)
    assert sum(p.numel() for p in net.parameters()) == 3713
    criterion = nn.CrossEntropyLoss()
    torch.manual_seed(89)
    optimizer = optim.Adam(net.parameters(), lr=0.001)

    dataset = TensorDataset(X, Y)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=True)

    # Save split row IDs: this historical split is not the project's fixed split.
    np.savez(
        out / "historical_split_indices.npz",
        train_idx=np.asarray(train_dataset.indices),
        test_idx=np.asarray(test_dataset.indices),
    )

    history = []
    start = time.perf_counter()
    for epoch in range(args.epochs):
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            l1_norm = sum(p.abs().sum() for p in net.parameters())
            loss += 0.002 * l1_norm
            loss.backward()
            optimizer.step()

        # Original notebook evaluates and logs at epochs 0, 10, ..., 990.
        # Its printed loss is the *last mini-batch loss*, not an epoch average.
        if epoch % 10 == 0:
            train_acc = get_accuracy(train_loader, net, device)
            batch_loss = float(loss.item())
            print(
                f"Epoch {epoch:4d} | last batch loss: {batch_loss:.6f}"
                f" | training accuracy: {train_acc:.4f}",
                flush=True,
            )
            history.append({
                "epoch": epoch,
                "last_batch_penalized_loss": batch_loss,
                "training_accuracy": train_acc,
            })

    train_seconds = time.perf_counter() - start
    net.eval()
    original_style_test_accuracy = get_accuracy(test_loader, net, device)

    # Extra metrics not provided by the notebook. Same test row indices.
    test_ids = np.asarray(test_dataset.indices)
    with torch.no_grad():
        y_pred = net(X[test_ids].to(device)).argmax(dim=1).cpu().numpy()
    y_true = Y[test_ids].numpy()
    test_f1 = float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro"))
    assert np.isclose(original_style_test_accuracy, accuracy_score(y_true, y_pred))

    with (out / "training_history.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    with (out / "original_predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["original_row", "actual_label_1_to_3", "predicted_label_1_to_3"])
        writer.writerows(zip(test_ids.tolist(), (y_true + 1).tolist(), (y_pred + 1).tolist()))

    summary = {
        "experiment": "R1: original-notebook-style historical reproduction",
        "dataset": "AI_2qubits_training_data.txt",
        "n_train": train_size,
        "n_test": test_size,
        "seed_before_model_initialization": 0,
        "seed_before_optimizer_and_random_split": 89,
        "split_method": "torch.utils.data.random_split, unstratified",
        "architecture": [100, 30, 20, 3],
        "trainable_parameters": 3713,
        "dropout": "calls retained but outputs discarded, matching notebook",
        "batch_size": 8,
        "epochs_completed": args.epochs,
        "optimizer": "Adam",
        "learning_rate": 0.001,
        "l1_coefficient": 0.002,
        "test_accuracy": float(original_style_test_accuracy),
        "test_macro_f1": test_f1,
        "training_seconds": train_seconds,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "original_notebook_saved_accuracy": 0.58666667,
        "is_full_1000_epoch_reproduction": args.epochs == 1000,
    }
    (out / "original_run.json").write_text(json.dumps(summary, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([r["epoch"] for r in history],
            [r["last_batch_penalized_loss"] for r in history])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Last-batch cross-entropy + L1 loss")
    ax.set_title("Original Reference Network: Logged Training Loss")
    fig.tight_layout()
    fig.savefig(out / "reference_training_curve.pdf")
    plt.close(fig)

    print("\nHISTORICAL REPRODUCTION (R1)")
    print(f"Epochs completed: {args.epochs}")
    print(f"Test accuracy: {original_style_test_accuracy:.4f} ({original_style_test_accuracy:.2%})")
    print(f"Test macro-F1: {test_f1:.4f}")
    print(f"Notebook saved accuracy: 58.67%")
    print(f"Saved files to: {out}")


if __name__ == "__main__":
    main()
