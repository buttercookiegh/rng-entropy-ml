"""Dataset audit and source-level statistics (paper Tables I and II, Eq. 3).

Run from the repository root:
    uv run python scripts/dataset_audit.py
"""

import hashlib
import numpy as np
import pandas as pd
from pathlib import Path

PATH = Path("data/raw/AI_2qubits_training_data.txt")
EXPECTED_SHA256 = "7ac4a8c21214ecc2878a8863c7e57f28bfd889341302db2e73335a9b1c49539b"

# Step 1: Checksum
sha = hashlib.sha256(PATH.read_bytes()).hexdigest()
print("SHA-256:", sha, "(matches)" if sha == EXPECTED_SHA256 else "(DOES NOT MATCH)")

# Step 2: Parse and check every row
bitstrings, labels, malformed = [], [], 0
for line in PATH.read_text().splitlines():
    parts = line.split()
    if len(parts) != 2 or len(parts[0]) != 100 or set(parts[0]) - {"0", "1"}:
        malformed += 1
        continue
    bitstrings.append(parts[0])
    labels.append(int(parts[1]))

X = np.array([[int(b) for b in s] for s in bitstrings])
y = np.array(labels)
ones = int(X.sum())

print("\nTABLE I: DATASET AUDIT")
print("Sequences:", len(y))
print("Bits per sequence:", X.shape[1])
print("Class counts:", {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))})
print("Total zeros / ones:", X.size - ones, "/", ones)
print("Pooled fraction of ones:", round(ones / X.size, 5))
print("Malformed rows:", malformed)
print("Duplicate bitstrings:", len(bitstrings) - len(set(bitstrings)))

# Step 3: Per-sequence statistics
f1 = X.mean(axis=1)
transition = (X[:, 1:] != X[:, :-1]).mean(axis=1)

def longest_run(row):
    best = run = 1
    for a, b in zip(row[:-1], row[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return best

lmax = np.array([longest_run(r) for r in X])

def h2(p):
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))

rows = []
for source in (1, 2, 3):
    m = y == source
    rows.append({
        "Source": source,
        "Mean f1": f1[m].mean(),
        "SD f1": f1[m].std(ddof=1),
        "Mean T": transition[m].mean(),
        "Mean Lmax": lmax[m].mean(),
        "h2(mean f1)": h2(f1[m].mean()),
        "Mean f1 odd positions": X[m][:, 0::2].mean(),
        "Mean f1 even positions": X[m][:, 1::2].mean(),
    })

table = pd.DataFrame(rows)
print("\nTABLE II: SOURCE-LEVEL STATISTICS (all 2,000 sequences per source)")
print(table.round(5).to_string(index=False))

Path("results").mkdir(exist_ok=True)
table.to_csv("results/dataset_audit.csv", index=False)
print("\nSaved to results/dataset_audit.csv")
