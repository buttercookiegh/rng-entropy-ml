
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from collections import Counter

# Read the original data
path = "data/raw/AI_2qubits_training_data.txt"

labels = []
bitstrings = []

with open(path) as file:
    for line in file:
        bits, label = line.split()
        bitstrings.append(bits)
        labels.append(int(label))

# Check the dataset before splitting
assert len(labels) == 6000
assert all(len(bits) == 100 and set(bits) <= {"0", "1"}
           for bits in bitstrings)
assert Counter(labels) == {1: 2000, 2: 2000, 3: 2000}
assert len(set(bitstrings)) == len(bitstrings)

# Create indices for all 6000 observations
indices = np.arange(len(labels))

# Divide into training and testing indices
train_idx, test_idx = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

# Save the split
Path("data/processed").mkdir(parents=True, exist_ok=True)

np.savez(
    "data/processed/split_indices.npz",
    train_idx=train_idx,
    test_idx=test_idx
)

print("Training sequences:", len(train_idx))
print("Testing sequences:", len(test_idx))
print("Training labels:", Counter(np.array(labels)[train_idx]))
print("Testing labels:", Counter(np.array(labels)[test_idx]))
print("Overlap:", len(set(train_idx) & set(test_idx)))
print("Split saved successfully!")
