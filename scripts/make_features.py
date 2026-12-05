
import numpy as np
from pathlib import Path

# Load original bitstrings and labels
bitstrings = []
labels = []

with open("data/raw/AI_2qubits_training_data.txt") as file:
    for line in file:
        bits, label = line.split()
        bitstrings.append(bits)
        labels.append(int(label))

# Feature set 1: Raw 100 bits
X_raw = np.array([
    [int(bit) for bit in bits]
    for bits in bitstrings
])

# Feature sets 2 and 3
basic = []
expanded = []

for bits in bitstrings:

    # Feature 1: Frequency of ones
    frequency = bits.count("1") / 100

    # Feature 2: Transition rate
    transitions = sum(
        bits[i] != bits[i+1]
        for i in range(99)
    )
    transition_rate = transitions / 99

    # Feature 3: Longest consecutive run
    current_run = 1
    longest_run = 1

    for i in range(1, 100):
        if bits[i] == bits[i-1]:
            current_run += 1
        else:
            current_run = 1

        longest_run = max(longest_run, current_run)

    basic_features = [
        frequency,
        transition_rate,
        longest_run
    ]

    basic.append(basic_features)

    # Feature 4: Lag-2 agreement rate
    lag2 = sum(
        bits[i] == bits[i+2]
        for i in range(98)
    ) / 98

    # Features 5-8: Ones frequency in each 25-bit block
    blocks = [
        bits[i:i+25].count("1") / 25
        for i in range(0, 100, 25)
    ]

    expanded_features = basic_features + [lag2] + blocks
    expanded.append(expanded_features)

# Convert to NumPy arrays
X_basic = np.array(basic, dtype=float)
X_expanded = np.array(expanded, dtype=float)
y = np.array(labels)

# Save feature matrices
Path("data/processed").mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    "data/processed/features.npz",
    X_raw=X_raw,
    X_basic=X_basic,
    X_expanded=X_expanded,
    y=y
)

print("Raw shape:", X_raw.shape)
print("Basic shape:", X_basic.shape)
print("Expanded shape:", X_expanded.shape)
print("Labels shape:", y.shape)
print("Features saved successfully!")

