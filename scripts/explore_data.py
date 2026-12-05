print("My RNG analysis has started!")
frequencies = []
labels = []

with open("data/raw/AI_2qubits_training_data.txt") as file:
    for line in file:
        bits, label = line.split()

        ones = bits.count("1")
        frequency = ones / len(bits)

        frequencies.append(frequency)
        labels.append(int(label))

print("Total sequences:", len(frequencies))
print("First five frequencies:", frequencies[:5])
print("First five labels:", labels[:5])
import matplotlib.pyplot as plt

plt.hist(frequencies, bins=25, edgecolor="black")

plt.xlabel("Frequency of ones")
plt.ylabel("Number of sequences")
plt.title("RNG Frequency Distribution")

plt.show()

group1 = []
group2 = []
group3 = []

for frequency, label in zip(frequencies, labels):
    if label == 1:
        group1.append(frequency)
    elif label == 2:
        group2.append(frequency)
    elif label == 3:
        group3.append(frequency)

print("Group 1:", len(group1))
print("Group 2:", len(group2))
print("Group 3:", len(group3))

print("Mean group 1:", sum(group1) / len(group1))
print("Mean group 2:", sum(group2) / len(group2))
print("Mean group 3:", sum(group3) / len(group3))

plt.hist(group1, bins=25, alpha=0.5, label="Source 1")
plt.hist(group2, bins=25, alpha=0.5, label="Source 2")
plt.hist(group3, bins=25, alpha=0.5, label="Source 3")

plt.xlabel("Frequency of ones")
plt.ylabel("Number of sequences")
plt.title("Frequency Distribution by RNG Source")

plt.legend()
plt.show()