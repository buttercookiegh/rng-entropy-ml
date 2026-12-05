
import torch
import torch.nn as nn


class Net(nn.Module):

    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(100, 30)
        self.dropout1 = nn.Dropout(0.2)

        self.fc3 = nn.Linear(30, 20)
        self.dropout2 = nn.Dropout(0.2)

        self.fc4 = nn.Linear(20, 3)

    def forward(self, x):

        x = torch.relu(self.fc1(x))
        self.dropout1(x)

        x = torch.relu(self.fc3(x))
        self.dropout2(x)

        x = self.fc4(x)

        return x
