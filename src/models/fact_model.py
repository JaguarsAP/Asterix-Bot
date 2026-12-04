import torch.nn as nn
import torch.nn.functional as F


class FactDQN(nn.Module):

    def __init__(self, num_actions=5):
        super().__init__()

        self.fc1 = nn.Linear(50, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_actions)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)
