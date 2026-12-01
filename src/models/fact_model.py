import torch.nn as nn
import torch.nn.functional as F


class FactDQN(nn.Module):

    def __init__(self, num_actions=5):

        super().__init__()

        self.fc1 = nn.Linear(50, 128)
        self.bn1 = nn.BatchNorm1d(128)

        self.fc2 = nn.Linear(128, 128)
        self.bn2 = nn.BatchNorm1d(128)

        self.fc3 = nn.Linear(128, 128)
        self.bn3 = nn.BatchNorm1d(128)

        self.fc4 = nn.Linear(128, 32)
        self.bn4 = nn.BatchNorm1d(32)

        self.fc5 = nn.Linear(32, num_actions)

    def _normalize(self, x, layer):

        if self.training and x.shape[0] == 1:

            # Action selection uses a single state while the model is training.
            return F.batch_norm(
                x,
                layer.running_mean,
                layer.running_var,
                layer.weight,
                layer.bias,
                training=False,
                momentum=layer.momentum,
                eps=layer.eps
            )

        return layer(x)

    def forward(self, x):

        x = F.relu(self._normalize(self.fc1(x), self.bn1))

        x = F.relu(self._normalize(self.fc2(x), self.bn2))

        x = F.relu(self._normalize(self.fc3(x), self.bn3))

        x = F.relu(self._normalize(self.fc4(x), self.bn4))

        x = self.fc5(x)

        return x