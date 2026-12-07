import torch
import torch.nn as nn
import torch.nn.functional as F

from src.observations import (
    FACT_ACTION_COUNT,
    FACT_ACTION_FEATURES,
    FACT_GLOBAL_FEATURES,
    FACT_LANE_COUNT,
    FACT_LANE_FEATURES,
)


class FactDQN(nn.Module):

    def __init__(self, num_actions=5):
        super().__init__()

        self.lane_encoder = nn.Sequential(
            nn.Linear(FACT_LANE_FEATURES, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )
        self.lane_embeddings = nn.Parameter(
            torch.empty(FACT_LANE_COUNT, 32)
        )
        nn.init.normal_(self.lane_embeddings, mean=0.0, std=0.02)

        context_size = (
            FACT_GLOBAL_FEATURES
            + FACT_ACTION_COUNT * FACT_ACTION_FEATURES
        )
        self.fusion = nn.Sequential(
            nn.Linear(FACT_LANE_COUNT * 32 + context_size, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
        )
        self.residual = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
        )
        self.value_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_actions),
        )

    def forward(self, x):
        batch_size = x.shape[0]
        lane_start = FACT_GLOBAL_FEATURES
        lane_end = lane_start + FACT_LANE_COUNT * FACT_LANE_FEATURES

        lanes = x[:, lane_start:lane_end].reshape(
            batch_size,
            FACT_LANE_COUNT,
            FACT_LANE_FEATURES,
        )
        context = torch.cat(
            [x[:, :lane_start], x[:, lane_end:]],
            dim=1,
        )

        encoded_lanes = (
            self.lane_encoder(lanes)
            + self.lane_embeddings.unsqueeze(0)
        )
        fused = torch.cat(
            [encoded_lanes.flatten(start_dim=1), context],
            dim=1,
        )

        hidden = self.fusion(fused)
        hidden = hidden + self.residual(hidden)
        return self.value_head(F.relu(hidden))
