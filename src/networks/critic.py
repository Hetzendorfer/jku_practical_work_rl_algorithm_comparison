import torch
import torch.nn as nn

class Critic(nn.Module):
    def __init__(self, observation_dim: int):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(observation_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.network(observation).squeeze(-1)