import torch
import torch.nn as nn
from torch.distributions import Categorical

class Actor(nn.Module):
    def __init__(self, observation_dim: int, action_dim: int):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(observation_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim)
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.network(observation)

    def get_distribution(self, observation: torch.Tensor) -> Categorical:
        logits = self.forward(observation)

        return Categorical(logits=logits)