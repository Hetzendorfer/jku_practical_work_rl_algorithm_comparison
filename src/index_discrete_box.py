import gymnasium as gym
import numpy as np
import torch
from networks.actor import Actor
from networks.critic import Critic

env = gym.make("LunarLander-v3")

assert isinstance(env.observation_space, gym.spaces.Box)
assert isinstance(env.action_space, gym.spaces.Discrete)

observation_dim = int(np.prod(env.observation_space.shape))
action_dim = int(env.action_space.n)

print(observation_dim)
print(action_dim)

actor = Actor(observation_dim, action_dim)
critic = Critic(observation_dim)

observation, _ = env.reset(seed=42)

state = torch.as_tensor(observation, dtype=torch.float32).flatten()

with torch.no_grad():
    distribution = actor.get_distribution(state)

    action = distribution.sample()
    log_prob = distribution.log_prob(action)
    value = critic(state)

print("Observation:", state)
print("Probabilities:", distribution.probs)
print("Action:", action)
print("Log Probability:", log_prob)
print("State Value:", value)

env.close()