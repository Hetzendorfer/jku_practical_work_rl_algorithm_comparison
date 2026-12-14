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

batch_size = 5
states = torch.randn(batch_size, observation_dim)

with torch.no_grad():
    distribution = actor.get_distribution(states)

    action = distribution.sample()
    log_prob = distribution.log_prob(action)
    value = critic(states)

print("Observation:", states.shape)
print("Probabilities:", distribution.probs.shape)
print("Action:", action.shape)
print("Log Probability:", log_prob.shape)
print("State Value:", value.shape)

env.close()