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
actor = Actor(observation_dim, action_dim)
critic = Critic(observation_dim)

batch_size = 1
num_timesteps = 128
num_iterations = 1

def rollout_buffer(n_timesteps, observation_dim):
    return (
        torch.zeros((n_timesteps, observation_dim)),
        torch.zeros(n_timesteps, dtype=torch.long),
        torch.zeros(n_timesteps),
        torch.zeros(n_timesteps),
        torch.zeros(n_timesteps),
        torch.zeros(n_timesteps, dtype=torch.bool),
        torch.zeros(n_timesteps, dtype=torch.bool)
    )

def train(n_iterations: int, n_timesteps: int, num_epochs: int, rnd_seed = 42, log = False):
    torch.manual_seed(rnd_seed)
    np.random.seed(rnd_seed)

    global_step = 0

    observation, _ = env.reset()
    observation = torch.as_tensor(observation, dtype=torch.float32)
    observations, actions, log_probs, rewards, values, terminateds, truncateds = rollout_buffer(n_timesteps, observation_dim)

    for iteration in range(n_iterations):
        # Rollout sammeln
        for timestep in range(n_timesteps):
            global_step += 1

            with torch.no_grad():
                distribution = actor.get_distribution(observation)
                action = distribution.sample()
                log_prob = distribution.log_prob(action)
                value = critic(observation)

            next_observation, reward, terminated, truncated, _ = env.step(action.item())

            observations[timestep] = observation
            actions[timestep] = action
            log_probs[timestep] = log_prob
            rewards[timestep] = reward
            values[timestep] = value
            terminateds[timestep] = terminated
            truncateds[timestep] = truncated

            done = terminated or truncated

            if done:
                next_observation, _ = env.reset()

            observation = torch.as_tensor(next_observation, dtype=torch.float32)

        # GAE

        for epoch in range(num_epochs):
            # Actor und Critic trainieren
            pass

    if log:
        print(observations, actions, log_probs, rewards, values, dones)


train(1, 128, 1, 42)
train(2, 5, 1, 42, True)

#iterate

    # for every Actor:
        #execute policy for T timesteps = "fixed-length trajectory segments"
        #Advantages (GAE)

    # for K Epochs:
        # Policy and Critic with mini batches

    # update old policy

env.close()