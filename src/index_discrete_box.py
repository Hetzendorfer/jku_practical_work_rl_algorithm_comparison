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

def train(n_iterations: int, n_timesteps: int, num_epochs: int, rnd_seed = 42, log = False, Lambda = 1, gamma = 1, epsilon = 0.2, value_coef=0.5, entropy_coef=0.01, learning_rate = 2.5e-4, max_grad_norm = 0.5):
    torch.manual_seed(rnd_seed)
    np.random.seed(rnd_seed)

    parameters = list(actor.parameters()) + list(critic.parameters())
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)

    global_step = 0

    observation, _ = env.reset()
    observation = torch.as_tensor(observation, dtype=torch.float32)
    observations, actions, log_probs, rewards, values, terminateds, truncateds = rollout_buffer(n_timesteps, observation_dim)

    advantages = torch.zeros(n_timesteps)
    truncated_values = torch.zeros(n_timesteps)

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

            if truncated and not terminated:
                with torch.no_grad():
                    truncated_values[timestep] = critic(torch.as_tensor(next_observation, dtype=torch.float32))

            if terminated or truncated:
                next_observation, _ = env.reset()

            observation = torch.as_tensor(next_observation, dtype=torch.float32)

        # GAE
        with torch.no_grad():
            last_value = critic(observation)
            advantage = 0

            for t in reversed(range(n_timesteps)):
                next_value = 0

                if terminateds[t]:
                    next_value = 0
                elif truncateds[t]:
                    next_value = truncated_values[t]
                elif t == n_timesteps - 1:
                    next_value = last_value
                else:
                    next_value = values[t + 1]

                if terminateds[t] or truncateds[t]:
                    advantage = 0

                delta = rewards[t] + gamma * next_value - values[t]
                advantage = delta + gamma * Lambda * advantage

                advantages[t] = advantage

            # Returns für den Critic
            returns = advantages + values
            print("returns", returns)

        for epoch in range(num_epochs):
            # Actor und Critic trainieren
            new_distribution = actor.get_distribution(observations)
            new_log_probs = new_distribution.log_prob(actions)

            prob_ratio = torch.exp(new_log_probs - log_probs)
            surrogate_1 = prob_ratio * advantages
            clipped_ratio = torch.clip(prob_ratio, 1 - epsilon, 1 + epsilon)
            surrogate_2 = clipped_ratio * advantages

            clipped_objective = torch.mean(torch.minimum(surrogate_1, surrogate_2))

            # PyTorch minimiert standardmäßig den loss, aber PPO ist ein Maximierungsproblem
            policy_loss = -clipped_objective

            new_values = critic(observations)
            value_loss = torch.mean(torch.pow(new_values - (advantages + values), 2))

            entropy = new_distribution.entropy()

            entropy_bonus = entropy.mean()

            total_loss = policy_loss + value_coef * value_loss - entropy_coef * entropy_bonus
            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)

            optimizer.step()
            

    if log:
        print(observations, actions, log_probs, rewards, values, truncateds, terminateds)


train(2, 128, 4, 42)

env.close()