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
        episode_reward = 0
        episode_length = 0

        # Rollout sammeln
        for timestep in range(n_timesteps):
            global_step += 1

            with torch.no_grad():
                distribution = actor.get_distribution(observation)
                action = distribution.sample()
                log_prob = distribution.log_prob(action)
                value = critic(observation)

            next_observation, reward, terminated, truncated, _ = env.step(action.item())
            episode_reward += reward
            episode_length += 1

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
                print(
                    f"Step: {global_step} | "
                    f"Reward: {episode_reward:.2f} | "
                    f"Length: {episode_length}"
                )

                episode_reward = 0
                episode_length = 0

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

train(
    n_iterations=1000,
    n_timesteps=1024,
    num_epochs=4,
    rnd_seed=42,
    gamma=0.99,
    Lambda=0.95,
    epsilon=0.2,
    value_coef=0.5,
    entropy_coef=0.01,
    learning_rate=2.5e-4,
    max_grad_norm=0.5
)

# Letzten Auswertungen vom 1. Run
# Step: 1007752 | Reward: -178.08 | Length: 136
# returns tensor([ -6.7746, -10.6809, -10.5997,  ..., -10.1393,  -9.4464, -11.1017])
# Step: 1008752 | Reward: -5.43 | Length: 112
# Step: 1009631 | Reward: -120.50 | Length: 879
# returns tensor([-16.5403, -15.2862, -14.5128,  ...,   6.3232,   5.0919,   6.5092])
# Step: 1010612 | Reward: -240.37 | Length: 948
# returns tensor([ 7.1051,  7.0354,  6.9098,  ..., 10.6114, 10.1931,  8.8270])
# Step: 1011521 | Reward: 115.33 | Length: 833
# returns tensor([ 7.9656,  8.7488, 10.3021,  ...,  3.1520,  1.2655, -0.5409])
# Step: 1012396 | Reward: 64.84 | Length: 684
# returns tensor([-0.3255,  2.0848, -0.3292,  ..., -4.0195, -6.7546, -5.4916])
# Step: 1013359 | Reward: 63.50 | Length: 623
# returns tensor([-3.3565, -2.1417, -0.3014,  ..., -1.6293,  0.4752, -1.3696])
# Step: 1013787 | Reward: -105.97 | Length: 27
# returns tensor([-24.8763, -29.0258, -32.7106,  ...,  -0.5179,   0.0654,  -0.5139])
# Step: 1014787 | Reward: 0.28 | Length: 3
# Step: 1015787 | Reward: 39.53 | Length: 1000
# returns tensor([ 0.1036,  0.0849, -0.2988,  ...,  6.2625,  7.2240,  6.7213])
# Step: 1016787 | Reward: 52.76 | Length: 979
# returns tensor([ 7.4934,  8.7919, 10.4456,  ..., 11.0045, 10.0976, 11.6621])
# Step: 1017664 | Reward: 97.39 | Length: 832
# returns tensor([ 8.6516, 11.1679,  9.5807,  ...,  9.6690,  5.6623,  2.4778])
# Step: 1018664 | Reward: 14.62 | Length: 808
# returns tensor([-1.9273,  0.2111,  2.3367,  ..., -0.8247,  1.5218,  0.3321])
# Step: 1019664 | Reward: -17.27 | Length: 784
# returns tensor([ 3.0407,  4.7421,  7.7178,  ...,  3.1060, -0.0837,  2.3747])
# Step: 1020486 | Reward: 88.50 | Length: 582
# returns tensor([ 5.0304,  7.7177,  8.0104,  ..., -4.3608, -1.9313, -2.6668])
# Step: 1021310 | Reward: 96.76 | Length: 382
# returns tensor([ -3.0794,  -4.8192,  -3.4825,  ..., -10.8007, -11.4961, -12.9333])
# Step: 1022310 | Reward: -11.17 | Length: 358
# returns tensor([-12.9331, -14.3184, -15.2575,  ..., -13.2561, -12.5192, -10.3518])
# Step: 1023155 | Reward: 98.86 | Length: 179
# Step: 1023953 | Reward: 108.14 | Length: 798
# returns tensor([-13.3196, -13.4017, -13.8497,  ...,  10.3709,   7.4181,   8.0318])

env.close()