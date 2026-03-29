import torch
import torch.nn as nn
from torch.distributions import Normal
import numpy as np
import os

# Detect hardware acceleration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class PPOMemoryBench:
    def __init__(self):
        self.states = []
        self.actions = []     # Raw unstretched intent
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []

    def clear(self):
        del self.states[:]
        del self.actions[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]

class ActorCriticBench(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCriticBench, self).__init__()
        self.current_log_std_max = 0.0
        self.LOG_STD_MIN = -2.0
        self.action_dim = action_dim

        # Actor: Shared layers
        self.actor_base = nn.Sequential(
            nn.Linear(state_dim, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU()
        )

        # Mean of the latent intent (z)
        self.actor_mean = nn.Linear(128, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

        # Critic: Estimating Value
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )

    def act(self, state):
        """Generates raw intent without Tanh squashing."""
        base_output = self.actor_base(state)
        mean = self.actor_mean(base_output)

        # Standard deviation with clamping for stability
        std = torch.exp(torch.clamp(
            self.log_std, self.LOG_STD_MIN, self.current_log_std_max))
        dist = Normal(mean, std)

        # Sample raw intent (z)
        z = dist.sample()

        # Log-probability for a standard Normal distribution
        log_prob = dist.log_prob(z).sum(dim=-1)

        return z.detach(), log_prob.detach()

    def evaluate(self, state, z_sampled):
        """Evaluates raw latents directly."""
        base_output = self.actor_base(state)
        mean = self.actor_mean(base_output)

        std = torch.exp(torch.clamp(
            self.log_std, self.LOG_STD_MIN, self.current_log_std_max))
        dist = Normal(mean, std)

        # Log-probability and entropy of the Gaussian
        log_probs = dist.log_prob(z_sampled).sum(dim=-1)
        dist_entropy = dist.entropy().sum(dim=-1)
        state_values = self.critic(state)

        return log_probs, state_values, dist_entropy

class PPO_Agent_Bench:
    def __init__(self, state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, entropy_coeff, latent_dim=12):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.entropy_coeff = entropy_coeff
        self.state_dim = state_dim
        self.action_dim = action_dim

        # Initialize Primary Policy
        self.policy = ActorCriticBench(state_dim, action_dim).to(device)

        self.optimizer = torch.optim.Adam([
            {'params': self.policy.actor_base.parameters(), 'lr': lr_actor},
            {'params': self.policy.actor_mean.parameters(), 'lr': lr_actor},
            {'params': [self.policy.log_std], 'lr': lr_actor},
            {'params': self.policy.critic.parameters(), 'lr': lr_critic}
        ])

        self.policy_old = ActorCriticBench(state_dim, action_dim).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.valueLoss = nn.SmoothL1Loss()

    def select_action(self, state):
        """Standard PPO action selection without feasibility mappings."""
        with torch.no_grad():
            state_t = torch.FloatTensor(state).to(device)
            # A. Agent picks 'raw intent'
            raw_action, log_prob = self.policy_old.act(state_t)

            # Squashing to matching physical action space [-1, 1] requirement
            # In benchmark, raw intent squashed IS the direct physical action
            action_squashed = torch.tanh(raw_action)

        return action_squashed.cpu().numpy().flatten(), raw_action.cpu().numpy(), log_prob.cpu().numpy()

    def learn(self, memory):
        """Standard PPO learning, purely across the sampled actions space."""
        # Build discounted returns (raw, no running-stat scaling)
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(memory.rewards), reversed(memory.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)

        # Raw returns are used as the value target
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32).to(device)

        # Bulk numpy → GPU
        old_states = torch.tensor(
            np.array(memory.states), dtype=torch.float32).to(device)
        old_raw_actions = torch.tensor(
            np.array(memory.actions), dtype=torch.float32).to(device)
        old_logprobs = torch.tensor(
            np.array(memory.logprobs), dtype=torch.float32).squeeze().to(device)

        with torch.no_grad():
            state_values_old = self.policy.critic(old_states).squeeze()
            advantages = rewards_tensor - state_values_old
            advantages = (advantages - advantages.mean()) / \
                (advantages.std() + 1e-8)

        for _ in range(self.K_epochs):
            logprobs, state_values, dist_entropy = self.policy.evaluate(
                old_states, old_raw_actions)

            # Standard PPO Loss Components
            ratios = torch.exp(logprobs - old_logprobs.detach())
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip,
                                1 + self.eps_clip) * advantages

            # Total Loss — clean baseline PPO: policy gradient + value fitting + entropy 
            loss = -torch.min(surr1, surr2) + \
                0.5 * self.valueLoss(torch.squeeze(state_values), rewards_tensor) - \
                self.entropy_coeff * dist_entropy

            self.optimizer.zero_grad()
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())
