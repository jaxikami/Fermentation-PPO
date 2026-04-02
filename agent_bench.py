import torch
import torch.nn as nn
from torch.distributions import Normal
import numpy as np
import os

# Detect hardware acceleration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PPOMemoryBench:
    """
    Rollout buffer storing transitions for a single PPO update cycle.
    No flow_gate_penalties are tracked since there is no action projection in the baseline.
    """

    def __init__(self):
        self.states = []
        # Raw Gaussian samples (pre-tanh), stored for log-prob recomputation
        self.actions = []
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
    """
    Standard Actor-Critic network for baseline PPO.
    Unlike the SP-RL variant, there is no latent intent separation or
    action projection network — the actor outputs physical actions directly.
    """

    def __init__(self, state_dim, action_dim):
        super(ActorCriticBench, self).__init__()
        self.current_log_std_max = 0.0
        self.LOG_STD_MIN = -2.0
        self.action_dim = action_dim

        # Actor: Shared deep feature extraction layers bridging state dimensions
        self.actor_base = nn.Sequential(
            nn.Linear(state_dim, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU()
        )

        # Mean head: maps shared features directly to a physical executable action mean (no latent layer)
        self.actor_mean = nn.Linear(128, action_dim)
        # Trainable variance exploring policy gradients
        self.log_std = nn.Parameter(torch.zeros(action_dim))

        # Critic: Estimates the state value function V(s)
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )

    def act(self, state):
        """
        Samples a raw Gaussian action (pre-tanh) for rollout collection.
        The raw sample is stored in memory and squashed to [-1, 1] externally
        via tanh before being passed to the environment.
        """
        base_output = self.actor_base(state)
        mean = self.actor_mean(base_output)

        # Standard deviation clamped to prevent distribution collapse or explosion
        std = torch.exp(torch.clamp(
            self.log_std, self.LOG_STD_MIN, self.current_log_std_max))
        dist = Normal(mean, std)

        # Sample raw action (z) from the Gaussian
        z = dist.sample()

        # Log-probability of the sampled action under current policy
        log_prob = dist.log_prob(z).sum(dim=-1)

        return z.detach(), log_prob.detach()

    def evaluate(self, state, z_sampled):
        """
        Re-evaluates stored raw actions under the current (updated) policy.
        Used during the PPO gradient update step.
        """
        base_output = self.actor_base(state)
        mean = self.actor_mean(base_output)

        std = torch.exp(torch.clamp(
            self.log_std, self.LOG_STD_MIN, self.current_log_std_max))
        dist = Normal(mean, std)

        # Log-probability, entropy, and critic value for the PPO loss
        log_probs = dist.log_prob(z_sampled).sum(dim=-1)
        dist_entropy = dist.entropy().sum(dim=-1)
        state_values = self.critic(state)

        return log_probs, state_values, dist_entropy


class PPO_Agent_Bench:
    """
    Standard PPO agent acting as a baseline comparator with no Safe RL components.

    Differences vs. the main PPO_Agent:
      - No ActionProjectionNetwork (SP-RL): actions are mapped directly via tanh.
      - No mapping_penalty in the loss: gradient is purely PPO (policy + value + entropy).
      - No flow_gate_penalty tracking: no latent intent vs. enforcement divergence metric.
    """

    def __init__(self, state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, entropy_coeff, latent_dim=12):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.entropy_coeff = entropy_coeff
        self.state_dim = state_dim
        self.action_dim = action_dim

        # 1. Initialize the primary policy network
        self.policy = ActorCriticBench(state_dim, action_dim).to(device)

        self.optimizer = torch.optim.Adam([
            {'params': self.policy.actor_base.parameters(), 'lr': lr_actor},
            {'params': self.policy.actor_mean.parameters(), 'lr': lr_actor},
            {'params': [self.policy.log_std], 'lr': lr_actor},
            {'params': self.policy.critic.parameters(), 'lr': lr_critic}
        ])

        # 2. Frozen copy of the policy used for importance sampling ratios
        self.policy_old = ActorCriticBench(state_dim, action_dim).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.valueLoss = nn.SmoothL1Loss()

    def select_action(self, state):
        """
        Selects a physical action directly from the Gaussian policy.
        No feasibility filter or action projection is applied — the tanh-squashed
        raw sample IS the action submitted to the environment.
        """
        with torch.no_grad():
            state_t = torch.FloatTensor(state).to(device)
            # A. Sample raw Gaussian intent from the frozen policy
            raw_action, log_prob = self.policy_old.act(state_t)

            # B. Squash to [-1, 1] — this is the final physical action
            #    (no secondary projection network, unlike the SP-RL variant)
            action_squashed = torch.tanh(raw_action).clone()
            
            # 1. Topological Masking
            # Ensure the abstract time multiplier (Index 0 of every reactor) is identically masked
            action_squashed[:, 0] = 0.0

        return action_squashed.cpu().numpy(), raw_action.cpu().numpy(), log_prob.cpu().numpy()

    def learn(self, memory, batch_size=64, lam=0.95):
        """
        Standard PPO gradient update over the collected rollout buffer 
        using GAE and Mini-Batches.
        """
        old_states = torch.tensor(
            np.array(memory.states), dtype=torch.float32).to(device)
        old_raw_actions = torch.tensor(
            np.array(memory.actions), dtype=torch.float32).to(device)
        old_logprobs = torch.tensor(
            np.array(memory.logprobs), dtype=torch.float32).squeeze().to(device)
        rewards = memory.rewards
        is_terminals = memory.is_terminals

        # --- FIX 1: Generalized Advantage Estimation (GAE) OVER PAIRED THREADS ---
        with torch.no_grad():
            values = self.policy.critic(old_states).squeeze(-1).cpu().numpy()

            values_padded = np.vstack([values, np.zeros((1, values.shape[1]))])
            rewards_arr = np.array(rewards, dtype=np.float32)

            advantages = np.zeros_like(rewards_arr, dtype=np.float32)
            gae = np.zeros(values.shape[1], dtype=np.float32)

            for t in reversed(range(len(rewards))):
                mask = 1.0 - is_terminals[t]
                delta = rewards_arr[t] + self.gamma * values_padded[t + 1] * mask - values_padded[t]
                gae = delta + self.gamma * lam * mask * gae
                advantages[t] = gae

            returns = advantages + values

            b_advs = torch.tensor(advantages.reshape(-1)).to(device)
            b_returns = torch.tensor(returns.reshape(-1)).to(device)

            b_advs = (b_advs - b_advs.mean()) / (b_advs.std() + 1e-8)

            old_states_flat = old_states.view(-1, old_states.size(-1))
            old_raw_actions_flat = old_raw_actions.view(-1, old_raw_actions.size(-1))
            old_logprobs_flat = old_logprobs.view(-1)

        dataset_size = len(old_states_flat)
        indices = np.arange(dataset_size)

        for _ in range(self.K_epochs):
            np.random.shuffle(indices)

            for start in range(0, dataset_size, batch_size):
                end = start + batch_size
                batch_idx = indices[start:end]

                b_states = old_states_flat[batch_idx]
                b_raw_actions = old_raw_actions_flat[batch_idx]
                b_logprobs = old_logprobs_flat[batch_idx]
                b_adv_minibatch = b_advs[batch_idx]
                b_ret_minibatch = b_returns[batch_idx]

                # 1. Re-evaluate stores
                logprobs, state_values, dist_entropy = self.policy.evaluate(
                    b_states, b_raw_actions)

                # 2. PPO clipped surrogate objective
                ratios = torch.exp(logprobs - b_logprobs.detach())
                surr1 = ratios * b_adv_minibatch
                surr2 = torch.clamp(ratios, 1 - self.eps_clip,
                                    1 + self.eps_clip) * b_adv_minibatch

                # 3. Total Loss — clean baseline PPO: policy gradient + value fitting + entropy
                loss = -torch.min(surr1, surr2) + \
                    0.5 * self.valueLoss(torch.squeeze(state_values), b_ret_minibatch) - \
                    self.entropy_coeff * dist_entropy

                self.optimizer.zero_grad()
                loss.mean().backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())
