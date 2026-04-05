import torch
import torch.nn as nn
from torch.distributions import Normal
import numpy as np
import os

# Detect hardware acceleration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- FEASIBILITY POLICY ARCHITECTURE (MUST MATCH PRETRAIN_LOOP.PY) ---


class ActionProjectionNetwork(nn.Module):
    """
    A Neural Network that acts as a deterministic safety mapping layer (Safe RL).
    Instead of forcing the RL agent to discover hard physical constraints through trial and error
    (which can be disastrous in high-stakes bioreactors), this network intercepts 
    an unsafe 'intent' action, fuses it with the current physical state, and mathematically 
    projects it back to the nearest safe operational boundary.
    """

    def __init__(self, state_dim, action_dim, n_reactors=3, latent_dim=256):
        super(ActionProjectionNetwork, self).__init__()
        self.n_reactors = n_reactors
        self.action_dim = action_dim

        # Fusion layer: The agent's raw requested nominal action and the Environment's current physical state
        # Process ALL reactors concurrently.
        self.input_layer = nn.Linear((state_dim + action_dim) * n_reactors, latent_dim)

        # Residual Block: We utilize a skip-connection mapping. This allows the network to easily
        # learn the "Identity" mapping (where safe actions remain completely untouched) by
        # pushing the residual weights near zero, preserving uncorrupted gradients.
        self.res_block1 = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ELU(),  # ELU handles negative continuous values smoother than strict ReLU
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim)
        )

        self.res_block2 = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ELU(),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim)
        )

        # Output boundary correction delta map
        self.final_layer = nn.Linear(latent_dim, action_dim * n_reactors)

        # Explicitly initialize the final layer weights incredibly close to 0 so the network
        # intrinsically begins its lifetime defaulting to an Identity mapping before learning limits.
        nn.init.uniform_(self.final_layer.weight, -1e-2, 1e-2)
        nn.init.constant_(self.final_layer.bias, 0)
        self.elu = nn.ELU()

    def forward(self, state_norm, nom_act_norm):
        batch_size = state_norm.size(0)
        s_flat = state_norm.view(batch_size, -1)
        a_flat = nom_act_norm.view(batch_size, -1)

        x_in = torch.cat([s_flat, a_flat], dim=1)
        x_proj = self.elu(self.input_layer(x_in))

        x_res1 = self.res_block1(x_proj)
        x_combined = self.elu(x_res1 + x_proj)

        x_res2 = self.res_block2(x_combined)
        x_combined = self.elu(x_res2 + x_combined)

        delta_flat = self.final_layer(x_combined)

        # 1. Topological Masking
        # Ensure the abstract time multiplier (Index 0 of every reactor) is never mathematically altered.
        delta = delta_flat.view(batch_size, self.n_reactors, self.action_dim)
        delta_masked = delta.clone()
        delta_masked[:, :, 0] = 0.0

        u_nn = nom_act_norm - delta_masked

        return torch.clamp(u_nn, min=-1.0, max=1.0)


class PPOMemory:
    def __init__(self):
        self.states = []
        self.actions = []     # Now stores Latent 'z' instead of physical 'a'
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []
        self.flow_gate_penalties = []  # NEW: Tracks the SE-RL penalty from the environment

    def clear(self):
        del self.states[:]
        del self.actions[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]
        del self.flow_gate_penalties[:]


class ActorCritic(nn.Module):
    """
    Continuous Multi-Agent Actor-Critic network architecture.
    Unlike standard PPO actors that output an executable action directly, this SP-RL 
    (Safely Projected RL) variant outputs a raw, unconstrained Latent Intent (z). 
    This abstract intent is passed to the Projection network downstream.
    """

    def __init__(self, state_dim, action_dim, latent_dim):
        super(ActorCritic, self).__init__()
        self.current_log_std_max = 0.0
        self.LOG_STD_MIN = -2.0
        self.latent_dim = latent_dim

        # Actor: Shared layers extracting generalized kinematic state features
        self.actor_base = nn.Sequential(
            nn.Linear(state_dim, 1024), nn.ReLU(),
            nn.Linear(1024, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU()
        )

        # Generates the Mean (Mu) of the unconstrained Gaussian latent intent space
        self.actor_latent_mean = nn.Linear(256, latent_dim)
        # Trainable log standard deviation defining exploratory noise boundaries (sigma)
        self.log_std = nn.Parameter(torch.zeros(latent_dim))

        # Critic: Estimating Value
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 1024), nn.ReLU(),
            nn.Linear(1024, 512), nn.ReLU(),
            nn.Linear(512, 1)
        )

    def act(self, state):
        """Generates raw latent intent without Tanh squashing."""
        base_output = self.actor_base(state)
        mean = self.actor_latent_mean(base_output)

        # Standard deviation with clamping for stability
        std = torch.exp(torch.clamp(
            self.log_std, self.LOG_STD_MIN, self.current_log_std_max))
        dist = Normal(mean, std)

        # Sample raw intent (z). 8 and 10 are now distinct.
        z = dist.sample()

        # Log-probability for a standard Normal distribution
        log_prob = dist.log_prob(z).sum(dim=-1)

        return z.detach(), log_prob.detach()

    def evaluate(self, state, z_sampled):
        """Evaluates raw latents directly."""
        base_output = self.actor_base(state)
        mean = self.actor_latent_mean(base_output)

        std = torch.exp(torch.clamp(
            self.log_std, self.LOG_STD_MIN, self.current_log_std_max))
        dist = Normal(mean, std)

        # Log-probability and entropy of the Gaussian
        log_probs = dist.log_prob(z_sampled).sum(dim=-1)
        dist_entropy = dist.entropy().sum(dim=-1)
        state_values = self.critic(state)

        return log_probs, state_values, dist_entropy


class PPO_Agent:
    """
    Advanced Proximal Policy Optimization (PPO) agent fused with Action Projection.
    Manages identical memory rollout collection, GAE advantage updates, and orchestrates 
    surrogate clipping, whilst uniquely mapping latent intents into safe real-world flows.
    """

    def __init__(self, state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, entropy_coeff, latent_dim=12, use_safeguard=True):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.entropy_coeff = entropy_coeff
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.use_safeguard = use_safeguard

        # 1. Initialize Primary Policy (Predicts Z)
        self.policy = ActorCritic(state_dim, action_dim, latent_dim).to(device)

        self.optimizer = torch.optim.Adam([
            {'params': self.policy.actor_base.parameters(), 'lr': lr_actor},
            {'params': self.policy.actor_latent_mean.parameters(), 'lr': lr_actor},
            {'params': [self.policy.log_std], 'lr': lr_actor},
            {'params': self.policy.critic.parameters(), 'lr': lr_critic}
        ])

        self.policy_old = ActorCritic(
            state_dim, action_dim, latent_dim).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        # 2. Load the Pretrained 'Smart Steering Wheel' (Maps unsafe_action -> Safe Action)
        self.feasibility_net = None
        if self.use_safeguard:
            self.feasibility_net = ActionProjectionNetwork(
                state_dim, action_dim).to(device)

            if os.path.exists(os.path.join("policy", "action_projection_network.pth")):
                self.feasibility_net.load_state_dict(torch.load(
                    os.path.join("policy", "action_projection_network.pth"), map_location=device, weights_only=True))
                self.feasibility_net.eval()
                print("Successfully loaded Action Projection Network.")
            else:
                print(
                    "WARNING: action_projection_network.pth not found in policy folder. Actions will be unmapped.")

        self.valueLoss = nn.SmoothL1Loss()

    def select_action(self, state):
        """Selects an unsafe action proposition, then maps it to a physical safe action."""
        with torch.no_grad():
            state_t = torch.FloatTensor(state).to(device)
            # A. Agent picks 'unsafe intent' (previously latent z)
            unsafe_action, log_prob = self.policy_old.act(state_t)

            # Squashing to match safety filter [-1, 1] requirement
            unsafe_action_squashed = torch.tanh(unsafe_action)

            # B. Feasibility Policy maps unsafe intent to physical safety via delta
            if self.use_safeguard and self.feasibility_net is not None:
                state_batch = state_t.unsqueeze(0)
                unsafe_batch = unsafe_action_squashed.unsqueeze(0)
                final_action_batch = self.feasibility_net(state_batch, unsafe_batch)
                final_action = final_action_batch.squeeze(0)
            else:
                final_action = unsafe_action_squashed.clone()
                # 1. Topological Masking
                # Ensure the abstract time multiplier (Index 0 of every reactor) is identically masked
                final_action[:, 0] = 0.0

        return final_action.cpu().numpy(), unsafe_action.cpu().numpy(), log_prob.cpu().numpy()

    def learn(self, memory, batch_size=1024, lam=0.95):
        """Standard PPO learning, but optimized over the Latent Space."""
        old_states = torch.tensor(
            np.array(memory.states), dtype=torch.float32).to(device)
        old_latents = torch.tensor(
            np.array(memory.actions), dtype=torch.float32).to(device)
        old_logprobs = torch.tensor(
            np.array(memory.logprobs), dtype=torch.float32).squeeze().to(device)
        rewards = memory.rewards
        is_terminals = memory.is_terminals

        # --- FIX 1: Generalized Advantage Estimation (GAE) OVER PAIRED THREADS ---
        with torch.no_grad():
            # values shape: (T, n_reactors)
            values = self.policy.critic(old_states).squeeze(-1).cpu().numpy()

            # To handle next-state bootstrap for the very last step, we append a 0
            # Ideally we query the network for the absolute final state, but for episode rollouts
            # where the terminal state is fully done, value is 0.
            values_padded = np.vstack([values, np.zeros((1, values.shape[1]))])
            rewards_arr = np.array(
                rewards, dtype=np.float32)  # (T, n_reactors)

            advantages = np.zeros_like(rewards_arr, dtype=np.float32)
            gae = np.zeros(values.shape[1], dtype=np.float32)

            for t in reversed(range(len(rewards))):
                mask = 1.0 - is_terminals[t]
                delta = rewards_arr[t] + self.gamma * \
                    values_padded[t + 1] * mask - values_padded[t]
                gae = delta + self.gamma * lam * mask * gae
                advantages[t] = gae

            returns = advantages + values

            # Keep the structured shapes [T, n_reactors] unflattened for Synchronized Minibatches
            b_advs = torch.tensor(advantages).to(device)
            b_returns = torch.tensor(returns).to(device)

            # Normalize batch advantages globally
            b_advs = (b_advs - b_advs.mean()) / (b_advs.std() + 1e-8)

        dataset_size = len(old_states)
        indices = np.arange(dataset_size)

        for _ in range(self.K_epochs):
            # Shuffle indices for decorrelated Mini-Batches
            np.random.shuffle(indices)

            for start in range(0, dataset_size, batch_size):
                end = start + batch_size
                batch_idx = indices[start:end]

                b_states = old_states[batch_idx]
                b_latents = old_latents[batch_idx]
                b_logprobs = old_logprobs[batch_idx]
                b_adv_minibatch = b_advs[batch_idx]
                b_ret_minibatch = b_returns[batch_idx]

                # 1. Evaluate the stored LATENTS (Network transparently broadcasts the batch of tensors)
                logprobs, state_values, dist_entropy = self.policy.evaluate(
                    b_states, b_latents)

                # --- ADDING MAPPING PENALTY ---
                unsafe_action_squashed = torch.tanh(b_latents)
                if self.use_safeguard and self.feasibility_net is not None:
                    safe_action = self.feasibility_net(
                        b_states, unsafe_action_squashed)
                    mapping_penalty = self.valueLoss(
                        unsafe_action_squashed, safe_action.detach())
                else:
                    mapping_penalty = 0.0

                # 2. Standard PPO Loss Components
                ratios = torch.exp(logprobs - b_logprobs.detach())
                surr1 = ratios * b_adv_minibatch
                surr2 = torch.clamp(ratios, 1 - self.eps_clip,
                                    1 + self.eps_clip) * b_adv_minibatch

                # 3. Total Loss — clean PPO: policy gradient + value fitting + entropy + mapping penalty
                # Reduced across all dimensions appropriately
                loss = -torch.min(surr1, surr2).mean() + \
                    0.5 * self.valueLoss(torch.squeeze(state_values), b_ret_minibatch) - \
                    self.entropy_coeff * dist_entropy.mean() + \
                    2.0 * mapping_penalty  # Coefficient to strictly enforce mapping clarity

                self.optimizer.zero_grad()
                loss.mean().backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())
