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
    A Neural Network that projects unsafe actions back into the safe operational region
    for the multi-reactor FermentationEnv.
    """

    def __init__(self, state_dim, action_dim, latent_dim=256):
        super(ActionProjectionNetwork, self).__init__()

        self.input_layer = nn.Linear(state_dim + action_dim, latent_dim)

        self.res_block1 = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ELU(),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim)
        )

        self.final_layer = nn.Linear(latent_dim, action_dim)

        nn.init.uniform_(self.final_layer.weight, -1e-2, 1e-2)
        nn.init.constant_(self.final_layer.bias, 0)
        self.elu = nn.ELU()

    def forward(self, state_norm, nom_act_norm):
        x_in = torch.cat([state_norm, nom_act_norm], dim=1)
        x_proj = self.elu(self.input_layer(x_in))

        x_res = self.res_block1(x_proj)
        x_combined = self.elu(x_res + x_proj)

        delta = self.final_layer(x_combined)
        u_nn = nom_act_norm - delta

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
    def __init__(self, state_dim, action_dim, latent_dim):
        super(ActorCritic, self).__init__()
        self.current_log_std_max = 0.0
        self.LOG_STD_MIN = -2.0
        self.latent_dim = latent_dim

        # Actor: Shared layers
        self.actor_base = nn.Sequential(
            nn.Linear(state_dim, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU()
        )

        # Mean of the latent intent (z)
        self.actor_latent_mean = nn.Linear(128, latent_dim)
        self.log_std = nn.Parameter(torch.zeros(latent_dim))

        # Critic: Estimating Value
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 1)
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

        return log_probs, state_values, dist_entropy, dist


class PPO_Agent:
    def __init__(self, state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, entropy_coeff, latent_dim=12):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.entropy_coeff = entropy_coeff
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim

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
        self.feasibility_net = ActionProjectionNetwork(
            state_dim, action_dim).to(device)

        if os.path.exists("action_projection_network.pth"):
            self.feasibility_net.load_state_dict(torch.load(
                "action_projection_network.pth", map_location=device, weights_only=True))
            self.feasibility_net.eval()
            print("Successfully loaded Action Projection Network.")
        else:
            print(
                "WARNING: action_projection_network.pth not found. Actions will be unmapped.")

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
            safe_action = self.feasibility_net(
                state_t.unsqueeze(0), unsafe_action_squashed.unsqueeze(0))

        return safe_action.cpu().numpy().flatten(), unsafe_action.cpu().numpy(), log_prob.cpu().numpy()

    def learn(self, memory):
        """Standard PPO learning, but optimized over the Latent Space."""
        # --- FIX 1: Per-batch advantage normalization ---
        # Build discounted returns (raw, no running-stat scaling)
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(memory.rewards), reversed(memory.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)

        # Raw returns are used as the value target — no cumulative variance shrinkage
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32).to(device)

        # Bulk numpy → GPU in one shot (much faster than stacking individual tensors)
        old_states = torch.tensor(
            np.array(memory.states), dtype=torch.float32).to(device)
        old_latents = torch.tensor(
            np.array(memory.actions), dtype=torch.float32).to(device)
        old_logprobs = torch.tensor(
            np.array(memory.logprobs), dtype=torch.float32).squeeze().to(device)

        # SE-RL awareness penalties (plain python floats → one tensor)
        old_flow_gate_penalties = torch.tensor(
            memory.flow_gate_penalties, dtype=torch.float32).to(device)

        with torch.no_grad():
            state_values_old = self.policy.critic(old_states).squeeze()
            # Advantages = return - baseline, then z-scored across this batch only
            advantages = rewards_tensor - state_values_old
            advantages = (advantages - advantages.mean()) / \
                (advantages.std() + 1e-8)

        # serl_penalty is a fixed diagnostic scalar — no gradient needed
        serl_penalty = torch.mean(old_flow_gate_penalties)

        for _ in range(self.K_epochs):
            # 1. Evaluate the stored LATENTS — also get the live distribution
            logprobs, state_values, dist_entropy, dist = self.policy.evaluate(
                old_states, old_latents)

            # 2. Standard PPO Loss Components
            ratios = torch.exp(logprobs - old_logprobs.detach())
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip,
                                1 + self.eps_clip) * advantages

            # 3. Gradient-flowing Mapping Penalty (anti-aliasing)
            # rsample() uses the reparameterization trick: gradients flow back
            # through z_fresh to the actor's mean and log_std parameters.
            # The actor learns to propose actions the feasibility net barely needs
            # to correct, directly shrinking the aliasing region over training.
            z_fresh = dist.rsample()                          # differentiable sample
            tanh_fresh = torch.tanh(z_fresh)
            with torch.no_grad():
                safe_fresh = self.feasibility_net(
                    old_states, tanh_fresh)  # frozen
            mapping_penalty = torch.mean((tanh_fresh - safe_fresh) ** 2)

            # 4. Total Loss
            loss = -torch.min(surr1, surr2) + \
                0.5 * self.valueLoss(torch.squeeze(state_values), rewards_tensor) - \
                self.entropy_coeff * dist_entropy + \
                0.05 * mapping_penalty + \
                0.005 * serl_penalty

            self.optimizer.zero_grad()
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())

