"""Benchmark PPO agent for multi-reactor fermentation control.

This module implements the non-safe baseline used for comparison against the
safe recurrent PPO agent. It uses a feedforward Actor-Critic model with no
recurrent memory, no action projection, and no safety masking.

The baseline sees the same information as the safe agent, through fixed
rather than learned mechanisms: the last HISTORY_LEN observations stacked
(in place of the GRU) and the mean of the other reactors' stacked
observations (in place of cross-reactor attention).

Pipeline overview::

    frame stack + reactor mean pool -> Actor (MLP policy) -> tanh squash -> environment

Key components:
    PPOMemory: Rollout buffer for trajectory storage.
    ActorCritic: Feedforward shared encoder with separate actor/critic heads.
    PPO_Agent: Flat PPO update loop over T*B samples (no TBPTT), trained
        on the environment's static penalties.
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
from collections import deque

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

# Apply backend fixes for AMD ROCm/HIP on Windows to prevent C++ compiler failure
torch.backends.cudnn.enabled = False
if hasattr(torch.backends, 'miopen'):
    torch.backends.miopen.enabled = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Observations stacked per input: fixed-window memory in place of the GRU.
HISTORY_LEN = 4
# Encoder width.  584 brings the baseline to the safe agent's trainable
# parameter count (~968k), so the comparison is not one of network capacity.
HIDDEN_DIM = 584
# Encoder depth: one input layer plus two, mirroring the safe agent's input
# embedding followed by its two GRU layers.
N_LAYERS = 3
# Actor/critic head width, as in the safe agent.
HEAD_HIDDEN = 128


class PPOMemory:
    """Rollout buffer for benchmark PPO training.

    Stores one rollout segment before learn() consumes it.

    Attributes:
        states: Observed states for each step.
        actions: Latent actions z from the actor (pre-tanh).
        safe_actions: Tanh-squashed actions sent to environment.
        logprobs: Action log-probabilities under policy_old.
        rewards: Reward arrays for each step.
        is_terminals: Terminal flags for each step.
    """

    def __init__(self):
        """Initialise an empty rollout buffer."""
        self.states = []
        self.actions = []       # Latent 'z' from the actor (pre-tanh)
        self.safe_actions = []  # Tanh-squashed action actually sent to env
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []

    def clear(self):
        """Clear all stored rollout data in-place."""
        del self.states[:]
        del self.actions[:]
        del self.safe_actions[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]


class ActorCritic(nn.Module):
    """Simple feedforward Actor-Critic for the benchmark PPO agent.

    Simple feedforward Actor-Critic for the benchmark PPO agent.

    No recurrent state, no skip connection — a plain MLP shared encoder with
    separate actor and critic heads.  Used as the baseline to compare against
    the safe (recurrent) PPO agent, sized to the same parameter count.

    Architecture::

      encoder           [Linear → LayerNorm → ELU] x N_LAYERS,
                        state_dim → HIDDEN_DIM → ... → HIDDEN_DIM
      actor_latent_mean MLP: HIDDEN_DIM → HEAD_HIDDEN → latent_dim
      log_std           nn.Parameter
      critic            MLP: HIDDEN_DIM → HEAD_HIDDEN → 1

    Attributes:
        current_log_std_max: Upper clamp for log standard deviation.
        LOG_STD_MIN: Lower clamp for log standard deviation.
        latent_dim: Width of latent action space.
        encoder: Shared feedforward feature extractor (N_LAYERS deep).
        actor_latent_mean: Actor mean head (two-layer MLP).
        log_std: Learnable global log standard deviation parameter.
        critic: Critic value head (two-layer MLP).
    """

    def __init__(self, state_dim, action_dim, latent_dim):
        """Initialise benchmark feedforward actor-critic.

        Args:
            state_dim: Input width per reactor (the stacked, pooled observation).
            action_dim: Physical action dimensions per reactor.
            latent_dim: Width of the latent Gaussian policy.
        """
        super(ActorCritic, self).__init__()
        self.current_log_std_max = 0.0
        self.LOG_STD_MIN = -2.0
        self.latent_dim = latent_dim

        layers = []
        in_dim = state_dim
        for _ in range(N_LAYERS):
            layers += [nn.Linear(in_dim, HIDDEN_DIM), nn.LayerNorm(HIDDEN_DIM), nn.ELU()]
            in_dim = HIDDEN_DIM
        self.encoder = nn.Sequential(*layers)

        self.actor_latent_mean = nn.Sequential(
            nn.Linear(HIDDEN_DIM, HEAD_HIDDEN), nn.LayerNorm(HEAD_HIDDEN), nn.ELU(),
            nn.Linear(HEAD_HIDDEN, latent_dim))
        self.log_std = nn.Parameter(torch.zeros(latent_dim))

        self.critic = nn.Sequential(
            nn.Linear(HIDDEN_DIM, HEAD_HIDDEN), nn.LayerNorm(HEAD_HIDDEN), nn.ELU(),
            nn.Linear(HEAD_HIDDEN, 1))

    def act(self, state):
        """Sample a latent intent for the current control step.

        Samples a latent intent for the current control step.

        Args:
            state: Tensor of shape [B, state_dim].

        Returns:
            A tuple of:
                - z: Tensor of shape [B, latent_dim], raw latent intent (pre-tanh).
                - log_prob: Tensor of shape [B], log pi(z | s).
        """
        feat = self.encoder(state)

        mean = self.actor_latent_mean(feat)
        std = torch.exp(torch.clamp(
            self.log_std, self.LOG_STD_MIN, self.current_log_std_max))

        dist = Normal(mean, std)
        z = dist.sample()
        log_prob = dist.log_prob(z).sum(dim=-1)

        return z.detach(), log_prob.detach()

    def evaluate(self, states, z_seq):
        """Evaluate a batch of transitions under the current policy.

        Evaluates a batch of transitions under the current policy.

        Args:
            states: Tensor of shape [N, state_dim], flattened T*B states.
            z_seq: Tensor of shape [N, latent_dim], corresponding latent actions.

        Returns:
            A tuple of:
                - log_probs: Tensor of shape [N].
                - state_values: Tensor of shape [N, 1].
                - dist_entropy: Tensor of shape [N].
        """
        feat = self.encoder(states)

        mean = self.actor_latent_mean(feat)
        std = torch.exp(torch.clamp(
            self.log_std, self.LOG_STD_MIN, self.current_log_std_max))

        dist = Normal(mean, std)
        log_probs = dist.log_prob(z_seq).sum(dim=-1)
        dist_entropy = dist.entropy().sum(dim=-1)
        state_values = self.critic(feat)

        return log_probs, state_values, dist_entropy


class PPO_Agent:
    """Standard feedforward Proximal Policy Optimization agent.

    Standard feedforward Proximal Policy Optimization agent.

    No recurrent state, no safety projection, no ActionProjectionNetwork.
    Used as the benchmark baseline to compare against the safe PPO agent.

    Attributes:
        gamma: Discount factor.
        eps_clip: PPO ratio clipping coefficient.
        K_epochs: Number of PPO epochs per learn() call.
        entropy_coeff: Entropy bonus coefficient.
        action_dim: Physical action dimensionality.
        latent_dim: Latent policy dimensionality.
        obs_dim: Network input width per reactor; also the width of the states
            select_action() returns for the rollout buffer.
        history: The last HISTORY_LEN raw observations of the current episode.
        policy: Current actor-critic network.
        optimizer: Optimizer over actor/critic parameter groups.
        policy_old: Rollout policy snapshot.
        valueLoss: Value-loss criterion.
    """

    def __init__(self, state_dim, action_dim, lr_actor, lr_critic, gamma,
                 K_epochs, eps_clip, entropy_coeff, latent_dim=12):
        """Initialise benchmark PPO agent.

        Args:
            state_dim: Observation dimensionality.
            action_dim: Number of physical action dimensions.
            lr_actor: Learning rate for shared encoder and actor parameters.
            lr_critic: Learning rate for critic parameters.
            gamma: Discount factor for future rewards.
            K_epochs: Number of PPO training epochs per update.
            eps_clip: Clipping range for PPO objective.
            entropy_coeff: Coefficient for entropy regularisation.
            latent_dim: Width of latent Gaussian policy space.
        """
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.entropy_coeff = entropy_coeff
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        # Own stacked history plus the other reactors' mean stacked history.
        self.obs_dim = 2 * HISTORY_LEN * state_dim
        self.history = deque(maxlen=HISTORY_LEN)

        self.policy = ActorCritic(self.obs_dim, action_dim, latent_dim).to(device)

        self.optimizer = torch.optim.Adam([
            # Index 0: shared encoder
            {'params': self.policy.encoder.parameters(), 'lr': lr_actor},
            # Index 1: actor mean head
            {'params': self.policy.actor_latent_mean.parameters(), 'lr': lr_actor},
            # Index 2: log_std
            {'params': [self.policy.log_std], 'lr': lr_actor},
            # Index 3: critic head — matches main.py param_groups[3] LR floor logic.
            {'params': self.policy.critic.parameters(), 'lr': lr_critic,
             'weight_decay': 1e-5}
        ])

        self.policy_old = ActorCritic(
            self.obs_dim, action_dim, latent_dim).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.valueLoss = nn.SmoothL1Loss()

    def reset(self):
        """Clear the observation history at the start of an episode."""
        self.history.clear()

    def _build_obs(self, state):
        """Push one observation into the history and build the network input.

        The first observation of an episode fills the whole window, so early
        steps see a constant history rather than zeros.

        Args:
            state: NumPy array of shape [n_reactors, state_dim].

        Returns:
            np.ndarray [n_reactors, obs_dim]: each reactor's stacked history
            (oldest first) followed by the mean stacked history of the other
            reactors.
        """
        if not self.history:
            self.history.extend([state] * HISTORY_LEN)
        else:
            self.history.append(state)
        stacked = np.concatenate(self.history, axis=-1)
        n = stacked.shape[0]
        others = (stacked.sum(axis=0, keepdims=True) - stacked) / max(n - 1, 1)
        return np.concatenate([stacked, others], axis=-1).astype(np.float32)

    def select_action(self, state):
        """Sample an action from policy_old and return rollout payload.

        Samples an action from the policy and returns it.

        Args:
            state: NumPy array of shape [n_reactors, state_dim].

        Returns:
            A tuple of:
                - action: np.ndarray [n_reactors, action_dim], tanh-squashed action.
                - latent_z: np.ndarray [n_reactors, latent_dim], raw pre-tanh intent.
                - log_prob: np.ndarray [n_reactors], log pi(z | s).
                - state_np: np.ndarray [n_reactors, obs_dim], the network input
                  (stacked and pooled), stored in the rollout buffer.
        """
        obs = self._build_obs(state)
        with torch.no_grad():
            state_t = torch.from_numpy(obs).to(device)
            z, log_prob = self.policy_old.act(state_t)
            action = torch.tanh(z)

        return (action.cpu().numpy(),
                z.cpu().numpy(),
                log_prob.cpu().numpy(),
                state_t.cpu().numpy())

    def learn(self, memory, batch_size=None, lam=0.95):
        """Run a flat PPO update with feedforward value estimation.

        Flat PPO update — no TBPTT, no recurrent state.

        All T*B transitions are treated as independent samples.  GAE is
        computed per-reactor with episode-boundary masks, then flattened
        for minibatch gradient updates.

        Args:
            memory: Rollout buffer containing trajectories.
            batch_size: Unused, kept for API compatibility.
            lam: GAE lambda for bias-variance trade-off.
        """
        # ── Materialise rollout memory as GPU tensors ────────────────────────
        if memory._preallocated:
            n = memory._ptr
            old_states   = torch.from_numpy(memory._states_buf[:n]).to(device)
            old_latents  = torch.from_numpy(memory._actions_buf[:n]).to(device)
            old_logprobs = torch.from_numpy(memory._logprobs_buf[:n]).squeeze().to(device)
        else:
            old_states   = torch.tensor(np.array(memory.states),   dtype=torch.float32).to(device)
            old_latents  = torch.tensor(np.array(memory.actions),  dtype=torch.float32).to(device)
            old_logprobs = torch.tensor(np.array(memory.logprobs), dtype=torch.float32).squeeze().to(device)
        rewards      = memory.rewards
        is_terminals = memory.is_terminals

        T = old_states.shape[0]
        B = old_states.shape[1]

        # ── GAE with feedforward value estimates ─────────────────────────────
        with torch.no_grad():
            states_flat = old_states.reshape(T * B, -1)
            values_flat = self.policy.critic(
                self.policy.encoder(states_flat)).squeeze(-1)
            values = values_flat.reshape(T, B).cpu().numpy()

            values_padded = np.vstack([values, np.zeros((1, B))])
            rewards_arr   = np.array(rewards, dtype=np.float32)
            advantages    = np.zeros_like(rewards_arr)
            gae           = np.zeros(B, dtype=np.float32)

            for t in reversed(range(T)):
                mask_val = 1.0 - is_terminals[t]
                delta = (rewards_arr[t]
                         + self.gamma * values_padded[t + 1] * mask_val
                         - values_padded[t])
                gae = delta + self.gamma * lam * mask_val * gae
                advantages[t] = gae

            returns   = advantages + values
            b_advs    = torch.tensor(advantages, dtype=torch.float32).to(device)
            b_returns = torch.tensor(returns,    dtype=torch.float32).to(device)
            b_advs    = (b_advs - b_advs.mean()) / (b_advs.std() + 1e-8)

        # Flatten T × B → N for flat minibatch updates
        states_flat  = old_states.reshape(T * B, -1)
        latents_flat = old_latents.reshape(T * B, -1)
        advs_flat    = b_advs.reshape(T * B)
        rets_flat    = b_returns.reshape(T * B)
        old_lp_flat  = (old_logprobs.reshape(T * B)
                        if old_logprobs.dim() == 2
                        else old_logprobs.reshape(-1))

        # ── PPO gradient updates ─────────────────────────────────────────────
        N = T * B
        indices = np.arange(N)
        for _ in range(self.K_epochs):
            np.random.shuffle(indices)
            idx = torch.tensor(indices, device=device)


            logprobs, state_values, dist_entropy = self.policy.evaluate(
                states_flat[idx], latents_flat[idx])

            ratios = torch.exp(logprobs - old_lp_flat[idx].detach())
            surr1  = ratios * advs_flat[idx]
            surr2  = torch.clamp(ratios,
                                 1 - self.eps_clip,
                                 1 + self.eps_clip) * advs_flat[idx]

            loss = (
                -torch.min(surr1, surr2).mean()
                + 0.5 * self.valueLoss(state_values.squeeze(-1), rets_flat[idx])
                - self.entropy_coeff * dist_entropy.mean()
            )

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())
