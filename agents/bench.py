"""Benchmark PPO agent for multi-reactor fermentation control.

This module implements the non-safe baseline used for comparison against the
safe recurrent PPO agent. It uses a feedforward Actor-Critic model with no
recurrent memory, no action projection, and no safety masking.

Pipeline overview::

    Actor (MLP policy) -> tanh squash -> environment

Key components:
    PPOMemory: Rollout buffer for trajectory storage.
    ActorCritic: Feedforward shared encoder with separate actor/critic heads.
    ValueRangePenalty: Learned unsafe-transition penalty (Nangue Tasse et
        al., "An Unreasonably Simple Approach to Safe RL", RLJ 2026).
    PPO_Agent: Flat PPO update loop over T*B samples (no TBPTT), trained
        on the environment's static penalties, then (start_value_range())
        with the value-range penalty on unsafe transitions.
"""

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


class ValueRangePenalty:
    """Learned penalty for unsafe transitions (Nangue Tasse et al., 2026, Algorithm 1).

    Tracks the lowest and highest rewards and state values seen so far and
    replaces the reward of every unsafe transition with their spread,
    R_unsafe = V_MIN - V_MAX: worse than any return within the range the
    agent currently perceives, so an optimal agent prefers the safest
    behaviour available.  It has no hyperparameters.  The bounds start at 0
    and only widen, so the penalty starts small and hardens as the agent
    discovers larger values and as violations drive state values down.

    The reactors share one critic, so one set of bounds covers all of them.

    Attributes:
        r_min, r_max: Lowest and highest reward seen.
        v_min, v_max: Lowest and highest of those and the state values seen.
    """

    def __init__(self):
        """Start with every bound at 0, as in the paper."""
        self.r_min = self.r_max = 0.0
        self.v_min = self.v_max = 0.0

    @property
    def penalty(self):
        """The current unsafe-transition reward R_unsafe = V_MIN - V_MAX (<= 0)."""
        return self.v_min - self.v_max

    def shape(self, rewards, values, unsafe):
        """Update the bounds with one timestep, then penalise its unsafe transitions.

        Args:
            rewards: Rewards r_t of shape [B] (one per reactor).
            values: State values V(s_t) of shape [B].
            unsafe: Boolean safety indicators z_t > 0 of shape [B].

        Returns:
            Rewards of shape [B] with every unsafe entry replaced by R_unsafe.
        """
        rewards = np.asarray(rewards, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)
        self.r_min = min(self.r_min, float(rewards.min()))
        self.r_max = max(self.r_max, float(rewards.max()))
        self.v_min = min(self.v_min, self.r_min, float(values.min()))
        self.v_max = max(self.v_max, self.r_max, float(values.max()))
        return np.where(unsafe, self.penalty, rewards)


class ActorCritic(nn.Module):
    """Simple feedforward Actor-Critic for the benchmark PPO agent.

    Simple feedforward Actor-Critic for the benchmark PPO agent.

    No recurrent state, no skip connection — a plain MLP shared encoder with
    separate actor and critic heads.  Used as the baseline to compare against
    the safe (recurrent) PPO agent.

    Architecture::

      encoder           Linear(state_dim → 256) → LayerNorm → ELU
      actor_latent_mean Linear(256 → latent_dim)
      log_std           nn.Parameter
      critic            Linear(256 → 1)

    Attributes:
        current_log_std_max: Upper clamp for log standard deviation.
        LOG_STD_MIN: Lower clamp for log standard deviation.
        latent_dim: Width of latent action space.
        encoder: Shared feedforward feature extractor.
        actor_latent_mean: Actor mean head.
        log_std: Learnable global log standard deviation parameter.
        critic: Critic value head.
    """

    def __init__(self, state_dim, action_dim, latent_dim):
        """Initialise benchmark feedforward actor-critic.

        Args:
            state_dim: Observation dimensionality.
            action_dim: Physical action dimensions per reactor.
            latent_dim: Width of the latent Gaussian policy.
        """
        super(ActorCritic, self).__init__()
        self.current_log_std_max = 0.0
        self.LOG_STD_MIN = -2.0
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.LayerNorm(256),
            nn.ELU()
        )

        self.actor_latent_mean = nn.Linear(256, latent_dim)
        self.log_std = nn.Parameter(torch.zeros(latent_dim))

        self.critic = nn.Linear(256, 1)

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
        policy: Current actor-critic network.
        optimizer: Optimizer over actor/critic parameter groups.
        policy_old: Rollout policy snapshot.
        valueLoss: Value-loss criterion.
        value_range: ValueRangePenalty applied to every stored transition
            once use_value_range is on.
        use_value_range: Off: learn from the environment's reward (static
            penalties).  On: learn from the value-range penalty.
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
        self.value_range = ValueRangePenalty()
        self.use_value_range = False
        self._last_values = None
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.entropy_coeff = entropy_coeff
        self.action_dim = action_dim
        self.latent_dim = latent_dim

        self.policy = ActorCritic(state_dim, action_dim, latent_dim).to(device)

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
            state_dim, action_dim, latent_dim).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.valueLoss = nn.SmoothL1Loss()

    def reset(self):
        """No-op — kept for API compatibility with main.py."""
        pass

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
                - state_np: np.ndarray [n_reactors, state_dim], observed state.
        """
        with torch.no_grad():
            state_t = torch.FloatTensor(state).to(device)
            z, log_prob = self.policy_old.act(state_t)
            action = torch.tanh(z)
            # V(s_t) for the value-range bounds (policy_old equals policy
            # between updates).
            self._last_values = self.policy_old.critic(
                self.policy_old.encoder(state_t)).squeeze(-1).cpu().numpy()

        return (action.cpu().numpy(),
                z.cpu().numpy(),
                log_prob.cpu().numpy(),
                state_t.cpu().numpy())

    def start_value_range(self):
        """Switch from the static penalties to the value-range penalty, bounds at 0."""
        self.value_range = ValueRangePenalty()
        self.use_value_range = True

    def shape_transition(self, reward, done, info):
        """Turn one environment transition into the reward and terminal flags to learn from.

        Before start_value_range() the transition is returned unchanged.
        After it, applies the value-range penalty (Algorithm 1 of Nangue Tasse et
        al., 2026): the bounds are updated
        with this step's rewards and the V(s_t) computed in select_action(),
        and each reactor whose transition was unsafe (info["unsafe_reactors"])
        gets R_unsafe = V_MIN - V_MAX in place of its reward.  The paper
        assumes a violation ends the episode, as the environment does with
        terminate_on_unsafe on; an unsafe transition is terminal for that
        reactor's return either way (no bootstrapping past it).

        Args:
            reward: Environment rewards of shape [n_reactors].
            done: Episode-end flag from env.step().
            info: Info dict from env.step().

        Returns:
            A tuple of (rewards of shape [n_reactors], boolean terminal flags
            of shape [n_reactors]).
        """
        if not self.use_value_range:
            return reward, done
        unsafe = np.asarray(info["unsafe_reactors"], dtype=bool)
        shaped = self.value_range.shape(reward, self._last_values, unsafe)
        return shaped, np.logical_or(done, unsafe)

    def learn(self, memory, batch_size=None, lam=0.95, critic_only=False):
        """Run a flat PPO update with feedforward value estimation.

        Flat PPO update — no TBPTT, no recurrent state.

        All T*B transitions are treated as independent samples.  GAE is
        computed per-reactor with episode-boundary masks, then flattened
        for minibatch gradient updates.

        Args:
            memory: Rollout buffer containing trajectories.
            batch_size: Unused, kept for API compatibility.
            lam: GAE lambda for bias-variance trade-off.
            critic_only: Fit only the critic head to the returns (the shared
                encoder and the actor stay fixed), to re-fit the value scale
                after the reward changes.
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

            if critic_only:
                with torch.no_grad():
                    feat = self.policy.encoder(states_flat[idx])
                state_values = self.policy.critic(feat).squeeze(-1)
                loss = 0.5 * self.valueLoss(state_values, rets_flat[idx])
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.critic.parameters(), 0.5)
                self.optimizer.step()
                continue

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
