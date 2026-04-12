import torch
import torch.nn as nn
from torch.distributions import Normal
import numpy as np
import os
from collections import deque
from env_safe import FermentationEnv

from storage_forecaster import (
    StorageForecaster, extract_features, compute_severity,
    WINDOW_SIZE as SF_WINDOW
)

# Minimum number of control steps (5 hr each) that must have elapsed in the current
# episode before the Storage Forecaster phase-shift override is allowed to fire.
# 100 hours / 5 hours per step = 20 steps — prevents false-positive underflow
# interventions during the reactor startup phase when storage is naturally low.
SF_MIN_EPISODE_STEPS = 20  # ≡ 100 hours

# Run the GRU forecaster every N control steps and cache the severity in between.
# This avoids a full GRU forward pass on every single agent call (120+/episode)
# while keeping the intervention latency bounded to N×5 = 15 hours max.
SF_INFER_EVERY = 2  # steps between full GRU forward passes

# Apply backend fixes for AMD ROCm/HIP on Windows to prevent C++ compiler failure
torch.backends.cudnn.enabled = False
if hasattr(torch.backends, 'miopen'):
    torch.backends.miopen.enabled = False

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
        self.input_layer = nn.Linear(
            (state_dim + action_dim) * n_reactors, latent_dim)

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

    def clear(self):
        del self.states[:]
        del self.actions[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]


class ActorCritic(nn.Module):
    """
    Continuous Multi-Agent Actor-Critic network architecture.
    Unlike standard PPO actors that output an executable action directly, this SP-RL 
    (Safely Projected RL) variant outputs a raw, unconstrained Latent Intent (z). 
    This abstract intent is passed to the Projection network downstream.
    """

    def __init__(self, state_dim, action_dim, latent_dim, use_safeguard=True):
        super(ActorCritic, self).__init__()
        self.current_log_std_max = 0.0
        self.LOG_STD_MIN = -2.0
        self.latent_dim = latent_dim
        self.use_safeguard = use_safeguard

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

        std = torch.exp(torch.clamp(
            self.log_std, self.LOG_STD_MIN, self.current_log_std_max))

        if self.use_safeguard:
            # Get discrete logistic constraints mask from the environment defined logic
            mask = FermentationEnv.get_action_mask(state)

            # Default intent vector forcing actions to specific boundaries
            default_intent = torch.zeros_like(mean)
            default_intent[..., 0] = -0.34657359
            default_intent[..., 1:] = -10.0

            masked_mean = mean * mask + default_intent * (1 - mask)
            # Extinguish exploratory variance on masked channels
            masked_std = std * mask + 1e-8 * (1 - mask)
        else:
            mask = torch.ones_like(mean)
            masked_mean = mean
            masked_std = std

        dist = Normal(masked_mean, masked_std)
        z = dist.sample()

        # Log-probability for a standard Normal distribution, zeroed for ignored dimensions
        log_prob = (dist.log_prob(z) * mask).sum(dim=-1)

        return z.detach(), log_prob.detach()

    def evaluate(self, state, z_sampled):
        """Evaluates raw latents directly."""
        base_output = self.actor_base(state)
        mean = self.actor_latent_mean(base_output)

        std = torch.exp(torch.clamp(
            self.log_std, self.LOG_STD_MIN, self.current_log_std_max))

        if self.use_safeguard:
            mask = FermentationEnv.get_action_mask(state)
            default_intent = torch.zeros_like(mean)
            default_intent[..., 0] = -0.34657359
            default_intent[..., 1:] = -10.0

            masked_mean = mean * mask + default_intent * (1 - mask)
            masked_std = std * mask + 1e-8 * (1 - mask)
        else:
            mask = torch.ones_like(mean)
            masked_mean = mean
            masked_std = std

        dist = Normal(masked_mean, masked_std)

        # Log-probability and entropy of the Gaussian, zeroed for ignored dimensions
        log_probs = (dist.log_prob(z_sampled) * mask).sum(dim=-1)
        dist_entropy = (dist.entropy() * mask).sum(dim=-1)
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
        self.policy = ActorCritic(state_dim, action_dim, latent_dim, use_safeguard).to(device)

        self.optimizer = torch.optim.Adam([
            {'params': self.policy.actor_base.parameters(), 'lr': lr_actor},
            {'params': self.policy.actor_latent_mean.parameters(), 'lr': lr_actor},
            {'params': [self.policy.log_std], 'lr': lr_actor},
            {'params': self.policy.critic.parameters(), 'lr': lr_critic}
        ])

        self.policy_old = ActorCritic(
            state_dim, action_dim, latent_dim, use_safeguard).to(device)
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

        # 3. Load Storage Forecaster safeguard (if active)
        self.storage_forecaster = None
        self._sf_buffer = deque(maxlen=SF_WINDOW)
        self._sf_cached_severity = 0.0   # severity from the last GRU forward pass
        self._sf_steps_since_infer = 0   # steps elapsed since last GRU call
        if self.use_safeguard:
            sf_path = os.path.join("policy", "storage_forecaster.pth")
            if os.path.exists(sf_path):
                self.storage_forecaster = StorageForecaster().to(device)
                self.storage_forecaster.load_state_dict(
                    torch.load(sf_path, map_location=device, weights_only=True))
                self.storage_forecaster.eval()
                print("Successfully loaded Storage Forecaster Safeguard.")

        self.valueLoss = nn.SmoothL1Loss()

    def reset(self):
        """Clears the StorageForecaster sliding-window buffer at episode boundaries.

        Must be called immediately after env.reset() in both the training and
        evaluation loops to prevent state leakage from the previous trajectory.
        """
        self._sf_buffer.clear()
        self._sf_cached_severity = 0.0
        self._sf_steps_since_infer = 0

    def select_action(self, state):
        """Selects an unsafe action proposition, then maps it to a physical safe action.

        The pipeline is:
          1. Actor samples a raw latent intent z from the Gaussian policy.
          2. Intent is Tanh-squashed to [-1, 1].
          3. (NEW) StorageForecaster phase-shift blend: if the SF buffer has
             accumulated at least SF_WINDOW steps, the forecaster predicts the
             normalized storage mass HORIZON steps ahead.  If that prediction
             falls below BUFFER_ZONE, the squashed action is linearly blended
             toward a survival action proportional to the severity:
               - Stages 0–2: accelerate Time Multiplier (Action Index 0 → 1.0).
               - Stage  3  : maximize Outflow Drain    (Action Index 3 → 1.0).
          4. ActionProjectionNetwork maps the (possibly blended) intent to a
             physically feasible action via a learned residual delta.
        """
        with torch.no_grad():
            state_t = torch.FloatTensor(state).to(device)
            # A. Agent picks 'unsafe intent' (previously latent z)
            unsafe_action, log_prob = self.policy_old.act(state_t)

            # Squashing to match safety filter [-1, 1] requirement
            unsafe_action_squashed = torch.tanh(unsafe_action)

            # B. StorageForecaster Phase-Shift Override
            # Feed the current feature vector into the sliding window buffer.
            # extract_features returns shape [1, FEATURE_DIM].
            if self.storage_forecaster is not None:
                from storage_forecaster import extract_features, compute_severity, HORIZON, ACTION_DIM_TOTAL
                feat_now = extract_features(state_t).squeeze(
                    0).cpu()   # [FEATURE_DIM]
                self._sf_buffer.append(feat_now)
                self._sf_steps_since_infer += 1

                if len(self._sf_buffer) >= SF_WINDOW and len(self._sf_buffer) >= SF_MIN_EPISODE_STEPS:
                    # Only run the GRU forward every SF_INFER_EVERY steps to avoid paying
                    # the full inference cost on every agent call (120+ times per episode).
                    # The cached severity is still applied every step so the blend stays active.
                    if self._sf_steps_since_infer >= SF_INFER_EVERY:
                        self._sf_steps_since_infer = 0
                        win = torch.stack(list(self._sf_buffer), dim=0).unsqueeze(
                            0).to(device)  # [1, W, F]
                        act_flat = unsafe_action_squashed.reshape(
                            1, -1)[:, :ACTION_DIM_TOTAL].to(device)
                        pred_s = self.storage_forecaster(
                            win, act_flat)  # [1, 1]
                        self._sf_cached_severity = float(
                            compute_severity(pred_s.squeeze()))

                    severity = self._sf_cached_severity

                    if severity > 0.0:
                        # Determine the reactor-level stage (indices 16-20 are stage one-hot)
                        # state_t shape: [n_reactors, state_dim]
                        stage_indices = torch.argmax(
                            state_t[:, 16:21], dim=-1)  # [n_reactors]

                        # Build the per-reactor survival override target in squashed space.
                        # tanh(5.0) ≈ 0.9999  — used for time/feed overrides where max is safe.
                        # tanh(1.5) ≈ 0.9051  — capped outflow target: ~90% of max flow rate,
                        #   giving the env's (M[i]-10)/dt clamp enough headroom to prevent the
                        #   RK4 integrator from numerically drifting below the 9.99 kg floor (CV 2).
                        OVERRIDE_POSITIVE = torch.tanh(torch.tensor(5.0))
                        OVERRIDE_OUTFLOW = torch.tanh(
                            torch.tensor(1.5))  # ~90% — safe harvest cap
                        override_target = unsafe_action_squashed.clone()
                        for r in range(state_t.shape[0]):
                            s = int(stage_indices[r].item())
                            if s == 0:
                                # Seed phase: accelerate time — no feed is permitted in this stage.
                                override_target[r, 0] = OVERRIDE_POSITIVE
                            elif s == 1:
                                # C5-feed phase: accelerate time AND push C5 feed up so the
                                # reactor receives adequate substrate during the fast advance.
                                override_target[r, 0] = OVERRIDE_POSITIVE
                                # C5 feed
                                override_target[r, 2] = OVERRIDE_POSITIVE
                            elif s == 2:
                                # Process phase (batch): accelerate time to rush toward harvest. No feed allowed.
                                override_target[r, 0] = OVERRIDE_POSITIVE
                            else:
                                # Stage 3 (harvest): drain outflow, but cap at ~90% so the
                                # physics clamp (M[i]-10)/dt has enough room to act safely.
                                override_target[r, 3] = OVERRIDE_OUTFLOW

                        # Linear blend: α=severity blends toward survival action
                        unsafe_action_squashed = (
                            (1.0 - severity) * unsafe_action_squashed
                            + severity * override_target
                        ).clamp(-1.0, 1.0)

            # C. Feasibility Policy maps unsafe intent to physical safety via delta
            if self.use_safeguard and self.feasibility_net is not None:
                state_batch = state_t.unsqueeze(0)
                unsafe_batch = unsafe_action_squashed.unsqueeze(0)
                final_action_batch = self.feasibility_net(
                    state_batch, unsafe_batch)
                final_action = final_action_batch.squeeze(0)
            else:
                final_action = unsafe_action_squashed.clone()

            # D. Stage Logic Absolute Override
            # Guarantee that no safeguard (SF or APN) overrides the fundamental stage constraints
            if self.use_safeguard:
                mask = FermentationEnv.get_action_mask(state_t).to(device)
                default_action_squashed = torch.tanh(torch.tensor([-0.34657359, -10.0, -10.0, -10.0])).to(device)
                final_action = final_action * mask + default_action_squashed * (1 - mask)

        return final_action.cpu().numpy(), unsafe_action.cpu().numpy(), log_prob.cpu().numpy()

    def learn(self, memory, batch_size=1024, lam=0.95):
        """
        Core PPO update loop, operating entirely in latent intent space (z).

        Unlike vanilla PPO which trains directly on physical actions, this variant stores
        and replays the raw, un-squashed latent intents sampled from the Gaussian policy.
        The Action Projection Network (feasibility_net) is kept frozen during this step —
        only the Actor-Critic weights are updated, ensuring the safe projection layer
        remains stable throughout PPO training.

        Args:
            memory    : PPOMemory object holding the collected rollout trajectory.
            batch_size: Number of transitions per SGD minibatch (default 1024).
            lam       : GAE lambda — controls the bias-variance tradeoff in advantage
                        estimation. lam=1.0 → pure MC returns (high variance),
                        lam=0.0 → pure TD(0) (high bias). 0.95 is a well-tuned middle.
        """
        # ── STEP 1: Convert rollout memory lists into GPU tensors ─────────────────────
        # All experience collected by the old policy is materialized as fixed tensors.
        # These will NOT be modified during the update — they serve as the frozen
        # "behaviour" reference for the importance sampling ratio calculation.
        old_states = torch.tensor(
            np.array(memory.states), dtype=torch.float32).to(device)

        # Stored latent intents z ~ π_old(·|s). Shape: (T, n_reactors, latent_dim)
        # These are the RAW (un-squashed) Gaussian samples, NOT tanh(z).
        # Storing pre-squash values keeps log_prob calculation exact and avoids
        # the log-determinant correction that tanh squashing would require.
        old_latents = torch.tensor(
            np.array(memory.actions), dtype=torch.float32).to(device)

        # Log-probabilities under the old (behaviour) policy.
        # Used in the denominator of the PPO importance-sampling ratio r_t(θ) = π(z|s)/π_old(z|s).
        old_logprobs = torch.tensor(
            np.array(memory.logprobs), dtype=torch.float32).squeeze().to(device)

        # List[np.ndarray], shape each: (n_reactors,)
        rewards = memory.rewards
        # List[float], 1.0 at episode end else 0.0
        is_terminals = memory.is_terminals
        # ── STEP 2: Generalized Advantage Estimation (GAE) — vectorized over reactors ─
        # GAE computes a smooth, low-variance estimate of the advantage A(s,a) = Q(s,a) - V(s).
        # We run it ONCE here over the full rollout buffer, before any gradient updates,
        # inside torch.no_grad() to prevent computational graph pollution.
        with torch.no_grad():
            # Query the current critic for baseline values across all timesteps.
            # squeeze(-1) collapses the trailing singleton output dimension.
            # Shape after squeeze: (T, n_reactors)
            values = self.policy.critic(old_states).squeeze(-1).cpu().numpy()

            # Bootstrap the value of the state AFTER the last collected transition.
            # For a fully terminated episode the terminal-state value is 0 by definition
            # (no future reward is possible). Appending a zero row avoids an off-by-one
            # index when computing the TD-error for the final timestep.
            values_padded = np.vstack([values, np.zeros((1, values.shape[1]))])

            # Convert reward list to a NumPy array for vectorized arithmetic.
            # Shape: (T, n_reactors) — one reward per reactor per timestep.
            rewards_arr = np.array(rewards, dtype=np.float32)

            advantages = np.zeros_like(rewards_arr, dtype=np.float32)
            # Running GAE accumulator
            gae = np.zeros(values.shape[1], dtype=np.float32)

            # Backward pass through time: GAE is computed in reverse so that
            # each step can reuse the already-computed gae of the NEXT step.
            for t in reversed(range(len(rewards))):
                # mask = 0 at terminal transitions (next state has no value)
                # mask = 1 otherwise, allowing the bootstrap term to flow through.
                mask = 1.0 - is_terminals[t]

                # TD-error (δ_t): one-step temporal difference residual.
                # δ_t = r_t + γ·V(s_{t+1})·mask - V(s_t)
                # A positive δ_t means the actual outcome beat the critic's prediction.
                delta = rewards_arr[t] + self.gamma * \
                    values_padded[t + 1] * mask - values_padded[t]

                # Exponentially weighted sum of TD-errors (the GAE recursion):
                # GAE_t = δ_t + (γ·λ)·mask·GAE_{t+1}
                # When λ→0: collapses to pure TD(0) (low variance, high bias).
                # When λ→1: approaches the full Monte-Carlo return (high variance, low bias).
                gae = delta + self.gamma * lam * mask * gae
                advantages[t] = gae

            # Reconstruct target returns for the critic update:
            # returns = advantages + baseline_values  →  the TD(λ) target for V(s).
            returns = advantages + values

            # Send computed advantages and returns to GPU as fixed tensors.
            # Shapes retain (T, n_reactors) to keep reactor dimensions aligned during
            # Synchronized Minibatch slicing — prevents accidental cross-reactor mixing.
            b_advs = torch.tensor(advantages).to(device)
            b_returns = torch.tensor(returns).to(device)

            # Global advantage normalization: zero-mean, unit-variance across the whole rollout.
            # This stabilizes the scale of the policy gradient signal regardless of episode length
            # or reward magnitude, which is critical in multi-reactor settings where each reactor
            # may contribute differently scaled rewards.
            b_advs = (b_advs - b_advs.mean()) / (b_advs.std() + 1e-8)

        # ── STEP 3: Multiple Epochs of Minibatch SGD (the "P" in PPO) ────────────────
        # The same rollout is reused for K_epochs gradient steps.
        # PPO's clipped surrogate objective bounds how much the policy can shift per update,
        # making multiple passes safe without the instability of vanilla PG reuse.
        dataset_size = len(old_states)
        indices = np.arange(dataset_size)

        for _ in range(self.K_epochs):
            # Shuffle the transition indices before each epoch to break temporal correlations
            # within minibatches, improving gradient diversity and training stability.
            np.random.shuffle(indices)

            for start in range(0, dataset_size, batch_size):
                end = start + batch_size
                batch_idx = indices[start:end]

                b_states = old_states[batch_idx]        # (B, state_dim)
                # (B, n_reactors, latent_dim)
                b_latents = old_latents[batch_idx]
                b_logprobs = old_logprobs[batch_idx]    # (B,) — log π_old(z|s)
                b_adv_minibatch = b_advs[batch_idx]     # (B, n_reactors)
                b_ret_minibatch = b_returns[batch_idx]  # (B, n_reactors)

                # ── 3a. Re-evaluate stored latents under the CURRENT policy ──────────
                # This is the key PPO step: we re-compute log π_θ(z|s), V_θ(s), and H[π_θ]
                # for the same (state, latent) pairs that were collected by π_old.
                # The ratio logprobs / b_logprobs (in log space) gives r_t(θ) = π_θ/π_old.
                logprobs, state_values, dist_entropy = self.policy.evaluate(
                    b_states, b_latents)

                # ── 3b. Mapping Penalty — penalise intents that violate the safeguard ─
                # The Actor is encouraged to propose intents that the Projection Network
                # would leave unmodified (i.e., already safe). If the feasibility_net
                # significantly shifts a proposed action, it means the actor is operating
                # far outside the safe manifold — a costly and inefficient habit.
                # We squash the stored latents to [-1, 1] (matching the feasibility_net's
                # expected input domain) before querying the projection.
                unsafe_action_squashed = torch.tanh(b_latents)
                if self.use_safeguard and self.feasibility_net is not None:
                    # feasibility_net is frozen (eval mode, no gradient flow through it).
                    # safe_action.detach() ensures no gradients leak into the projection network.
                    safe_action = self.feasibility_net(
                        b_states, unsafe_action_squashed)
                    # SmoothL1 (Huber) loss: penalises large deviations from the safe boundary
                    # robustly without over-penalising outliers during early training.
                    mapping_penalty = self.valueLoss(
                        unsafe_action_squashed, safe_action.detach())
                else:
                    # Safeguard disabled — no constraint penalty applied.
                    mapping_penalty = 0.0

                # ── 3c. PPO Clipped Surrogate Objective ──────────────────────────────
                # r_t(θ) = π_θ(z_t|s_t) / π_old(z_t|s_t)  (importance ratio)
                # Values of r_t > 1 mean the current policy finds this transition MORE likely;
                # values < 1 mean it finds it LESS likely than when it was sampled.
                ratios = torch.exp(logprobs - b_logprobs.detach())

                # Unclipped surrogate: reward high-advantage actions proportionally.
                surr1 = ratios * b_adv_minibatch

                # Clipped surrogate: prevents excessively large policy updates by hard-capping
                # how far r_t can stray from 1 (controlled by eps_clip). Taking the min of
                # surr1 and surr2 is a conservative lower-bound — we only benefit from
                # increasing π_θ if it doesn't violate the trust region.
                surr2 = torch.clamp(ratios, 1 - self.eps_clip,
                                    1 + self.eps_clip) * b_adv_minibatch

                # ── 3d. Composite Loss ────────────────────────────────────────────────
                # Four terms are combined into a single scalar:
                #
                #   -min(surr1, surr2)        → Policy gradient loss (negated to ascend reward)
                #   +0.5 * valueLoss(V, R)    → Critic MSE/Huber loss (fits the value baseline)
                #   -entropy_coeff * H[π]     → Entropy bonus (negated; encourages exploration)
                #   +2.0 * mapping_penalty    → Safety alignment term (drives actor toward manifold)
                #
                # The 0.5 coefficient on the value loss is a standard PPO scaling convention.
                # The 2.0 on the mapping penalty is deliberately strong to prioritize safety
                # alignment: the actor must learn to propose actions the safeguard would approve.
                loss = -torch.min(surr1, surr2).mean() + \
                    0.5 * self.valueLoss(torch.squeeze(state_values), b_ret_minibatch) - \
                    self.entropy_coeff * dist_entropy.mean() + \
                    2.0 * mapping_penalty  # Coefficient to strictly enforce mapping clarity

                # ── 3e. Gradient Step ─────────────────────────────────────────────────
                self.optimizer.zero_grad()   # Clear stale gradients from previous minibatch
                loss.mean().backward()       # Backpropagate through Actor + Critic jointly

                # Gradient clipping (max norm = 0.5): prevents catastrophically large parameter
                # updates that could destabilize training, especially in the early epochs when
                # the advantage estimates are noisiest.
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()        # Apply Adam parameter update

        # ── STEP 4: Sync old policy ───────────────────────────────────────────────────
        # After all K_epochs of updates, the "old" behaviour policy is hard-synced to the
        # freshly updated policy. This resets the importance sampling ratio to 1.0 at the
        # start of the next rollout collection phase, maintaining the on-policy guarantee.
        self.policy_old.load_state_dict(self.policy.state_dict())
