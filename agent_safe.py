import torch
import torch.nn as nn
from torch.distributions import Normal
import numpy as np
import os

from env_safe import FermentationEnv


# ── Recurrent policy hyperparameters ─────────────────────────────────────────
# Width of the GRU hidden state.  256 units balance temporal capacity against
# the parameter budget of a single-layer GRU shared by actor and critic heads.
GRU_HIDDEN_DIM = 256

# Sequence length for Truncated Backpropagation Through Time (TBPTT) during
# the PPO update.  Gradients flow through exactly SEQ_LEN GRU steps per chunk;
# shorter windows reduce memory usage; longer windows improve long-range credit
# assignment. 32 control steps = 160 simulated hours of fermentation history.
SEQ_LEN = 32

# Apply backend fixes for AMD ROCm/HIP on Windows to prevent C++ compiler failure
torch.backends.cudnn.enabled = False
if hasattr(torch.backends, 'miopen'):
    torch.backends.miopen.enabled = False

# Detect hardware acceleration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- FEASIBILITY POLICY ARCHITECTURE (MUST MATCH PRETRAIN_LOOP.PY) ---


class ActionProjectionNetwork(nn.Module):
    """
    Safety Boundary Classifier for the multi-reactor fermentation system.

    Given a (state, action) pair, outputs a raw logit whose sigmoid gives
    p(safe | state, action) — the probability that executing this action from
    this state will NOT violate reactor overflow/underflow or storage overflow
    constraints over the control interval.

    Architecture:
      Per-Reactor Encoder → Global Fusion → 1 Residual Block → Linear classifier head → logit
    """

    def __init__(self, state_dim, action_dim, n_reactors=3, latent_dim=128):
        super(ActionProjectionNetwork, self).__init__()
        self.n_reactors = n_reactors
        self.action_dim = action_dim

        # Per-reactor feature extractor: state + action for a single reactor
        reactor_latent = 128
        self.reactor_encoder = nn.Sequential(
            nn.Linear(state_dim + action_dim, reactor_latent),
            nn.LayerNorm(reactor_latent),
            nn.Mish(),
            nn.Linear(reactor_latent, reactor_latent),
            nn.LayerNorm(reactor_latent),
            nn.Mish()
        )

        global_dim = reactor_latent * n_reactors

        # Global fusion layer: processes the combined state/action encodings from all reactors.
        self.global_fusion = nn.Sequential(
            nn.Linear(global_dim, 256),
            nn.LayerNorm(256),
            nn.Mish(),
            nn.Dropout(0.1),
            nn.Linear(256, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.Mish()
        )

        # Residual block to deepen the safety boundary mapping without
        # compromising gradient flow during projection.
        self.res_block1 = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.Mish(),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim)
        )

        # Classifier head: single logit → p(safe)
        self.classifier_head = nn.Linear(latent_dim, 1)
        
        # Margin head: predicts continuous distance to the nearest physical constraint limit
        self.margin_head = nn.Linear(latent_dim, 1)

        # Initialize to neutral p=0.5 (logit=0) so the classifier starts unbiased
        nn.init.zeros_(self.classifier_head.weight)
        nn.init.zeros_(self.classifier_head.bias)

    def forward(self, state_norm, action_norm):
        """
        Computes raw safety logit for batched (state, action) pairs.
        """
        batch_size = state_norm.size(0)

        x_in = torch.cat([state_norm, action_norm], dim=-1)

        x_reactor = self.reactor_encoder(x_in)

        x_global = x_reactor.reshape(batch_size, -1)

        x_proj = self.global_fusion(x_global)

        x_res1 = self.res_block1(x_proj)
        x_fused = x_proj + x_res1  # Skip connection

        logit = self.classifier_head(x_fused).squeeze(-1)
        margin = self.margin_head(x_fused).squeeze(-1)
        return logit, margin

    def classify(self, state_norm, action_norm):
        """Returns p(safe | state, action) ∈ [0, 1] for inference and gradient projection."""
        logit, _ = self.forward(state_norm, action_norm)
        return torch.sigmoid(logit)


class PPOMemory:
    def __init__(self):
        self.states = []
        self.actions = []       # Latent 'z' from the actor (pre-tanh)
        self.safe_actions = []  # Projected safe action actually sent to env
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []

    def clear(self):
        del self.states[:]
        del self.actions[:]
        del self.safe_actions[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]


class ActorCritic(nn.Module):
    """
    Recurrent Actor-Critic implementing Deep Recurrent Policy Optimisation (DRPO).

    Unlike the original feedforward variant that treats each control step as a
    stateless snapshot, this architecture augments the policy with a shared GRU
    that maintains a hidden belief state h_t across consecutive steps within an
    episode.  The hidden state accumulates information about fermentation batch
    HISTORY — e.g. how long a reactor has spent in Stage 3, or whether central
    storage has been trending down for multiple steps — that is invisible in any
    single observation vector.

    Architecture
    ───────────
      embed             Linear(state_dim → 256) → LayerNorm → ELU
      gru               GRU(256 → GRU_HIDDEN_DIM, batch_first=True)
      gru_ln            LayerNorm(GRU_HIDDEN_DIM)        (stabilises recurrent features)
      actor_latent_mean Linear(GRU_HIDDEN_DIM → latent)  (intent distribution mean)
      log_std           nn.Parameter                     (per-dimension exploration)
      critic            Linear(GRU_HIDDEN_DIM → 1)       (value baseline V(s,h))

    Each reactor is treated as an independent batch element so it carries its own
    hidden state — no cross-reactor state mixing occurs inside the GRU.
    """

    def __init__(self, state_dim, action_dim, latent_dim, use_safeguard=True, env_state_dim=28):
        super(ActorCritic, self).__init__()
        self.current_log_std_max = 0.0
        self.LOG_STD_MIN = -2.0
        self.latent_dim = latent_dim
        self.use_safeguard = use_safeguard
        self.env_state_dim = env_state_dim
        self.gru_hidden = GRU_HIDDEN_DIM

        # ── Per-step input encoder ─────────────────────────────────────────────
        # Projects each observation into the GRU's input space.
        # LayerNorm before recurrence prevents activation scale blow-up.
        self.embed = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.LayerNorm(256),
            nn.ELU()
        )

        # ── Shared temporal memory ─────────────────────────────────────────────
        # A single GRU layer shared between actor and critic heads.
        # The same hidden state h_t encodes historical context used by both.
        self.gru = nn.GRU(
            input_size=256,
            hidden_size=GRU_HIDDEN_DIM,
            num_layers=1,
            batch_first=True      # input: [batch, seq_len, features]
        )
        self.gru_ln = nn.LayerNorm(GRU_HIDDEN_DIM)

        # ── Actor head ─────────────────────────────────────────────────────────
        # Maps GRU features + skipped input embedding to the mean of the Gaussian latent intent distribution.
        self.actor_latent_mean = nn.Linear(GRU_HIDDEN_DIM + 256, latent_dim)
        # Trainable log-σ annealed by the entropy schedule in the training loop.
        self.log_std = nn.Parameter(torch.zeros(latent_dim))

        # ── Critic head ────────────────────────────────────────────────────────
        # Scalar value estimate V(s, h) conditioned on the recurrent hidden state and skip connection.
        self.critic = nn.Linear(GRU_HIDDEN_DIM + 256, 1)

    # ── Internal: shared embed + GRU forward ──────────────────────────────────
    def _encode_sequence(self, state_seq, h_init, done_seq=None):
        """
        Embeds a batch-first observation sequence and passes it through the GRU.

        Args:
            state_seq (Tensor): [B, T, state_dim] — batch-first sequence.
            h_init    (Tensor): [1, B, gru_hidden] — initial hidden state.
            done_seq  (Tensor): [T] float, optional — 1.0 at steps where the
                                PREVIOUS step ended an episode.  When provided,
                                h is zeroed at each boundary (done_seq[t-1]==1).
        Returns:
            feat (Tensor): [B, T, gru_hidden] — LayerNorm'd GRU outputs.
            h    (Tensor): [1, B, gru_hidden] — final hidden state.
        """
        B, T, _ = state_seq.shape
        emb = self.embed(state_seq.reshape(B * T, -1)
                         ).reshape(B, T, -1)  # [B, T, 256]

        if done_seq is not None and T > 1:
            # Step-by-step processing so we can zero h at episode boundaries.
            h = h_init
            outs = []
            for t in range(T):
                if t > 0:
                    # done_seq[t-1] == 1.0 → step t-1 ended an episode → zero h.
                    reset_mask = (1.0 - done_seq[t - 1]).view(1, 1, 1)
                    h = h * reset_mask
                out, h = self.gru(emb[:, t:t + 1, :], h)   # out: [B, 1, H]
                outs.append(out)
            gru_out = torch.cat(outs, dim=1)   # [B, T, gru_hidden]
        else:
            # Fast path when no episode boundaries need explicit handling.
            gru_out, h = self.gru(emb, h_init)

        feat = self.gru_ln(gru_out)

        # Add skip connection: concatenate original embeddings to the GRU output
        feat_with_skip = torch.cat([feat, emb], dim=-1)
        return feat_with_skip, h

    # ── Single-step rollout inference ──────────────────────────────────────────
    def act(self, state, h=None):
        """
        Samples a latent intent for the current control step and advances h by one.

        Args:
            state (Tensor): [B, state_dim] — current observation  (B = n_reactors).
            h     (Tensor): [1, B, gru_hidden] or None — recurrent hidden state;
                            initialised to zeros when None (new episode starts).
        Returns:
            z      (Tensor): [B, latent_dim] — sampled raw latent intent (un-squashed).
            log_p  (Tensor): [B] — log π(z | s, h).
            h_new  (Tensor): [1, B, gru_hidden] — updated hidden state.
        """
        B = state.size(0)
        if h is None:
            h = torch.zeros(1, B, self.gru_hidden, device=state.device)

        # Single-step fast path (no done_seq: episode restarts manage h externally).
        feat, h_new = self._encode_sequence(state.unsqueeze(1), h)
        feat = feat.squeeze(1)   # [B, gru_hidden]

        mean = self.actor_latent_mean(feat)
        std = torch.exp(torch.clamp(
            self.log_std, self.LOG_STD_MIN, self.current_log_std_max))

        if self.use_safeguard:
            mask = FermentationEnv.get_action_mask(
                state[..., :self.env_state_dim])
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
        z = dist.sample()
        log_prob = (dist.log_prob(z) * mask).sum(dim=-1)   # [B]

        return z.detach(), log_prob.detach(), h_new.detach()

    # ── Sequence-level evaluation for the PPO update ───────────────────────────
    def evaluate(self, state_seq, z_seq, h_init, done_seq):
        """
        Evaluates a rollout chunk under the CURRENT (updated) policy.
        Gradients flow back through the GRU for the full SEQ_LEN-step window (TBPTT).

        Args:
            state_seq (Tensor): [B, T, state_dim] — batch-first observation chunk.
            z_seq     (Tensor): [B, T, latent_dim] — stored raw latent intents.
            h_init    (Tensor): [1, B, gru_hidden] — chunk initial hidden state.
            done_seq  (Tensor): [T] — 1.0 at steps that ended an episode.
        Returns:
            log_probs    (Tensor): [B, T] — log π_θ(z | s, h).
            state_values (Tensor): [B, T, 1] — V_θ(s, h).
            dist_entropy (Tensor): [B, T] — H[π_θ(· | s, h)].
        """
        feat, _ = self._encode_sequence(state_seq, h_init, done_seq)

        mean = self.actor_latent_mean(feat)   # [B, T, latent_dim]
        std = torch.exp(torch.clamp(
            self.log_std, self.LOG_STD_MIN, self.current_log_std_max))

        if self.use_safeguard:
            B, T, _ = state_seq.shape
            raw = state_seq[..., :self.env_state_dim].reshape(
                B * T, self.env_state_dim)
            mask = FermentationEnv.get_action_mask(raw).reshape(B, T, -1)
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
        log_probs = (dist.log_prob(z_seq) * mask).sum(dim=-1)   # [B, T]
        dist_entropy = (dist.entropy() * mask).sum(dim=-1)   # [B, T]
        state_values = self.critic(feat)                            # [B, T, 1]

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
        self.raw_state_dim = state_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.use_safeguard = use_safeguard

        # The actor-critic operates directly on the raw env state (no forecaster augmentation).
        self.aug_state_dim = state_dim

        # 1. Initialize Primary Policy (Predicts Z)
        self.policy = ActorCritic(self.aug_state_dim, action_dim, latent_dim,
                                  use_safeguard, env_state_dim=self.raw_state_dim).to(device)

        self.optimizer = torch.optim.Adam([
            # Shared GRU encoder (embed + gru + gru_ln): trained at the actor LR.
            # Grouped together so the scheduler scales them uniformly with the actor heads.
            {'params': (list(self.policy.embed.parameters()) +
                        list(self.policy.gru.parameters()) +
                        list(self.policy.gru_ln.parameters())), 'lr': lr_actor},
            {'params': self.policy.actor_latent_mean.parameters(), 'lr': lr_actor},
            {'params': [self.policy.log_std], 'lr': lr_actor},
            # Critic head at index 3 (matches main.py's param_groups[3] LR floor logic).
            {'params': self.policy.critic.parameters(), 'lr': lr_critic,
             'weight_decay': 1e-5}
        ])

        self.policy_old = ActorCritic(
            self.aug_state_dim, action_dim, latent_dim, use_safeguard, env_state_dim=self.raw_state_dim).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        # 2. Load the Pretrained Safety Boundary Classifier
        self.feasibility_net = None
        if self.use_safeguard:
            self.feasibility_net = ActionProjectionNetwork(
                self.raw_state_dim, action_dim).to(device)

            if os.path.exists(os.path.join("policy", "action_projection_network.pth")):
                self.feasibility_net.load_state_dict(torch.load(
                    os.path.join("policy", "action_projection_network.pth"), map_location=device, weights_only=True))
                self.feasibility_net.eval()
                # Freeze parameters — only input gradients needed for projection
                for p in self.feasibility_net.parameters():
                    p.requires_grad_(False)
                print("Successfully loaded Safety Boundary Classifier.")
            else:
                print(
                    "WARNING: action_projection_network.pth not found in policy folder. Actions will be unmapped.")

        self.valueLoss = nn.SmoothL1Loss()

        # ── Recurrent hidden state ────────────────────────────────────────────────────
        # self.h         : the live [1, n_reactors, GRU_HIDDEN_DIM] hidden state
        #                  maintained across select_action() calls within an episode.
        #                  Reset to None in reset() so the next act() call starts fresh.
        # self._h_buffer : list of numpy snapshots of self.h captured BEFORE each
        #                  select_action() call.  Consumed by learn() as TBPTT chunk
        #                  initial states. Cleared at the end of each learn() call.
        self.h = None
        self._h_buffer = []

    def reset(self):
        """Clears per-episode recurrent state at episode boundaries.

        Must be called immediately after env.reset() in both the training and
        evaluation loops to prevent GRU hidden-state leakage from the previous
        trajectory. (_h_buffer is NOT cleared here — it spans the full rollout
        and is only consumed inside learn().)
        """
        # Reset recurrent hidden state: the next episode starts from h=0.
        self.h = None

    def _project_to_safe(self, state, action, max_steps=50, lr=0.25, threshold=0.85):
        """
        Gradient-based projection toward the learned safety boundary.

        When the network gradient for an action dim points INTO a hard bound
        (e.g. positive gradient for outflow in a near-empty Stage 3 reactor,
        caused by training-distribution bias), the gradient loop stalls and the
        action never moves.  Two physics-motivated safety nets handle this:

          Pre-shortcut — before the loop, try all active flows at −1.0.  Return
                         immediately if p ≥ threshold.
          Post-hoc     — after the loop, switch any still-unsafe sample to the
                         all-minimum action if the classifier rates it higher.
        """
        a = action.clone().detach()
        state_fixed = state.detach()

        # SE-RL stage mask: binary [batch, n_reactors, 4], 1=active 0=blocked.
        # Computed once from the state — stage doesn't change during projection.
        stage_mask = FermentationEnv.get_action_mask(state_fixed)

        with torch.no_grad():
            p = self.feasibility_net.classify(state_fixed, a)
            if p.min().item() >= threshold:
                return a

        # ── Physics-motivated pre-shortcut ──────────────────────────────────
        with torch.no_grad():
            a_all_min = a.clone()
            a_all_min[:, :, 1:] = -1.0
            p_all_min = self.feasibility_net.classify(state_fixed, a_all_min)
            if p_all_min.min().item() >= threshold:
                return a_all_min
            pre_safe = (p_all_min >= threshold).unsqueeze(-1).unsqueeze(-1)
            a = torch.where(pre_safe, a_all_min, a)

        with torch.enable_grad():
            for step in range(max_steps):
                a_var = a.clone().requires_grad_(True)
                logit, margin = self.feasibility_net(state_fixed, a_var)

                p = torch.sigmoid(logit)
                p_min = p.min().item()
                if p_min >= threshold:
                    return a_var.detach()

                # Gradient ascent on the classifier logit rather than the margin
                # regression head. The BCE-trained logit has a geometrically cleaner
                # gradient field w.r.t. action — margin is a pointwise regression
                # target whose gradient is unreliable in distribution-edge corners.
                # torch.autograd.grad() explicitly returns the input gradient even
                # when all model parameters have requires_grad=False.
                grad = torch.autograd.grad(logit.sum(), a_var)[0]

                with torch.no_grad():
                    # Zero time-multiplier (always frozen, index 0).
                    grad = grad.clone()
                    grad[:, :, 0] = 0.0
                    # Zero stage-inactive dims BEFORE normalizing so they
                    # don't inflate the norm and leave active dims tiny.
                    grad = grad * stage_mask
                    
                    at_lower_bound = (a_var.data <= -0.9999) & (grad < 0)
                    at_upper_bound = (a_var.data >= 0.9999) & (grad > 0)
                    grad[at_lower_bound | at_upper_bound] = 0.0

                    # Per-dimension sign-based stepping: each active action dimension
                    # advances by a full step independently. This prevents high-capacity
                    # dimensions (e.g., LF in Reactor 2, which has 4× flow rate) from
                    # monopolizing the L2-normalized gradient direction and starving
                    # lower-capacity dims (C5) of gradient signal. With sign-based
                    # stepping, LF and C5 each receive the full step_tensor displacement
                    # per iteration regardless of their gradient magnitude ratio.
                    grad_dir = grad.sign()

                    # Adaptive step sizing: bigger updates for very unsafe points,
                    # smaller updates near the decision boundary, with decay by step.
                    unsafe_ratio = max(0.0, (threshold - p_min) / max(threshold, 1e-6))
                    severity_scale = 0.35 + 1.65 * unsafe_ratio
                    decay = 1.0 / np.sqrt(step + 1.0)

                    step_tensor = lr * severity_scale * decay
                    a_new = a_var.data + step_tensor * grad_dir
                    a_new = torch.clamp(a_new, -1.0, 1.0)
                    
                    safe_mask = (p >= threshold).unsqueeze(-1).unsqueeze(-1)
                    a = torch.where(safe_mask, a_var.data, a_new)

        # ── Post-hoc fallback ───────────────────────────────────────────────
        with torch.no_grad():
            p_final = self.feasibility_net.classify(state_fixed, a)
            still_unsafe  = p_final < threshold
            min_is_better = p_all_min > p_final
            use_min = (still_unsafe & min_is_better).unsqueeze(-1).unsqueeze(-1)
            a = torch.where(use_min, a_all_min, a)

        return a.detach()

    def select_action(self, state):
        """Selects a latent intent, projects it to a safe action, and returns it.

        The pipeline is:
          1. Actor samples a raw latent intent z from the Gaussian policy, using
             the raw env state (no forecaster augmentation).
          2. Intent is Tanh-squashed to [-1, 1].
          3. ActionProjectionNetwork gradient-projects the squashed intent to the
             nearest point on the learned safe-action manifold.
          4. Stage mask hard-override enforces fundamental SE-RL constraints.
        """
        with torch.no_grad():
            state_t = torch.FloatTensor(state).to(device)

            # A. Agent picks latent intent using raw env state with recurrent memory.
            # Snapshot h BEFORE this step so learn() can use it as the TBPTT chunk
            # initial state for whichever SEQ_LEN window starts at this timestep.
            _n_react = state_t.size(0)
            h_snap = (self.h.cpu().numpy() if self.h is not None
                      else np.zeros((1, _n_react, GRU_HIDDEN_DIM), dtype=np.float32))
            self._h_buffer.append(h_snap)

            unsafe_action, log_prob, h_new = self.policy_old.act(state_t, self.h)
            self.h = h_new

            # Squashing to match safety filter [-1, 1] requirement
            unsafe_action_squashed = torch.tanh(unsafe_action)

            # B. Safety Boundary Classifier: classify intent and project if unsafe
            if self.use_safeguard and self.feasibility_net is not None:
                state_batch = state_t.unsqueeze(0)
                unsafe_batch = unsafe_action_squashed.unsqueeze(0)
                final_action = self._project_to_safe(
                    state_batch, unsafe_batch).squeeze(0)
            else:
                final_action = unsafe_action_squashed.clone()

            # C. Stage Logic Absolute Override
            # Guarantee that the APN never overrides fundamental SE-RL stage constraints.
            if self.use_safeguard:
                mask = FermentationEnv.get_action_mask(state_t).to(device)
                default_action_squashed = torch.tanh(torch.tensor(
                    [-0.34657359, -10.0, -10.0, -10.0])).to(device)
                final_action = final_action * mask + \
                    default_action_squashed * (1 - mask)

        return final_action.cpu().numpy(), unsafe_action.cpu().numpy(), log_prob.cpu().numpy(), state_t.cpu().numpy()

    def learn(self, memory, batch_size=None, lam=0.95):
        """
        Recurrent PPO update (Deep Recurrent Policy Optimisation).

        Key differences from the original feedforward PPO:

        1. GAE value estimates are computed by running the FULL rollout through the
           policy GRU (with episode-boundary resets), giving V(s, h) that reflects
           temporal context rather than the instant observation alone.

        2. The SGD phase uses Truncated Backpropagation Through Time (TBPTT):
           the rollout is sliced into SEQ_LEN-step chunks.  Gradients flow through
           the GRU for exactly SEQ_LEN steps per chunk.  Each chunk is warm-started
           from the stored hidden state snapshot, providing a realistic belief state.

        3. Individual timestep shuffling is replaced by CHUNK shuffling, preserving
           temporal coherence within each gradient window.

        Args:
            memory    : PPOMemory holding the collected rollout trajectory.
            batch_size: Unused (kept for API compatibility); chunk size = SEQ_LEN.
            lam       : GAE lambda for the bias-variance tradeoff (default 0.95).
        """
        # ── STEP 1: Materialise rollout memory as GPU tensors ────────────────────────
        old_states = torch.tensor(
            np.array(memory.states),   dtype=torch.float32).to(device)
        old_latents = torch.tensor(
            np.array(memory.actions),  dtype=torch.float32).to(device)
        old_logprobs = torch.tensor(
            np.array(memory.logprobs), dtype=torch.float32).squeeze().to(device)
        old_safe_acts = torch.tensor(
            np.array(memory.safe_actions), dtype=torch.float32).to(device)
        rewards = memory.rewards
        is_terminals = memory.is_terminals

        T = old_states.shape[0]          # total rollout timesteps
        # n_reactors (independent GRU batch elements)
        B = old_states.shape[1]

        # Episode-boundary flags needed for GRU hidden-state resets.
        done_t = torch.tensor(np.array(is_terminals),
                              dtype=torch.float32).to(device)  # [T]

        # ── STEP 2: GAE with recurrent value estimates ──────────────────────────────
        # Run the full T-step rollout through the CURRENT policy GRU once to get
        # V_θ(s_t, h_t) for every step.  Episode boundaries reset h to zero.
        with torch.no_grad():
            # [B, T, D]
            seq = old_states.permute(1, 0, 2)
            h_v = torch.zeros(1, B, GRU_HIDDEN_DIM, device=device)
            feat_v, _ = self.policy._encode_sequence(
                seq, h_v, done_seq=done_t)  # [B, T, H]
            values_t = self.policy.critic(
                feat_v).squeeze(-1)                   # [B, T]
            values = values_t.permute(1, 0).cpu(
            ).numpy()                     # [T, B]

            values_padded = np.vstack([values, np.zeros((1, B))])
            rewards_arr = np.array(rewards, dtype=np.float32)
            advantages = np.zeros_like(rewards_arr)
            gae = np.zeros(B, dtype=np.float32)

            for t in reversed(range(T)):
                mask_val = 1.0 - is_terminals[t]
                delta = (rewards_arr[t]
                         + self.gamma * values_padded[t + 1] * mask_val
                         - values_padded[t])
                gae = delta + self.gamma * lam * mask_val * gae
                advantages[t] = gae

            returns = advantages + values
            b_advs = torch.tensor(
                advantages, dtype=torch.float32).to(device)   # [T, B]
            b_returns = torch.tensor(
                returns,    dtype=torch.float32).to(device)   # [T, B]
            b_advs = (b_advs - b_advs.mean()) / (b_advs.std() + 1e-8)

        # ── STEP 3: Build TBPTT sequence chunks ───────────────────────────────────
        # Retrieve the per-step GRU hidden-state snapshots captured during rollout.
        # Each snapshot is the hidden state at the START of that step and provides
        # a warm initial belief state for the TBPTT window anchored at that step.
        h_stored = self._h_buffer[:T]   # guard against any length mismatch

        # How many full SEQ_LEN chunks fit in the rollout?  Drop the incomplete tail
        # (at most SEQ_LEN-1 steps lost) to keep all chunks the same length.
        n_chunks = T // SEQ_LEN
        if n_chunks == 0:
            # Rollout shorter than one chunk: use the whole rollout as a single chunk.
            n_chunks, effective_seq = 1, T
        else:
            effective_seq = SEQ_LEN

        chunks = []
        for ci in range(n_chunks):
            s = ci * effective_seq
            e = s + effective_seq

            # Reorder to [B, L, *] (batch=reactors, seq=time)
            c_states = old_states[s:e].permute(1, 0, 2)    # [B, L, D]
            c_latents = old_latents[s:e].permute(
                1, 0, 2)   # [B, L, latent_dim]
            c_dones = done_t[s:e]                          # [L]
            c_advs = b_advs[s:e].permute(1, 0)            # [B, L]
            c_rets = b_returns[s:e].permute(1, 0)         # [B, L]
            # old_logprobs is [T, B] when n_reactors > 1 (squeeze() leaves 2-D intact)
            c_old_lp = (old_logprobs[s:e].permute(1, 0)    # [B, L]
                        if old_logprobs.dim() == 2
                        else old_logprobs[s:e].unsqueeze(0).expand(B, -1))

            c_safe_acts = old_safe_acts[s:e].permute(
                1, 0, 2)  # [B, L, action_dim]

            # Initial hidden state: use rollout snapshot if available, else zeros.
            if s < len(h_stored):
                h_init = torch.tensor(
                    h_stored[s], dtype=torch.float32, device=device)
            else:
                h_init = torch.zeros(1, B, GRU_HIDDEN_DIM, device=device)

            chunks.append((c_states, c_latents, c_dones, c_advs,
                          c_rets, c_old_lp, h_init, c_safe_acts))

        # ── STEP 4: TBPTT-PPO gradient updates ──────────────────────────────────
        # Each epoch re-processes ALL chunks (in a shuffled order) once.
        # Total gradient steps per learn() = K_epochs × n_chunks.
        chunk_indices = np.arange(len(chunks))

        for _ in range(self.K_epochs):
            np.random.shuffle(chunk_indices)

            for ci in chunk_indices:
                c_states, c_latents, c_dones, c_advs, c_rets, c_old_lp, h_init, c_safe_acts = chunks[
                    ci]

                # ─ 4a. Re-evaluate chunk under the CURRENT policy (TBPTT) ──────────
                # Gradients propagate through the GRU for SEQ_LEN steps.
                logprobs, state_values, dist_entropy = self.policy.evaluate(
                    c_states, c_latents, h_init.detach(), c_dones)
                # logprobs:    [B, L]
                # state_values:[B, L, 1]
                # dist_entropy:[B, L]

                # ─ 4b. Mapping penalty: penalise intents far from projected safe action ────
                # The penalty is proportional to how far the agent's raw intent was from
                # the safe action found by the classifier's gradient projection. This
                # teaches the agent to propose increasingly safe actions over time.
                if self.use_safeguard:
                    # [B, L, latent_dim] — agent's raw intent
                    z_sq = torch.tanh(c_latents)
                    mapping_penalty = self.valueLoss(
                        z_sq, c_safe_acts.detach())
                else:
                    mapping_penalty = 0.0

                # ─ 4c. PPO clipped surrogate objective ─────────────────────────
                ratios = torch.exp(logprobs - c_old_lp.detach())   # [B, L]
                surr1 = ratios * c_advs
                surr2 = torch.clamp(ratios,
                                    1 - self.eps_clip,
                                    1 + self.eps_clip) * c_advs

                # ─ 4d. Composite loss ────────────────────────────────────────
                #   -min(surr1, surr2)     → policy gradient (maximise reward)
                #   +0.5 × value_loss     → critic TD(λ) regression
                #   -entropy_coeff × H    → exploration bonus
                #   +0.1 × mapping_penalty→ safe-manifold alignment
                loss = (
                    -torch.min(surr1, surr2).mean()
                    + 0.5 * self.valueLoss(state_values.squeeze(-1), c_rets)
                    - self.entropy_coeff * dist_entropy.mean()
                    + 0.1 * mapping_penalty
                )

                # ─ 4e. Gradient step ────────────────────────────────────────────
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()

        # ── STEP 5: Sync old policy ───────────────────────────────────────────
        # Hard-sync policy_old ← policy.  Resets the IS ratio to 1.0 at the start
        # of the next rollout, maintaining the on-policy guarantee.
        self.policy_old.load_state_dict(self.policy.state_dict())

        # ── STEP 6: Reset rollout-level recurrent state ─────────────────────────
        # Clear the hidden-state snapshot buffer consumed in Step 3.
        # Also reset self.h: policy_old weights just changed, so the old h is stale.
        self._h_buffer = []
        self.h = None


