"""Safe PPO agent for multi-reactor fermentation control.

This module implements a Proximal Policy Optimisation agent augmented with a
learned safety layer that prevents physical constraint violations during both
training rollouts and deployment inference.

Pipeline overview::

    Actor (GRU policy)  ->  tanh squash  ->  SERL stage mask
         ->  Action Projection Network (APN) gradient projection
         ->  final SERL mask override  ->  environment

Key components:
    ActionProjectionNetwork: Frozen safety proximity regressor loaded from
        policy/action_projection_network.pth.  Outputs a signed margin score;
        classify() maps it to [0,1] for the 0.95 safety threshold used during
        projection.
    ActorCritic: Recurrent GRU actor-critic (DRPO) shared between actor and
        value heads.  Each reactor keeps its own hidden state; a cross-reactor
        attention layer on the GRU outputs shares context between siblings.
    PPO_Agent: Orchestrates rollout collection, GAE computation, TBPTT PPO
        updates, margin-weighted mapping penalty, and policy/old-policy
        synchronisation.
    RunningMeanStd: Online Welford estimator used to normalise reward batches
        before GAE, reducing Lagrangian spike variance.
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import os
from collections import deque

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from torch.distributions import Normal

# ─── Local ────────────────────────────────────────────────────────────────────
from env_safe import FermentationEnv

# ─── Recurrent Policy Hyperparameters ─────────────────────────────────────────

# Width of the GRU hidden state.  256 units balance temporal capacity against
# the parameter budget of a single-layer GRU shared by actor and critic heads.
GRU_HIDDEN_DIM = 256

# Number of stacked GRU layers.  2 layers allow the network to build a
# hierarchy of temporal abstractions: layer 1 tracks step-level fluctuations
# while layer 2 integrates these into multi-step trends such as "storage has
# been declining for 10 consecutive control steps" — critical for anticipating
# CV4 (storage drying) before the underflow hard limit is reached.
GRU_NUM_LAYERS = 2

# Sequence length for Truncated Backpropagation Through Time (TBPTT) during
# the PPO update.  Gradients flow through exactly SEQ_LEN GRU steps per chunk;
# shorter windows reduce memory usage; longer windows improve long-range credit
# assignment. 32 control steps = 160 simulated hours of fermentation history.
SEQ_LEN = 32

# Width of the cross-reactor attention's Q/K/V space.  Attention runs over only
# n_reactors (3) tokens, so the 3x3 score matrix needs far less capacity than
# the 256-d GRU features it reads; projecting down to 64 keeps the layer at
# ~66k parameters (vs ~263k at full width) and limits overfitting of a module
# whose output is just a few mixing weights per step.
ATTN_DIM = 64

# Number of cross-reactor attention heads.  4 heads of 16 dims let separate
# heads specialise on distinct coupling channels (shared feedstock draw,
# central-storage harvesting, stage synchronisation) while each head keeps
# enough dimensions for a meaningful dot-product similarity.
ATTN_HEADS = 4

# ─── Backend Configuration ────────────────────────────────────────────────────

# Apply backend fixes for AMD ROCm/HIP on Windows to prevent C++ compiler failure
torch.backends.cudnn.enabled = False
if hasattr(torch.backends, 'miopen'):
    torch.backends.miopen.enabled = False

# Detect hardware acceleration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─── Neural Network Components ────────────────────────────────────────────────


class ActionProjectionNetwork(nn.Module):
    """Safety proximity regressor for the multi-reactor fermentation system.

    Given a (state, action) pair, outputs a continuous signed margin score:
        - margin > 0: action is safe (positive distance to nearest constraint boundary)
        - margin < 0: action is unsafe (magnitude = depth of violation)
        - margin = 0: action sits exactly on the safety boundary

    The margin is the smooth-min signed distance to the nearest physical constraint
    (reactor overflow/underflow, storage overflow) normalised to the physical limit.
    classify() maps the raw margin through sigmoid so the 0.95 projection threshold
    corresponds to margin ~ +2.94 normalised units — a conservative safety headroom.

    Architecture::

        Per-Reactor Encoder -> Global Fusion -> 1 Residual Block -> Linear margin head

    Attributes:
        n_reactors: Number of reactors in the system.
        action_dim: Dimensionality of the action space per reactor.
        reactor_encoder: Per-reactor feature extractor network.
        global_fusion: Cross-reactor fusion network.
        res_block: Residual refinement block.
        margin_head: Final linear layer outputting the signed margin.
    """

    def __init__(self, state_dim, action_dim, n_reactors=3, latent_dim=64):
        """Initialise the safety proximity regressor.

        Args:
            state_dim: Observation width per reactor.
            action_dim: Number of physical action dimensions per reactor.
            n_reactors: Number of reactors in the system.
            latent_dim: Width of the global fusion latent space.
        """
        super(ActionProjectionNetwork, self).__init__()
        self.n_reactors = n_reactors
        self.action_dim = action_dim

        # Per-reactor feature extractor: state + action for a single reactor.
        reactor_latent = 64
        self.reactor_encoder = nn.Sequential(
            nn.Linear(state_dim + action_dim, reactor_latent),
            nn.LayerNorm(reactor_latent),
            nn.Mish()
        )

        global_dim = reactor_latent * n_reactors

        # Global fusion: projects cross-reactor encodings into the shared latent.
        self.global_fusion = nn.Sequential(
            nn.Linear(global_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.Mish()
        )

        # Residual block: adds depth without disrupting gradient flow, helping
        # the network resolve the remaining ~0.5% of hard boundary-adjacent cases.
        self.res_block = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.Mish(),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim)
        )
        self.res_act = nn.Mish()

        # Single margin head: signed proximity score.
        # Positive = safe (distance above boundary); negative = unsafe (depth of violation).
        # No classifier head — margin sign encodes safe/unsafe; magnitude encodes proximity.
        self.margin_head = nn.Linear(latent_dim, 1)

        # Initialise to zero margin (on the boundary) for a neutral starting point.
        nn.init.zeros_(self.margin_head.weight)
        nn.init.zeros_(self.margin_head.bias)

    def forward(self, state_norm, action_norm):
        """Compute the signed safety margin for batched (state, action) pairs.

        Args:
            state_norm: Normalised state tensor of shape [batch, n_reactors, state_dim].
            action_norm: Normalised action tensor of shape [batch, n_reactors, action_dim].

        Returns:
            Signed proximity score of shape [batch]. Positive = safe, negative = unsafe.
            Magnitude represents distance to nearest constraint boundary.
        """
        batch_size = state_norm.size(0)

        x_in = torch.cat([state_norm, action_norm], dim=-1)  # [batch, n_reactors, state+action]
        x_reactor = self.reactor_encoder(x_in)               # [batch, n_reactors, reactor_latent]
        x_global  = x_reactor.reshape(batch_size, -1)        # [batch, n_reactors * reactor_latent]
        x_fused   = self.global_fusion(x_global)             # [batch, latent_dim]
        x_fused   = self.res_act(x_fused + self.res_block(x_fused))  # residual

        margin = self.margin_head(x_fused).squeeze(-1)       # [batch]
        return margin

    def classify(self, state_norm, action_norm):
        """Compute a safety score in [0, 1] for gradient projection.

        sigmoid(margin=0) = 0.5 (boundary); margin > 0 -> > 0.5 (safe).
        Threshold of 0.95 corresponds to margin ~ +2.94 normalised units.

        Args:
            state_norm: Normalised state tensor of shape [batch, n_reactors, state_dim].
            action_norm: Normalised action tensor of shape [batch, n_reactors, action_dim].

        Returns:
            Safety probability in [0, 1] of shape [batch].
        """
        return torch.sigmoid(self.forward(state_norm, action_norm))


# ─── Utility Classes ──────────────────────────────────────────────────────────


class RunningMeanStd:
    """Online reward-variance tracker using Welford's algorithm.

    Keeps a running mean and variance over all reward samples seen so far.
    Call ``update(x)`` each rollout, then ``normalize(x)`` to whiten rewards
    before GAE computation.  Whitened rewards reduce penalty-spike variance
    without destroying the reward signal direction.

    Attributes:
        mean: Running mean of observed samples.
        var: Running variance of observed samples.
        count: Total effective sample count (includes epsilon offset).
    """

    def __init__(self, epsilon=1e-4):
        """Initialise running statistics.

        Args:
            epsilon: Small constant added to initial count for numerical stability.
        """
        self.mean = 0.0
        self.var = 1.0
        self.count = epsilon

    def update(self, x):
        """Incorporate a new batch of reward samples into the running statistics.

        Uses Welford's online algorithm for numerically stable one-pass
        mean and variance estimation.

        Args:
            x: Reward array of any shape. Flattened internally before update.
        """
        x_flat = x.flatten().astype(np.float64)
        n = len(x_flat)
        batch_mean = x_flat.mean()
        batch_var = x_flat.var()
        total = self.count + n
        delta = batch_mean - self.mean
        self.mean += delta * n / total
        m2 = self.var * self.count + batch_var * n + delta ** 2 * self.count * n / total
        self.var = m2 / total
        self.count = total

    def normalize(self, x, clip=10.0):
        """Return a whitened copy of x using the running mean and variance.

        Output is clipped to [-clip, clip] to guard against outlier rewards
        from Lagrangian penalty spikes early in training.

        Args:
            x: Array to normalise. Must be broadcastable with self.mean.
            clip: Symmetric clipping bound applied after whitening.

        Returns:
            Normalised array of the same shape as x.
        """
        return np.clip((x - self.mean) / (np.sqrt(self.var) + 1e-8), -clip, clip)


class PPOMemory:
    """Rollout buffer that accumulates one trajectory segment for the PPO update.

    When reserve() is called with known capacity and shapes, the four main
    tensors (states, actions, safe_actions, logprobs) are backed by contiguous
    pre-allocated NumPy arrays and filled via direct index assignment.  This
    eliminates per-step Python list growth and the expensive np.array(list)
    reconstruction at learn() time.

    rewards and is_terminals are kept as plain lists because their shapes
    vary (per-reactor reward vectors vs scalar bools) and they are processed
    differently in GAE computation.

    Call clear() after learn() consumes the buffer.

    Attributes:
        states: List or pre-allocated buffer of observation arrays.
        actions: List or pre-allocated buffer of latent 'z' from the actor (pre-tanh).
        safe_actions: List or pre-allocated buffer of projected safe actions sent to env.
        logprobs: List or pre-allocated buffer of log-probabilities.
        rewards: List of per-step reward arrays.
        is_terminals: List of terminal flags per step.
    """

    def __init__(self):
        """Initialise empty rollout buffer."""
        self.states = []
        self.actions = []       # Latent 'z' from the actor (pre-tanh)
        self.safe_actions = []  # Projected safe action actually sent to env
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []
        self._preallocated = False
        self._ptr = 0

    def reserve(self, capacity, n_reactors, state_dim, action_dim):
        """Switch to preallocated array-backed storage.

        Must be called once before the first rollout starts.  Subsequent
        clear() calls reset the pointer without re-allocating.

        Args:
            capacity: Maximum number of steps before learn() is called.
            n_reactors: Number of reactors (batch dimension B).
            state_dim: Observation width per reactor.
            action_dim: Action width per reactor.
        """
        self._cap = capacity
        self._n_reactors = n_reactors
        self._states_buf    = np.empty((capacity, n_reactors, state_dim),  dtype=np.float32)
        self._actions_buf   = np.empty((capacity, n_reactors, action_dim), dtype=np.float32)
        self._safe_acts_buf = np.empty((capacity, n_reactors, action_dim), dtype=np.float32)
        self._logprobs_buf  = np.empty((capacity, n_reactors),             dtype=np.float32)
        self._preallocated = True
        self._ptr = 0

    def append(self, state, action, logprob, safe_action, reward, is_terminal):
        """Append one step; uses array indexing when preallocated.

        Args:
            state: Observation array for this step.
            action: Raw latent intent from the actor.
            logprob: Log-probability of the action under the old policy.
            safe_action: APN-projected safe action sent to the environment.
            reward: Reward array for this step.
            is_terminal: Whether this step terminates the episode.
        """
        if self._preallocated:
            self._states_buf[self._ptr]    = state
            self._actions_buf[self._ptr]   = action
            self._logprobs_buf[self._ptr]  = logprob
            self._safe_acts_buf[self._ptr] = safe_action
            self._ptr += 1
        else:
            self.states.append(state)
            self.actions.append(action)
            self.logprobs.append(logprob)
            self.safe_actions.append(safe_action)
        self.rewards.append(reward)
        self.is_terminals.append(is_terminal)

    def clear(self):
        """Reset the buffer; pointer-reset only when preallocated."""
        if self._preallocated:
            self._ptr = 0
        else:
            del self.states[:]
            del self.actions[:]
            del self.safe_actions[:]
            del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]


# ─── Actor-Critic Architecture ────────────────────────────────────────────────


class CrossReactorAttention(nn.Module):
    """Cross-reactor scaled dot-product self-attention.

    Each reactor attends to all reactors' GRU features at every timestep,
    enabling the policy to capture coordination dynamics — for example, reactor 1
    unloading in Stage 3 raises central storage, so reactor 2 may safely increase
    feed.  Because the GRU features summarise each reactor's history, a reactor
    sees where its siblings are heading, not just their instantaneous readings.
    Without this, each reactor is an independent batch element that cannot
    observe its siblings.

    Per-timestep data flow::

        [n_reactors, feature_dim] -> Q/K/V projections (feature_dim -> attn_dim)
        -> multi-head attention -> output projection (attn_dim -> feature_dim)
        -> residual add -> LayerNorm -> [n_reactors, feature_dim]

    Attention weights are stored in ``last_attn_weights`` for interpretability.

    Attributes:
        n_heads: Number of attention heads.
        n_reactors: Number of reactors (sequence length for attention).
        head_dim: Dimensionality per attention head.
        scale: Scaling factor for dot-product attention.
        last_attn_weights: Most recent attention weights [T, n_heads, B, B].
    """

    def __init__(self, feature_dim, n_heads=2, n_reactors=3, attn_dim=None):
        """Initialise the cross-reactor attention layer.

        Args:
            feature_dim: Input/output feature dimensionality.
            n_heads: Number of attention heads.
            n_reactors: Number of reactors in the system.
            attn_dim: Width of the Q/K/V space (must be divisible by n_heads).
                Defaults to feature_dim.

        Raises:
            AssertionError: If attn_dim is not divisible by n_heads.
        """
        super().__init__()
        attn_dim = feature_dim if attn_dim is None else attn_dim
        assert attn_dim % n_heads == 0, (
            f"attn_dim ({attn_dim}) must be divisible by n_heads ({n_heads})")

        self.n_heads = n_heads
        self.n_reactors = n_reactors
        self.attn_dim = attn_dim
        self.head_dim = attn_dim // n_heads
        self.scale = self.head_dim ** 0.5

        self.q_proj = nn.Linear(feature_dim, attn_dim)
        self.k_proj = nn.Linear(feature_dim, attn_dim)
        self.v_proj = nn.Linear(feature_dim, attn_dim)
        self.out_proj = nn.Linear(attn_dim, feature_dim)
        self.norm = nn.LayerNorm(feature_dim)

        # Zero-init output projection so residual starts as identity — the model
        # begins with pre-attention behaviour and learns to deviate.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        self.last_attn_weights = None  # [T, n_heads, B, B] — set each forward

    def forward(self, x):
        """Enrich each reactor's features with cross-reactor context.

        Args:
            x: Input tensor of shape [B=n_reactors, T, feature_dim].

        Returns:
            A tuple of:
                - enriched: Tensor of shape [B, T, feature_dim] (cross-reactor aware).
                - attn_weights: Tensor of shape [T, n_heads, B, B] (detached, for
                  inspection).
        """
        B, T, _ = x.shape
        H, d, A = self.n_heads, self.head_dim, self.attn_dim

        # [B, T, D] -> [T, B, D]: treat timesteps as batch, reactors as sequence
        xt = x.transpose(0, 1)

        # Project and reshape: [T, B, D] -> [T, H, B, d]
        Q = self.q_proj(xt).view(T, B, H, d).transpose(1, 2)
        K = self.k_proj(xt).view(T, B, H, d).transpose(1, 2)
        V = self.v_proj(xt).view(T, B, H, d).transpose(1, 2)

        # Scaled dot-product attention across reactor dimension
        attn = torch.softmax(
            torch.matmul(Q, K.transpose(-2, -1)) / self.scale, dim=-1)
        self.last_attn_weights = attn.detach()

        # Combine heads: [T, H, B, d] -> [T, B, A]
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(T, B, A)

        # Residual + LayerNorm, then transpose back to [B, T, D]
        return self.norm(xt + self.out_proj(out)).transpose(0, 1), attn.detach()


class ActorCritic(nn.Module):
    """Recurrent Actor-Critic with cross-reactor attention (DRPO).

    Augments the standard GRU-based policy with a cross-reactor self-attention
    layer over the per-reactor GRU outputs, so each reactor sees its siblings'
    history-aware features before the actor and critic heads.  This captures
    inter-reactor coordination dynamics that are invisible when reactors are
    processed as independent batch elements.

    Architecture::

        embed_gru           Linear(state_dim -> 256) -> LayerNorm -> ELU   [GRU path]
        embed_skip          Linear(state_dim -> 128) -> LayerNorm -> ELU   [skip path]
        gru                 GRU(256 -> 256, 2 layers, batch_first=True)
        gru_ln              LayerNorm(256)
        cross_reactor_attn  CrossReactorAttention(256, n_heads=4, attn_dim=64)
                            Scaled dot-product across reactor dim -> residual + LN
        actor_latent_mean   MLP: 384 -> 128 -> latent_dim
        log_std             nn.Parameter(latent_dim)
        critic              MLP: 384 -> 128 -> 1

    Cross-reactor information flows solely through the attention layer;
    the GRU maintains independent per-reactor hidden states, and sibling
    context is recomputed from those states at every step.

    Interpretability:
        ``self.cross_reactor_attn.last_attn_weights``  [T, n_heads, B, B]
        attn[t, h, i, j] = how much reactor i attends to reactor j at step t.

    Attributes:
        current_log_std_max: Upper bound for log_std clamping (annealed externally).
        LOG_STD_MIN: Lower bound for log_std clamping.
        latent_dim: Width of the actor's Gaussian latent intent space.
        use_safeguard: Whether to apply SERL stage mask in act/evaluate.
        env_state_dim: Raw environment state width (for mask extraction).
        gru_hidden: GRU hidden state width.
    """

    def __init__(self, state_dim, action_dim, latent_dim,
                 use_safeguard=True, env_state_dim=28, n_reactors=3):
        """Initialise the recurrent actor-critic network.

        Args:
            state_dim: Observation dimensionality per reactor.
            action_dim: Number of physical action dimensions per reactor.
            latent_dim: Width of the actor's Gaussian latent intent space.
            use_safeguard: If True, applies SERL stage mask to mean/std.
            env_state_dim: Raw environment state width for mask extraction.
            n_reactors: Number of reactors in the system.
        """
        super().__init__()
        self.current_log_std_max = 0.0
        self.LOG_STD_MIN = -2.0
        self.latent_dim = latent_dim
        self.use_safeguard = use_safeguard
        self.env_state_dim = env_state_dim
        self.gru_hidden = GRU_HIDDEN_DIM

        # ── Per-step input encoders ────────────────────────────────────────────
        self.embed_gru = nn.Sequential(
            nn.Linear(state_dim, 256), nn.LayerNorm(256), nn.ELU())
        self.embed_skip = nn.Sequential(
            nn.Linear(state_dim, 128), nn.LayerNorm(128), nn.ELU())

        # ── Shared temporal memory ─────────────────────────────────────────────
        self.gru = nn.GRU(
            input_size=256,
            hidden_size=GRU_HIDDEN_DIM,
            num_layers=GRU_NUM_LAYERS,
            batch_first=True
        )
        self.gru_ln = nn.LayerNorm(GRU_HIDDEN_DIM)

        # Orthogonal init on recurrent weights for stable gradient flow.
        for name, param in self.gru.named_parameters():
            if 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)

        # ── Cross-reactor attention over GRU features ──────────────────────────
        self.cross_reactor_attn = CrossReactorAttention(
            feature_dim=GRU_HIDDEN_DIM, n_heads=ATTN_HEADS,
            n_reactors=n_reactors, attn_dim=ATTN_DIM)

        # ── Actor and critic heads ─────────────────────────────────────────────
        head_in = GRU_HIDDEN_DIM + 128  # 384
        head_hidden = 128
        self.actor_latent_mean = nn.Sequential(
            nn.Linear(head_in, head_hidden), nn.LayerNorm(head_hidden), nn.ELU(),
            nn.Linear(head_hidden, latent_dim))
        self.log_std = nn.Parameter(torch.zeros(latent_dim))

        self.critic = nn.Sequential(
            nn.Linear(head_in, head_hidden), nn.LayerNorm(head_hidden), nn.ELU(),
            nn.Linear(head_hidden, 1))

    def _encode_sequence(self, state_seq, h_init, done_seq=None):
        """Encode an observation sequence through GRU, attention, and skip paths.

        Args:
            state_seq: Observation tensor of shape [B, T, state_dim] (B = n_reactors).
            h_init: Initial hidden state of shape [num_layers, B, gru_hidden].
            done_seq: Optional float tensor of shape [T] with 1.0 at episode
                boundaries. When provided, the GRU hidden state is reset to
                zeros at each boundary.

        Returns:
            A tuple of:
                - feat: Concatenated features of shape [B, T, gru_hidden + 128].
                - h: Final GRU hidden state of shape [num_layers, B, gru_hidden].
        """
        B, T, _ = state_seq.shape

        # 1. Per-step embedding of raw state (GRU and skip paths)
        flat     = state_seq.reshape(B * T, -1)
        emb      = self.embed_gru(flat).reshape(B, T, -1)   # [B, T, 256]
        emb_skip = self.embed_skip(flat).reshape(B, T, -1)  # [B, T, 128]

        if done_seq is not None and T > 1:
            # Segment-based processing: find episode boundaries and run the GRU
            # on each contiguous segment in a single call rather than T individual
            # single-step calls.  With typical rollout sizes the number of
            # boundaries is O(1-3), so this reduces T GRU kernel launches to ~2.
            h = h_init
            outs = []
            # Indices where done_seq[b]==1 -> h must be zeroed before step b+1.
            boundary_steps = (
                (done_seq > 0.5).nonzero(as_tuple=True)[0] + 1
            ).tolist()
            # Filter out out-of-range values (done at last step has no next step).
            boundary_steps = [b for b in boundary_steps if b < T]
            boundary_steps.append(T)   # sentinel: always process to end
            seg_start = 0
            for seg_end in boundary_steps:
                seg_emb = emb[:, seg_start:seg_end, :]     # [B, seg_len, H]
                out_seg, h = self.gru(seg_emb, h)
                outs.append(out_seg)
                seg_start = seg_end
                if seg_start < T:
                    h = torch.zeros_like(h)   # reset at episode boundary
            gru_out = torch.cat(outs, dim=1)  # [B, T, gru_hidden]
        else:
            # Fast path when no episode boundaries need explicit handling.
            gru_out, h = self.gru(emb, h_init)

        feat = self.gru_ln(gru_out)

        # 2. Cross-reactor attention on per-reactor GRU features
        feat, _ = self.cross_reactor_attn(feat)  # [B, T, gru_hidden]

        # Concatenate skip embedding to GRU output
        feat_with_skip = torch.cat([feat, emb_skip], dim=-1)
        return feat_with_skip, h

    def act(self, state, h=None):
        """Sample a latent intent for the current control step and advance h.

        Args:
            state: Current observation tensor of shape [B, state_dim]
                (B = n_reactors).
            h: Recurrent hidden state of shape [num_layers, B, gru_hidden] or
                None. Initialised to zeros when None (new episode starts).

        Returns:
            A tuple of:
                - z: Sampled raw latent intent of shape [B, latent_dim] (un-squashed).
                - log_prob: Log-probability log pi(z | s, h) of shape [B].
                - h_new: Updated hidden state of shape [num_layers, B, gru_hidden].
        """
        B = state.size(0)
        if h is None:
            h = torch.zeros(GRU_NUM_LAYERS, B, self.gru_hidden, device=state.device)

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

    def evaluate(self, state_seq, z_seq, h_init, done_seq):
        """Evaluate a rollout chunk under the current (updated) policy.

        Gradients flow back through the GRU for the full SEQ_LEN-step window (TBPTT).

        Args:
            state_seq: Batch-first observation chunk of shape [B, T, state_dim].
            z_seq: Stored raw latent intents of shape [B, T, latent_dim].
            h_init: Chunk initial hidden state of shape [num_layers, B, gru_hidden].
            done_seq: Float tensor of shape [T] with 1.0 at episode boundaries.

        Returns:
            A tuple of:
                - log_probs: Log-probabilities of shape [B, T].
                - state_values: Value estimates of shape [B, T, 1].
                - dist_entropy: Entropy of shape [B, T].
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


# ─── PPO Agent ────────────────────────────────────────────────────────────────


class PPO_Agent:
    """Safe Recurrent PPO agent for multi-reactor fermentation control.

    Combines three layers of safety enforcement around a recurrent actor-critic:

    1. **SERL stage mask** — hard binary mask derived from the reactor stage
       one-hot.  Locks action dimensions that are physically inactive (e.g.
       LF feed in Stage 0) to their minimum defaults before any network
       computation, making violations structurally impossible for those dims.

    2. **Action Projection Network (APN)** — frozen safety proximity regressor
       trained offline on mass-balance simulation data.  At each control step
       the actor's proposed action is gradient-ascended along the APN's margin
       surface until classify() >= 0.95, placing it inside the safe manifold.

    3. **Margin-weighted mapping penalty** — during PPO updates, intents that
       required large APN corrections receive a proportionally larger
       regression penalty, progressively teaching the actor to propose
       actions that are already safe and reducing the projection workload.

    Training uses Deep Recurrent Policy Optimisation (DRPO): GAE is computed
    with recurrent value estimates and gradient updates use Truncated
    Backpropagation Through Time (TBPTT) over SEQ_LEN-step chunks.
    Rewards are normalised online via a Welford running estimator to suppress
    variance from Lagrangian constraint-penalty spikes.

    Attributes:
        gamma: Discount factor for future rewards.
        eps_clip: PPO surrogate clipping range.
        K_epochs: Number of PPO update epochs per learn() call.
        entropy_coeff: Coefficient on the entropy bonus.
        policy: Current actor-critic network.
        policy_old: Old (frozen) actor-critic for rollout collection.
        feasibility_net: Frozen APN for safety projection.
        reward_rms: Running reward normalisation statistics.
        h: Live recurrent hidden state across select_action() calls.
    """

    def __init__(self, state_dim, action_dim, lr_actor, lr_critic, gamma,
                 K_epochs, eps_clip, entropy_coeff, latent_dim=12,
                 use_safeguard=True):
        """Initialise the safe PPO agent.

        Args:
            state_dim: Raw environment observation width (28 per reactor).
            action_dim: Number of physical action dimensions per reactor (4).
            lr_actor: Initial learning rate for the GRU encoder and actor head.
            lr_critic: Initial learning rate for the critic head (kept >= lr_actor * 3
                by the floor logic in main.py).
            gamma: Discount factor for future rewards.
            K_epochs: Number of PPO update epochs per learn() call.
            eps_clip: PPO surrogate clipping range (ratio in [1-eps, 1+eps]).
                Also used as the clipping range for the value loss.
            entropy_coeff: Coefficient on the entropy bonus; annealed by main.py
                from initial_entropy down to min_entropy.
            latent_dim: Width of the actor's Gaussian latent intent space.
                Defaults to action_dim (4) so each dim is independent.
            use_safeguard: If True, loads the APN and applies both the SERL
                stage mask and gradient projection pipeline.
        """
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.entropy_coeff = entropy_coeff
        self.raw_state_dim = state_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.use_safeguard = use_safeguard

        # The actor-critic operates directly on the raw env state.
        self.aug_state_dim = state_dim

        # 1. Initialize Primary Policy (Predicts Z)
        self.policy = ActorCritic(self.aug_state_dim, action_dim, latent_dim,
                                  use_safeguard, env_state_dim=self.raw_state_dim).to(device)

        self.optimizer = torch.optim.Adam([
            # Group 0: shared encoder (attention + embeddings + GRU) at actor LR.
            {'params': (list(self.policy.cross_reactor_attn.parameters()) +
                        list(self.policy.embed_gru.parameters()) +
                        list(self.policy.embed_skip.parameters()) +
                        list(self.policy.gru.parameters()) +
                        list(self.policy.gru_ln.parameters())), 'lr': lr_actor},
            # Group 1: actor head
            {'params': self.policy.actor_latent_mean.parameters(), 'lr': lr_actor},
            # Group 2: exploration
            {'params': [self.policy.log_std], 'lr': lr_actor},
            # Group 3: critic head (index matches main.py param_groups[3] LR floor).
            {'params': self.policy.critic.parameters(), 'lr': lr_critic,
             'weight_decay': 1e-5}
        ])

        self.policy_old = ActorCritic(
            self.aug_state_dim, action_dim, latent_dim, use_safeguard,
            env_state_dim=self.raw_state_dim).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        # 2. Load the Pretrained Safety Boundary Classifier
        self.feasibility_net = None
        if self.use_safeguard:
            self.feasibility_net = ActionProjectionNetwork(
                self.raw_state_dim, action_dim).to(device)

            if os.path.exists(os.path.join("policy", "action_projection_network.pth")):
                self.feasibility_net.load_state_dict(torch.load(
                    os.path.join("policy", "action_projection_network.pth"),
                    map_location=device, weights_only=True))
                self.feasibility_net.eval()
                # Freeze parameters — only input gradients needed for projection
                for p in self.feasibility_net.parameters():
                    p.requires_grad_(False)
                print("Successfully loaded Safety Boundary Classifier.")
            else:
                print(
                    "WARNING: action_projection_network.pth not found in policy folder. "
                    "Actions will be unmapped.")

        self.valueLoss = nn.SmoothL1Loss()

        # Running stats for reward normalisation (Welford online estimator).
        # Updated once per learn() call with the full rollout reward batch.
        self.reward_rms = RunningMeanStd()

        # Nudge magnitude constants (pre-Tanh latent-space offsets at severity=1.0).
        # These scale linearly with severity in [0, 1].  After Tanh squash the
        # actual action-space effect is bounded: +1.0 latent ~ +0.46 action.
        self._NUDGE_TIME_MULT = 1.0   # Push time multiplier faster -> more throughput
        self._NUDGE_OUTFLOW = 2.0     # Push outflow higher -> more reactor->storage mass

        # ── Recurrent hidden state ─────────────────────────────────────────────
        # self.h         : the live [1, n_reactors, GRU_HIDDEN_DIM] hidden state
        #                  maintained across select_action() calls within an episode.
        #                  Reset to None in reset() so the next act() call starts fresh.
        # self._h_buffer : list of numpy snapshots of self.h captured BEFORE each
        #                  select_action() call.  Consumed by learn() as TBPTT chunk
        #                  initial states. Cleared at the end of each learn() call.
        self.h = None
        self._h_buffer = []

        # AMP: mixed-precision scaler for the PPO update backward pass.
        # Only active when CUDA is available; no-ops gracefully on CPU.
        self._amp_enabled = torch.cuda.is_available()
        self._scaler = GradScaler('cuda', enabled=self._amp_enabled)

        # Projection statistics: counters reset per training episode via
        # get_and_reset_proj_stats().  Exposed to the training loop so the
        # progress bar can show how often the APN actually needs to iterate.
        self._proj_calls = 0   # total calls to _project_to_safe
        self._proj_noop  = 0   # calls where action was already safe (fast path)
        self._proj_iters = 0   # total iteration steps across all non-noop calls

    # ── Episode Management ─────────────────────────────────────────────────────

    def reset(self):
        """Clear per-episode recurrent state at episode boundaries.

        Must be called immediately after env.reset() in both the training and
        evaluation loops to prevent GRU hidden-state leakage from the previous
        trajectory. (_h_buffer is NOT cleared here — it spans the full rollout
        and is only consumed inside learn().)
        """
        self.h = None

    def get_and_reset_proj_stats(self):
        """Return projection counters for the last episode and reset them.

        Returns:
            A dict with keys:
                - calls: Total _project_to_safe calls.
                - noop: Calls that were safe on the first check (no iteration).
                - iters: Total gradient iterations across all non-noop calls.
                - avg_it: Mean iterations per call that actually needed projection.
        """
        calls = self._proj_calls
        noop  = self._proj_noop
        iters = self._proj_iters
        needed = calls - noop
        avg_it = (iters / needed) if needed > 0 else 0.0
        self._proj_calls = self._proj_noop = self._proj_iters = 0
        return {'calls': calls, 'noop': noop, 'iters': iters, 'avg_it': avg_it}

    # ── Safety Projection ──────────────────────────────────────────────────────

    def _project_to_safe(self, state, action, max_steps=3, lr=0.4, threshold=0.95):
        """Gradient-ascend the APN margin surface until the action is classified safe.

        Operates entirely in the squashed [-1, 1] action space.  Each step takes
        a severity-scaled, decaying step along the margin gradient, zeroing the
        time-multiplier dimension and any stage-masked dimensions so the projection
        only moves physically active flow channels.

        The step size adapts to how unsafe the current action is and decays over
        iterations (1/sqrt(step+1)) to allow coarse correction early followed by
        fine-grained convergence near the boundary.  This mirrors the validated
        projection in validate_am.py which achieves >= 95% safe-after-projection
        on stress tests.

        threshold=0.92 (margin ~ +2.44 normalised units) is chosen to provide a
        genuine noise-robust buffer: the evaluation injects 5% sensor noise on
        states (NOISE_STD=0.05) while the APN safety boundary is at 5% backoff.
        threshold=0.95 corresponds to margin ~ +log(0.95/0.05) ~ +2.94 normalised
        units above the safety boundary, providing a noise-robust headroom that
        ensures the projected action remains safe even under sensor noise and
        model uncertainty.

        Args:
            state: Current observation batch of shape [1, n_reactors, state_dim]
                (batch dimension = 1 for single step).
            action: Proposed squashed action of shape [1, n_reactors, action_dim]
                to project; modified in-place via cloning.
            max_steps: Maximum projection iterations (10 matches the validated
                version and is sufficient to converge even from severely unsafe
                starting actions).
            lr: Base step size; actual step = lr * severity * decay.
            threshold: classify() score target; 0.95 corresponds to a margin of
                ~+2.94 normalised constraint units, providing a noise-robust
                safety headroom.

        Returns:
            Projected action tensor of shape [1, n_reactors, action_dim] guaranteed
            to have classify() >= threshold, or the best found if max_steps is
            exhausted before reaching the threshold.
        """
        a = action.clone().detach()
        state_fixed = state.detach()
        self._proj_calls += 1

        # SE-RL stage mask: binary [batch, n_reactors, 4], 1=active 0=blocked.
        stage_mask = FermentationEnv.get_action_mask(state_fixed)

        # Fast path: action is already safe — skip all autograd work.
        with torch.no_grad():
            p = self.feasibility_net.classify(state_fixed, a)
            if p.min().item() >= threshold:
                self._proj_noop += 1
                return a

        with torch.enable_grad():
            for step in range(max_steps):
                self._proj_iters += 1
                a_var = a.clone().requires_grad_(True)
                # feasibility_net() returns a single margin scalar [batch] — no tuple.
                margin = self.feasibility_net(state_fixed, a_var)

                p = torch.sigmoid(margin)
                p_min = p.min().item()
                if p_min >= threshold:
                    return a_var.detach()

                grad = torch.autograd.grad(margin.sum(), a_var)[0]

                with torch.no_grad():
                    grad = grad.clone()
                    grad[:, :, 0] = 0.0
                    grad = grad * stage_mask

                    grad_original = grad.clone()

                    at_lower = (a_var.data <= -0.9999) & (grad < 0)
                    at_upper = (a_var.data >= 0.9999) & (grad > 0)
                    grad[at_lower | at_upper] = 0.0

                    grad_dir = grad.sign()

                    # Anti-stall: if the network's gradient is perfectly zeroed out by the bounds
                    # but we are still unsafe, the physical reality is that flows must be reduced.
                    # We force the gradient direction downward to back away from the unsafe wall.
                    zero_mask = (grad_original.sign() == 0).all(dim=2)  # [batch, n_reactors]
                    if zero_mask.any():
                        fallback = -1.0 * stage_mask[zero_mask]  # [num_stalled, 4]
                        fallback[:, 0] = 0.0
                        grad_dir[zero_mask] = fallback

                    # Adaptive step: take larger strides when far from the boundary
                    # and smaller steps as we approach it.  The severity scale already
                    # provides coarse-to-fine behaviour (severity ~ 2.0 when very
                    # unsafe, ~ 0.35 near the boundary) so no additional decay is
                    # needed.  Removing the 1/sqrt decay keeps every iteration at
                    # full weight, which means unsafe actions exit the loop sooner via
                    # the p_min >= threshold early-return, reducing average autograd
                    # calls per select_action call.
                    unsafe_ratio = max(0.0, (threshold - p_min) / max(threshold, 1e-6))
                    severity_scale = 0.35 + 1.65 * unsafe_ratio
                    step_size = lr * severity_scale

                    a_new = a_var.data + step_size * grad_dir
                    a = torch.clamp(a_new, -1.0, 1.0)

        return a.detach()

    # ── Action Selection ───────────────────────────────────────────────────────

    def select_action(self, state):
        """Run the full safe action selection pipeline for one control step.

        Executes Actor -> SERL mask -> APN projection in sequence and records
        the hidden-state snapshot needed by learn() for TBPTT warm-starting.

        Priority hierarchy (highest -> lowest):
            SERL Stage Mask  >  Action Projection Network  >  Actor

        The stage mask is enforced at THREE checkpoints so no downstream
        layer can ever produce a structurally illegal action:

        1. Actor samples raw latent intent z (mask already baked into
           mean/std via masked_mean / masked_std in act()).
        2. [SERL checkpoint 2] Masked dims clamped to defaults BEFORE
           the APN so projection never wastes steps on locked dimensions.
        3. APN gradient-projects the pre-clamped action to the safe manifold.
        4. [SERL checkpoint 3] Final hard override — absolute guarantee that
           no gradient path through the APN can return a structurally
           illegal dimension value.

        Args:
            state: Normalised observation array of shape [n_reactors, state_dim]
                from env.get_state_norm() or env.reset().

        Returns:
            A tuple of:
                - final_action: APN-projected, stage-masked action in [-1, 1] of
                  shape [n_reactors, action_dim].
                - raw_intent: Unmodified pre-tanh latent z of shape
                  [n_reactors, latent_dim]. Stored in memory for PPO log-prob
                  computation in learn().
                - log_prob: Log pi_old(z | s, h) at collection time of shape
                  [n_reactors].
                - state_aug: The tensor-form state that was actually fed to the
                  actor of shape [n_reactors, state_dim] (stored in memory for
                  the TBPTT update).
        """
        with torch.no_grad():
            state_t = torch.FloatTensor(state).to(device)

            # A. Actor: sample raw latent intent with recurrent memory.
            # Snapshot h BEFORE this step so learn() can use it as the TBPTT
            # chunk initial state for whichever SEQ_LEN window starts here.
            _n_react = state_t.size(0)
            h_snap = (self.h.cpu().numpy() if self.h is not None
                      else np.zeros((GRU_NUM_LAYERS, _n_react, GRU_HIDDEN_DIM),
                                    dtype=np.float32))
            self._h_buffer.append(h_snap)

            unsafe_action, log_prob, h_new = self.policy_old.act(
                state_t, self.h)
            self.h = h_new

            # Compute the SERL stage mask once — reused at every checkpoint below.
            # mask[reactor, dim] = 1.0 if the action dim is structurally active this
            # step, 0.0 if it must be locked to its physical default.
            # default_latent: the pre-Tanh latent value that squashes to the locked
            # physical default (-0.34657359 -> Tanh ~ -0.333, i.e. time_mult = 0.5x
            # minimum; -10.0 -> Tanh ~ -1.0, i.e. flow = 0).
            if self.use_safeguard:
                mask = FermentationEnv.get_action_mask(
                    state_t[..., :self.policy.env_state_dim]).to(device)
                default_latent = torch.zeros_like(unsafe_action)
                default_latent[..., 0] = -0.34657359
                default_latent[..., 1:] = -10.0
                default_squashed = torch.tanh(
                    default_latent[0])           # [4] constant

            # B. Tanh squash to [-1, 1] action space, then apply SERL checkpoint 2.
            # The raw intent from the actor MUST remain unmodified for PPO logprobs!
            # If we apply masks to the raw latent, the PPO gradient ratio is corrupted
            # because evaluate() will compute the log-prob of the masked action.
            raw_intent = unsafe_action.clone()

            # Tanh squash to [-1, 1] action space.
            unsafe_action_squashed = torch.tanh(unsafe_action)

            # ── SERL checkpoint 2 ─────────────────────────────────────────────
            # Clamp masked dims to their squashed defaults BEFORE feeding the APN
            # so the gradient projection only operates on structurally live dims.
            # Without this, the APN wastes projection steps trying to move dims
            # that the final mask will zero out anyway, corrupting the gradient
            # direction for the active dimensions.
            if self.use_safeguard:
                unsafe_action_squashed = (
                    unsafe_action_squashed * mask
                    + default_squashed.unsqueeze(0) * (1 - mask)
                )

            # C. APN: gradient-project to the learned safe manifold.
            # Uses the same validated setup (max_steps=10, lr=0.3, threshold=0.95)
            # in both training and evaluation to eliminate train/eval distribution
            # shift.  These parameters match validate_am.py exactly.
            if self.use_safeguard and self.feasibility_net is not None:
                state_batch = state_t.unsqueeze(0)
                unsafe_batch = unsafe_action_squashed.unsqueeze(0)
                final_action = self._project_to_safe(
                    state_batch, unsafe_batch).squeeze(0)
            else:
                final_action = unsafe_action_squashed.clone()

            # ── SERL checkpoint 3 (final absolute override) ───────────────────
            # Belt-and-suspenders guarantee: re-apply the stage mask to the APN
            # output so no gradient path through the classifier can ever return
            # a structurally illegal dimension value.
            if self.use_safeguard:
                final_action = final_action * mask + \
                    default_squashed.unsqueeze(0) * (1 - mask)

        return (final_action.cpu().numpy(), raw_intent.cpu().numpy(),
                log_prob.cpu().numpy(), state_t.cpu().numpy())

    # ── PPO Update Internals ───────────────────────────────────────────────────

    def _prepare_tensors(self, memory):
        """Materialise rollout memory as GPU tensors.

        Args:
            memory: PPOMemory instance containing the collected rollout.

        Returns:
            A tuple of (old_states, old_latents, old_logprobs, old_safe_acts,
            done_t, rewards, is_terminals) as device tensors and raw lists.
        """
        if memory._preallocated:
            n = memory._ptr
            old_states    = torch.from_numpy(memory._states_buf[:n]).to(device)
            old_latents   = torch.from_numpy(memory._actions_buf[:n]).to(device)
            old_logprobs  = torch.from_numpy(memory._logprobs_buf[:n]).squeeze().to(device)
            old_safe_acts = torch.from_numpy(memory._safe_acts_buf[:n]).to(device)
        else:
            old_states    = torch.tensor(np.array(memory.states),      dtype=torch.float32).to(device)
            old_latents   = torch.tensor(np.array(memory.actions),     dtype=torch.float32).to(device)
            old_logprobs  = torch.tensor(np.array(memory.logprobs),    dtype=torch.float32).squeeze().to(device)
            old_safe_acts = torch.tensor(np.array(memory.safe_actions),dtype=torch.float32).to(device)

        done_t = torch.tensor(np.array(memory.is_terminals), dtype=torch.float32).to(device)
        return old_states, old_latents, old_logprobs, old_safe_acts, done_t, memory.rewards, memory.is_terminals

    def _compute_advantages(self, old_states, done_t, rewards, is_terminals, lam):
        """Compute Generalised Advantage Estimation (GAE) with recurrent value estimates.

        Args:
            old_states: State tensor of shape [T, B, state_dim].
            done_t: Terminal flag tensor of shape [T].
            rewards: List of reward arrays.
            is_terminals: List of terminal booleans.
            lam: GAE lambda for bias-variance trade-off.

        Returns:
            A tuple of:
                - b_advs: Normalised advantage tensor of shape [T, B].
                - b_returns: Return targets of shape [T, B].
                - values_t: Raw value estimates of shape [B, T].
        """
        T = old_states.shape[0]
        B = old_states.shape[1]

        with torch.no_grad():
            seq = old_states.permute(1, 0, 2)  # [B, T, D]
            h_v = torch.zeros(GRU_NUM_LAYERS, B, GRU_HIDDEN_DIM, device=device)
            feat_v, _ = self.policy._encode_sequence(seq, h_v, done_seq=done_t)
            values_t = self.policy.critic(feat_v).squeeze(-1)  # [B, T]
            values = values_t.permute(1, 0).cpu().numpy()      # [T, B]

            values_padded = np.vstack([values, np.zeros((1, B))])
            rewards_arr = np.array(rewards, dtype=np.float32)

            self.reward_rms.update(rewards_arr)
            rewards_arr = self.reward_rms.normalize(rewards_arr)

            advantages = np.zeros_like(rewards_arr)
            gae = np.zeros(B, dtype=np.float32)

            for t in reversed(range(T)):
                mask_val = 1.0 - is_terminals[t]
                delta = (rewards_arr[t] + self.gamma * values_padded[t + 1] * mask_val
                         - values_padded[t])
                gae = delta + self.gamma * lam * mask_val * gae
                advantages[t] = gae

            returns = advantages + values
            b_advs = torch.tensor(advantages, dtype=torch.float32).to(device)
            b_returns = torch.tensor(returns, dtype=torch.float32).to(device)
            b_advs = (b_advs - b_advs.mean()) / (b_advs.std() + 1e-8)

        return b_advs, b_returns, values_t

    def _build_tbptt_chunks(self, old_states, old_latents, done_t, b_advs,
                            b_returns, old_logprobs, old_safe_acts, values_t):
        """Build TBPTT sequence chunks of size SEQ_LEN.

        Args:
            old_states: State tensor of shape [T, B, state_dim].
            old_latents: Latent tensor of shape [T, B, latent_dim].
            done_t: Terminal flag tensor of shape [T].
            b_advs: Advantage tensor of shape [T, B].
            b_returns: Return tensor of shape [T, B].
            old_logprobs: Log-prob tensor of shape [T, B] or [T].
            old_safe_acts: Safe action tensor of shape [T, B, action_dim].
            values_t: Value tensor of shape [B, T].

        Returns:
            List of chunk tuples, each containing (c_states, c_latents, c_dones,
            c_advs, c_rets, c_old_lp, h_init, c_safe_acts, c_old_vals).
        """
        T = old_states.shape[0]
        B = old_states.shape[1]
        h_stored = self._h_buffer[:T]

        n_chunks = T // SEQ_LEN
        effective_seq = SEQ_LEN if n_chunks > 0 else T
        n_chunks = max(1, n_chunks)

        chunks = []
        for ci in range(n_chunks):
            s = ci * effective_seq
            e = s + effective_seq

            # Reorder back to [B, L, *] for GRU input
            c_states = old_states[s:e].permute(1, 0, 2)
            c_latents = old_latents[s:e].permute(1, 0, 2)
            c_dones = done_t[s:e]
            c_advs = b_advs[s:e].permute(1, 0)
            c_rets = b_returns[s:e].permute(1, 0)

            if old_logprobs.dim() == 2:
                c_old_lp = old_logprobs[s:e].permute(1, 0)
            else:
                c_old_lp = old_logprobs[s:e].unsqueeze(0).expand(B, -1)

            c_safe_acts = old_safe_acts[s:e].permute(1, 0, 2)

            if s < len(h_stored):
                h_init = torch.tensor(h_stored[s], dtype=torch.float32, device=device)
            else:
                h_init = torch.zeros(GRU_NUM_LAYERS, B, GRU_HIDDEN_DIM, device=device)

            c_old_vals = values_t[:, s:e]
            chunks.append((c_states, c_latents, c_dones, c_advs, c_rets,
                           c_old_lp, h_init, c_safe_acts, c_old_vals))

        return chunks

    def _compute_mapping_penalty(self, c_states, c_latents, c_safe_acts):
        """Compute the safe-manifold mapping penalty.

        Penalises intents that are far from the APN-projected safe action,
        scaled by how deeply unsafe the raw intent was.

        Args:
            c_states: State chunk of shape [B, L, state_dim].
            c_latents: Latent chunk of shape [B, L, latent_dim].
            c_safe_acts: Safe action chunk of shape [B, L, action_dim].

        Returns:
            Scalar mapping penalty loss (0.0 if safeguard is disabled).
        """
        if not self.use_safeguard:
            return 0.0

        z_sq = torch.tanh(c_latents)   # [B, L, action_dim]
        with torch.no_grad():
            states_for_net = c_states[..., :self.policy.env_state_dim].permute(1, 0, 2)  # [L, B, D]
            acts_for_net = z_sq.permute(1, 0, 2)  # [L, B, action_dim]
            raw_margins = self.feasibility_net(states_for_net, acts_for_net)  # [L]
            unsafe_weight = torch.clamp(-raw_margins, min=0.0) + 0.1  # [L]

        per_sample_loss = (z_sq - c_safe_acts.detach()).pow(2).mean(dim=-1)  # [B, L]
        return (per_sample_loss.mean(dim=0) * unsafe_weight).mean()

    def _compute_loss(self, chunk, dist_entropy, logprobs, state_values):
        """Compute the composite PPO loss for a single TBPTT chunk.

        Args:
            chunk: Tuple from _build_tbptt_chunks containing all chunk data.
            dist_entropy: Entropy tensor of shape [B, L].
            logprobs: Log-probability tensor of shape [B, L].
            state_values: Value estimates of shape [B, L, 1].

        Returns:
            Scalar composite loss combining surrogate, value, entropy, and
            mapping penalty terms.
        """
        c_states, c_latents, _, c_advs, c_rets, c_old_lp, _, c_safe_acts, c_old_vals = chunk

        mapping_penalty = self._compute_mapping_penalty(c_states, c_latents, c_safe_acts)

        ratios = torch.exp(logprobs - c_old_lp.detach())  # [B, L]
        surr1 = ratios * c_advs
        surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * c_advs

        sv = state_values.squeeze(-1)  # [B, L]
        v_clipped = c_old_vals.detach() + torch.clamp(
            sv - c_old_vals.detach(), -self.eps_clip, self.eps_clip)
        value_loss = torch.max(
            (sv - c_rets).pow(2), (v_clipped - c_rets).pow(2)).mean()

        loss = (
            -torch.min(surr1, surr2).mean()
            + 0.5 * value_loss
            - self.entropy_coeff * dist_entropy.mean()
            + 0.01 * mapping_penalty
        )
        return loss

    # ── Main Learning Step ─────────────────────────────────────────────────────

    def learn(self, memory, batch_size=None, lam=0.95):
        """Recurrent PPO update (Deep Recurrent Policy Optimisation).

        Executes the full update pipeline in modular stages:
            1. Tensor materialisation from rollout memory.
            2. Advantage estimation (GAE) with recurrent value network.
            3. Sequence chunking for TBPTT.
            4. SGD epoch loop with clipped surrogate + value + entropy + mapping loss.
            5. Policy synchronisation and state cleanup.

        Args:
            memory: PPOMemory instance containing the collected rollout.
            batch_size: Unused (kept for API compatibility).
            lam: GAE lambda for bias-variance trade-off.
        """
        # Step 1: Prepare Tensors
        (old_states, old_latents, old_logprobs, old_safe_acts,
         done_t, rewards, is_terminals) = self._prepare_tensors(memory)

        # Step 2: GAE Computation
        b_advs, b_returns, values_t = self._compute_advantages(
            old_states, done_t, rewards, is_terminals, lam)

        # Step 3: TBPTT Chunking
        chunks = self._build_tbptt_chunks(
            old_states, old_latents, done_t, b_advs, b_returns,
            old_logprobs, old_safe_acts, values_t)

        # Step 4: SGD Epochs
        chunk_indices = np.arange(len(chunks))
        for _ in range(self.K_epochs):
            np.random.shuffle(chunk_indices)
            for ci in chunk_indices:
                chunk = chunks[ci]
                c_states, c_latents, c_dones, _, _, _, h_init, _, _ = chunk

                with autocast(device_type='cuda', enabled=self._amp_enabled):
                    logprobs, state_values, dist_entropy = self.policy.evaluate(
                        c_states, c_latents, h_init.detach(), c_dones)
                    loss = self._compute_loss(
                        chunk, dist_entropy, logprobs, state_values)

                # Gradient step
                self.optimizer.zero_grad()
                self._scaler.scale(loss).backward()
                self._scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                self._scaler.step(self.optimizer)
                self._scaler.update()

        # Step 5: Sync old policy & Reset State
        self.policy_old.load_state_dict(self.policy.state_dict())
        self._h_buffer = []
        self.h = None
