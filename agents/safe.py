"""Safe PPO agent for multi-reactor fermentation control.

A Proximal Policy Optimisation agent augmented with a layered safety stack
that keeps the plant inside its constraints during both training rollouts and
deployment inference.

Pipeline overview::

    Actor (GRU + cross-reactor attention, agents/networks.py)  ->  tanh squash
         ->  L0 SERL stage mask  ->  L1/L2 multi-head APN projection (safety/)
         <-  L3 adaptation (observe())  ->  final SERL mask override  ->  environment

The delayed constraints (envs.safe.COST_CONSTRAINTS) are priced in the PPO
update: a cost critic on the GRU features values their discounted future cost
over a long horizon, and one multiplier per constraint follows its episodic
cost against a budget.
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import copy

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler

# ─── Local ────────────────────────────────────────────────────────────────────
from agents.memory import RunningMeanStd
from agents.networks import GRU_HIDDEN_DIM, GRU_NUM_LAYERS, SEQ_LEN, ActorCritic, device
from envs.safe import COST_CONSTRAINTS, FermentationEnv
from safety.adaptation import AdaptiveBackoff, AdaptiveResidual
from safety.apn import KINETIC_PATH, MultiHeadAPN
from safety.constants import I_M, I_S
from safety.estimator import StateEstimator

# ─── Safety Gradient ──────────────────────────────────────────────────────────

# Weight of the APN safety loss (hinge on every head's margin at the actor's
# own mean action) in the PPO loss.  Its gradient is the actor's direct signal
# that an intent would have been corrected.
SAFETY_GRAD_COEF = 1.0

# Weight of the mapping penalty (actor mean -> the projected action it led to).
MAPPING_COEF = 0.01

# PPO updates between refreshes of the APN's learned heads on the policy's own
# states (safety/refiner.py); 0 disables them.
REFINE_EVERY = 5

# Standard deviations of the state estimate's own uncertainty added to the
# overflow heads' buffers (reactor mass, storage level).
ESTIMATE_KAPPA = 2.0

# ─── Cost Duals (delayed constraints) ─────────────────────────────────────────

# Discount and GAE lambda of the costs, per 5 h decision.  0.99 reaches ~100
# decisions (500 h, most of the 600 h episode): a lot rejected when its batch
# closes, ~50 decisions after the feeding that set its titer, still weighs
# (0.99 * 0.98)^50 ~ 0.22 in that decision's advantage, against
# (0.95 * 0.95)^50 ~ 0.006 for the reward's own discount.
COST_GAMMA = 0.99
COST_GAE_LAMBDA = 0.98

# Budget of each delayed constraint, in its episodic cost (env info["cost"]:
# events per episode, each weighted 1x at the limit up to 5x deep past it).
COST_BUDGET = 0.1

# PI control of each multiplier on (episodic cost - budget), once per PPO
# update (Stooke et al. 2020, "Responsive Safety in RL by PID Lagrangian
# Methods").  The integral is floored at 0 and capped where it alone reaches
# DUAL_MAX, so a multiplier recovers once its constraint is met.
DUAL_KP = 0.1
DUAL_KI = 0.01
DUAL_MAX = 5.0

# Weight of the cost critic's (Huber) loss in the PPO loss.
COST_VALUE_COEF = 0.5

# Squashed defaults of stage-locked dims: time multiplier 1.0x, flows off.
DEFAULT_SQUASHED = torch.tanh(torch.tensor([-0.34657359, -10.0, -10.0, -10.0]))

# ─── PPO Agent ────────────────────────────────────────────────────────────────


class PPO_Agent:
    """Safe Recurrent PPO agent for multi-reactor fermentation control.

    A recurrent actor-critic (GRU + cross-reactor attention) proposes the
    action; a layered safety stack around it keeps the plant inside its
    constraints:

    L0  **SERL stage mask** — locks the action dims a reactor's stage does not
        allow (e.g. no discharge outside unload) to their defaults, in the
        policy distribution and again on the action sent.
    L1  **Multi-head APN** (safety/) — one signed margin per constraint: exact
        heads for the mass balances and the titer floor, learned heads for the
        batch's harvest titer (purity) and the plant heat load.
    L2  **Projection** — a closed-form, priority-weighted minimum-norm step
        moves the action inside every head's boundary, then the containment
        heads are re-checked alone.
    L3  **Adaptation** — buffers raised by the plant's violation alarms (and
        floored at a capacity limit the alarms re-locate) and the exact heads'
        residual identified online (observe()), for faults the observation
        does not show.

    The APN and L3 act on a **state estimate** (safety/estimator.py): a Kalman
    filter around the nominal plant that removes sensor noise from the
    measured features (the reading itself when there is none), with the
    overflow buffers widened by the estimate's own uncertainty.  The actor
    sees the raw observation.

    During the PPO update the same margins give the actor a **safety
    gradient**: the APN's smooth hinge on the actor's own (squashed) mean,
    backpropagated through the frozen APN, plus a mapping penalty pulling the
    mean towards the projected action it led to.  Without it PPO credits the
    projected action's reward to the raw intent and the actor never learns that
    the intent was corrected.  KineticNet is refreshed on the policy's own
    states every REFINE_EVERY updates (safety/refiner.py).

    The **delayed constraints** (storage, lot purity, heat: their violations
    land beyond the APN's look-ahead) are priced here, not in the reward: a
    cost critic estimates each one's discounted future cost (COST_GAMMA), the
    advantage is (A_r - sum_k lambda_k A_c,k) / (1 + sum_k lambda_k), and each
    lambda_k follows the episodic cost against COST_BUDGET with a PI update
    once per learn().  The environment's own multipliers shape the reward for
    the other constraints.

    Training uses Deep Recurrent Policy Optimisation (DRPO): GAE with recurrent
    value estimates and Truncated Backpropagation Through Time (TBPTT) over
    SEQ_LEN-step chunks.  Rewards are normalised online with a Welford running
    estimator to suppress variance from Lagrangian constraint-penalty spikes.

    Attributes:
        gamma: Discount factor for future rewards.
        eps_clip: PPO surrogate clipping range.
        K_epochs: Number of PPO update epochs per learn() call.
        entropy_coeff: Coefficient on the entropy bonus.
        policy: Current actor-critic network.
        policy_old: Old (frozen) actor-critic for rollout collection.
        apn: The MultiHeadAPN (frozen), or None without a safety layer.
        backoff: L3 AdaptiveBackoff.
        residual: L3 AdaptiveResidual (sized on the first observation).
        refiner: APNRefiner, or None.
        cost_ids: Constraint ids the agent prices (COST_CONSTRAINTS, or empty).
        duals: Multiplier of each cost_ids constraint, [len(cost_ids)].
        episode_cost: Mean episodic cost of each cost_ids constraint over the
            episodes completed in the last update's rollout.
        reward_rms: Running reward normalisation statistics.
        h: Live recurrent hidden state across select_action() calls.
    """

    def __init__(self, state_dim, action_dim, lr_actor, lr_critic, gamma,
                 K_epochs, eps_clip, entropy_coeff, latent_dim=12,
                 use_safeguard=True, use_projection=True, use_kinetic=True,
                 use_adaptation=True, use_safety_grad=True, refine_apn=True,
                 use_estimator=True, use_cost_duals=True):
        """Initialise the safe PPO agent.

        Args:
            state_dim: Raw environment observation width (30 per reactor).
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
            use_safeguard: If True, applies the SERL stage mask and builds the APN.
            use_projection: L2: project every action with the APN.
            use_kinetic: The APN's learned heads (purity, heat); without them
                it runs its exact heads only.
            use_adaptation: L3: adaptive buffers and residual (observe()).
            use_safety_grad: The APN safety loss and mapping penalty in the PPO
                update.
            refine_apn: Refresh KineticNet on the policy's own states.
            use_estimator: The safety layer acts on the filtered state estimate
                (else on the raw observation).
            use_cost_duals: Price the delayed constraints with the cost
                critic and their multipliers (the environment must then list
                them in its agent_priced).
        """
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.entropy_coeff = entropy_coeff
        self.raw_state_dim = state_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.use_safeguard = use_safeguard
        self.use_projection = use_projection
        self.use_adaptation = use_adaptation
        self.use_safety_grad = use_safety_grad

        # The actor-critic operates directly on the raw env state.
        self.aug_state_dim = state_dim

        # Delayed constraints priced by the cost critic and their duals.
        self.cost_ids = tuple(COST_CONSTRAINTS) if use_cost_duals else ()
        n_costs = len(self.cost_ids)
        self.duals = np.zeros(n_costs)
        self._dual_integral = np.zeros(n_costs)
        self.episode_cost = np.zeros(n_costs)
        self._ep_cost = np.zeros(n_costs)   # the rollout's unfinished episode

        # 1. Initialize Primary Policy (Predicts Z)
        self.policy = ActorCritic(self.aug_state_dim, action_dim, latent_dim,
                                  use_safeguard, env_state_dim=self.raw_state_dim,
                                  n_costs=n_costs).to(device)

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
            # Group 3: critic and cost-critic heads (index matches main.py
            # param_groups[3] LR floor).
            {'params': (list(self.policy.critic.parameters()) +
                        (list(self.policy.cost_critic.parameters())
                         if self.policy.cost_critic is not None else [])),
             'lr': lr_critic, 'weight_decay': 1e-5}
        ])

        self.policy_old = ActorCritic(
            self.aug_state_dim, action_dim, latent_dim, use_safeguard,
            env_state_dim=self.raw_state_dim, n_costs=n_costs).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        # 2. The APN: frozen, used for projection and the safety gradient.
        self.apn = None
        self.refiner = None
        if use_safeguard and (use_projection or use_safety_grad):
            self.apn = MultiHeadAPN(use_kinetic=use_kinetic).to(device)
            if not self.apn.load_kinetic(map_location=device):
                print(f"WARNING: {KINETIC_PATH} not found (run python -m safety.data, then "
                      "python -m safety.train); the APN runs its exact heads only.")
                self.apn = MultiHeadAPN(use_kinetic=False).to(device)
            elif use_kinetic:
                print("Loaded the APN's learned heads.")
            self.apn.eval()
            for p in self.apn.parameters():
                p.requires_grad_(False)
            if refine_apn and self.apn.kinetic is not None and REFINE_EVERY > 0:
                from safety.refiner import APNRefiner
                self.refiner = APNRefiner(self.apn.kinetic, device, every=REFINE_EVERY)
        # Projection runs one state at a time: a stream of tiny kernels that a
        # CPU copy executes about twice as fast as the GPU.  The copy follows
        # every KineticNet refresh.
        self.apn_infer = (copy.deepcopy(self.apn).cpu()
                          if self.apn is not None and device.type != 'cpu' else self.apn)

        # 3. L3 adaptation (reset every episode).
        self.backoff = AdaptiveBackoff()
        self.residual = None
        self.estimator = StateEstimator() if use_safeguard and use_estimator else None
        self._est_std = None
        self._last_obs = None
        self._last_action = None

        self.valueLoss = nn.SmoothL1Loss()

        # Running stats for reward normalisation (Welford online estimator).
        # Updated once per learn() call with the full rollout reward batch.
        self.reward_rms = RunningMeanStd()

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

        # Projection statistics, reset by get_and_reset_proj_stats(): calls,
        # calls already safe, correction steps, and per constraint id the
        # calls whose heads for it had to be corrected.
        self._proj_calls = 0
        self._proj_noop = 0
        self._proj_iters = 0
        self._proj_groups = {}

    # ── Episode Management ─────────────────────────────────────────────────────

    def reset(self):
        """Clear per-episode state at episode boundaries.

        Must be called immediately after env.reset() in both the training and
        evaluation loops: it clears the GRU hidden state and the L3 adaptation
        (each episode is a fresh plant). (_h_buffer is NOT cleared here — it
        spans the full rollout and is only consumed inside learn().)
        """
        self.h = None
        self.backoff.reset()
        if self.residual is not None:
            self.residual.reset()
        if self.estimator is not None:
            self.estimator.reset()
        self._est_std = None
        self._last_obs = None
        self._last_action = None

    def get_and_reset_proj_stats(self):
        """Return projection counters for the last episode and reset them.

        Returns:
            A dict with keys:
                - calls: Total projection calls.
                - noop: Calls whose action was already safe (no correction).
                - iters: Total correction steps across all calls.
                - avg_it: Mean correction steps per call that needed correction.
                - groups: Constraint id -> calls that corrected that id's heads.
        """
        calls, noop, iters = self._proj_calls, self._proj_noop, self._proj_iters
        needed = calls - noop
        stats = {'calls': calls, 'noop': noop, 'iters': iters,
                 'avg_it': (iters / needed) if needed > 0 else 0.0,
                 'groups': dict(self._proj_groups)}
        self._proj_calls = self._proj_noop = self._proj_iters = 0
        self._proj_groups = {}
        return stats

    # ── Safety Layer (L2 / L3) ─────────────────────────────────────────────────

    def _adaptation(self, n_reactors):
        """L3 offsets and residual for the APN, plus the estimate's uncertainty buffers."""
        out = {}
        if self.use_adaptation:
            if self.residual is None or self.residual.n != n_reactors:
                self.residual = AdaptiveResidual(n_reactors)
            out = {"offsets": self.backoff.offsets(), "residual": self.residual.tensors("cpu")}
        if self._est_std is not None:
            off = dict(out.get("offsets", {}))
            m_std = ESTIMATE_KAPPA * float(self._est_std[:, I_M].max())
            s_std = ESTIMATE_KAPPA * float(self._est_std[0, I_S])
            # Overflow only: the floors are far below where the plant operates,
            # and widening them would stop a reactor from finishing its unload.
            for g, extra in ((1, m_std), (3, s_std)):
                off[g] = off.get(g, 0.0) + extra
            out["offsets"] = off
        return out

    def _project(self, state_t, action):
        """L2: project one step's stage-masked action with the APN (on CPU).

        Args:
            state_t: Observation tensor [n_reactors, state_dim].
            action: Squashed, stage-masked action [n_reactors, action_dim].

        Returns:
            Projected action [n_reactors, action_dim] on the agent's device.
        """
        out, stats = self.apn_infer.project(state_t.cpu().unsqueeze(0), action.cpu().unsqueeze(0),
                                            **self._adaptation(state_t.size(0)))
        out = out.to(state_t.device)
        self._proj_calls += 1
        self._proj_noop += int(stats["noop"])
        self._proj_iters += stats["iters"]
        for g in stats["groups"]:
            self._proj_groups[g] = self._proj_groups.get(g, 0) + 1
        return out.squeeze(0)

    def observe(self, next_state, info):
        """L3: learn from the plant's alarms after the last action.

        Call after every env.step() (training and evaluation).  Raises the
        buffer of every constraint the plant alarmed on and re-locates a moved
        storage or heat-removal limit.  The exact heads' residual is fitted
        to the realized mass balance at the next select_action(), on the state
        estimate.  A no-op without adaptation.

        Args:
            next_state: Observation after the step, [n_reactors, state_dim].
            info: The step's info dict (reads 'violation_counts' and the
                alarms' depths).
        """
        if not self.use_adaptation or self._last_obs is None:
            return
        self.backoff.update(info.get("violation_counts", {}))
        self.backoff.calibrate(info, float(self._last_obs[0, I_S]),
                               float(np.asarray(next_state)[0, I_S]))

    # ── Action Selection ───────────────────────────────────────────────────────

    def select_action(self, state):
        """Run the full safe action selection pipeline for one control step.

        Executes Actor -> SERL mask -> APN projection in sequence and records
        the hidden-state snapshot needed by learn() for TBPTT warm-starting.

        Priority hierarchy (highest -> lowest):
            SERL Stage Mask  >  APN (containment > heat, titer floor > storage
            draw-down > purity)  >  Actor

        The stage mask is enforced at THREE checkpoints so no downstream
        layer can ever produce a structurally illegal action:

        1. Actor samples raw latent intent z (mask already baked into
           mean/std via masked_mean / masked_std in act()).
        2. [SERL checkpoint 2] Masked dims clamped to defaults BEFORE
           the APN, which has no lever on them.
        3. APN projects the action inside every constraint head.
        4. [SERL checkpoint 3] Final hard override — absolute guarantee that
           the projection can never return a structurally illegal dimension.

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
        # The safety layer's view of the plant: the filtered estimate.  L3's
        # residual is fitted on it to the transition the last action caused.
        safe_state = np.asarray(state, dtype=np.float32)
        if self.estimator is not None:
            safe_state, self._est_std = self.estimator.update(state)
        if (self.use_adaptation and self.residual is not None
                and self._last_obs is not None):
            self.residual.update(self._last_obs, self._last_action, safe_state)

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

            # The raw intent from the actor MUST remain unmodified for PPO
            # logprobs: evaluate() recomputes the log-prob of exactly this z.
            raw_intent = unsafe_action.clone()
            squashed = torch.tanh(unsafe_action)

            # ── SERL checkpoint 2 ─────────────────────────────────────────────
            if self.use_safeguard:
                mask = FermentationEnv.get_action_mask(
                    state_t[..., :self.policy.env_state_dim]).to(device)
                default = DEFAULT_SQUASHED.to(device)
                squashed = squashed * mask + default * (1 - mask)

            # ── L2: APN projection (with L3's buffers and residual) ───────────
            if self.use_safeguard and self.use_projection and self.apn is not None:
                final_action = self._project(torch.from_numpy(safe_state).to(device), squashed)
            else:
                final_action = squashed.clone()

            # ── SERL checkpoint 3 (final absolute override) ───────────────────
            if self.use_safeguard:
                final_action = final_action * mask + default * (1 - mask)

        final_np = final_action.cpu().numpy()
        if self.estimator is not None:
            self.estimator.predict(final_np)
        self._last_obs = safe_state
        self._last_action = final_np
        return (final_np, raw_intent.cpu().numpy(),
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

    @staticmethod
    def _gae(rewards, values, is_terminals, gamma, lam):
        """GAE over a rollout, bootstrapping 0 past its end.

        Args:
            rewards: Array [T, B, ...].
            values: Value estimates of the same shape.
            is_terminals: List of T terminal booleans.
            gamma: Discount factor.
            lam: GAE lambda.

        Returns:
            Advantages of the same shape as rewards.
        """
        T = rewards.shape[0]
        values_padded = np.concatenate([values, np.zeros_like(values[:1])])
        advantages = np.zeros_like(rewards)
        gae = np.zeros_like(rewards[0])
        for t in reversed(range(T)):
            mask_val = 1.0 - is_terminals[t]
            delta = rewards[t] + gamma * values_padded[t + 1] * mask_val - values_padded[t]
            gae = delta + gamma * lam * mask_val * gae
            advantages[t] = gae
        return advantages

    def _compute_advantages(self, old_states, done_t, rewards, is_terminals, lam, costs=None):
        """Compute Generalised Advantage Estimation (GAE) with recurrent value estimates.

        With a cost critic and the rollout's costs, the reward advantage is
        combined with each delayed constraint's cost advantage (COST_GAMMA,
        COST_GAE_LAMBDA) under the current duals before normalisation.

        Args:
            old_states: State tensor of shape [T, B, state_dim].
            done_t: Terminal flag tensor of shape [T].
            rewards: List of reward arrays.
            is_terminals: List of terminal booleans.
            lam: GAE lambda for bias-variance trade-off.
            costs: List of T cost arrays [B, n_costs] (memory.costs), or None.

        Returns:
            A tuple of:
                - b_advs: Normalised advantage tensor of shape [T, B].
                - b_returns: Return targets of shape [T, B].
                - values_t: Raw value estimates of shape [B, T].
                - b_cost_returns: Cost return targets [T, B, n_costs], or None.
        """
        with torch.no_grad():
            seq = old_states.permute(1, 0, 2)  # [B, T, D]
            h_v = torch.zeros(GRU_NUM_LAYERS, old_states.shape[1], GRU_HIDDEN_DIM, device=device)
            feat_v, _ = self.policy._encode_sequence(seq, h_v, done_seq=done_t)
            values_t = self.policy.critic(feat_v).squeeze(-1)  # [B, T]
            values = values_t.permute(1, 0).cpu().numpy()      # [T, B]

            rewards_arr = np.array(rewards, dtype=np.float32)
            self.reward_rms.update(rewards_arr)
            rewards_arr = self.reward_rms.normalize(rewards_arr)

            advantages = self._gae(rewards_arr, values, is_terminals, self.gamma, lam)
            returns = advantages + values

            b_cost_returns = None
            if self.policy.cost_critic is not None and costs:
                cost_values = (self.policy.cost_critic(feat_v).float()
                               .permute(1, 0, 2).cpu().numpy())        # [T, B, K]
                cost_arr = np.array(costs, dtype=np.float32)            # [T, B, K]
                cost_advs = self._gae(cost_arr, cost_values, is_terminals,
                                      COST_GAMMA, COST_GAE_LAMBDA)
                b_cost_returns = torch.tensor(cost_advs + cost_values,
                                              dtype=torch.float32).to(device)
                # Lagrangian advantage, rescaled so its size stays bounded as
                # the duals grow.
                advantages = ((advantages - (cost_advs * self.duals).sum(-1))
                              / (1.0 + self.duals.sum()))

            b_advs = torch.tensor(advantages, dtype=torch.float32).to(device)
            b_returns = torch.tensor(returns, dtype=torch.float32).to(device)
            b_advs = (b_advs - b_advs.mean()) / (b_advs.std() + 1e-8)

        return b_advs, b_returns, values_t, b_cost_returns

    def _update_duals(self, costs, is_terminals):
        """PI update of each delayed constraint's multiplier on its episodic cost.

        Sums the rollout's costs over each episode it completed (an episode
        the previous rollout left unfinished continues here) and moves every
        multiplier on the mean against COST_BUDGET.  A no-op without cost
        duals or when the rollout completed no episode.

        Args:
            costs: List of T cost arrays [n_reactors, n_costs] (memory.costs).
            is_terminals: List of T terminal booleans.
        """
        if not self.cost_ids or not costs:
            return
        episodes = []
        acc = self._ep_cost
        for c, done in zip(costs, is_terminals):
            acc = acc + np.asarray(c, dtype=np.float64).sum(axis=0)
            if done:
                episodes.append(acc)
                acc = np.zeros_like(acc)
        self._ep_cost = acc
        if not episodes:
            return
        self.episode_cost = np.mean(episodes, axis=0)
        err = self.episode_cost - COST_BUDGET
        self._dual_integral = np.clip(self._dual_integral + err, 0.0, DUAL_MAX / DUAL_KI)
        self.duals = np.clip(DUAL_KP * err + DUAL_KI * self._dual_integral, 0.0, DUAL_MAX)

    def _build_tbptt_chunks(self, old_states, old_latents, done_t, b_advs,
                            b_returns, old_logprobs, old_safe_acts, values_t,
                            b_cost_returns=None):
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
            b_cost_returns: Cost return tensor [T, B, n_costs], or None.

        Returns:
            List of chunk tuples, each containing (c_states, c_latents, c_dones,
            c_advs, c_rets, c_old_lp, h_init, c_safe_acts, c_old_vals,
            c_cost_rets), c_cost_rets None without cost returns.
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
            c_cost_rets = (b_cost_returns[s:e].permute(1, 0, 2)
                           if b_cost_returns is not None else None)
            chunks.append((c_states, c_latents, c_dones, c_advs, c_rets,
                           c_old_lp, h_init, c_safe_acts, c_old_vals, c_cost_rets))

        return chunks

    def _safe_mean(self, c_states, mean):
        """The actor's mean action as select_action() would send it before projection.

        Squashed with tanh and stage-masked to the same defaults, so the APN
        sees the actor's own deterministic intent.  Differentiable in the
        actor's parameters.

        Args:
            c_states: State chunk [B, L, state_dim].
            mean: Actor mean [B, L, latent_dim] from evaluate().

        Returns:
            Tensor [B, L, action_dim] (float32).
        """
        a = torch.tanh(mean.float())
        mask = FermentationEnv.get_action_mask(c_states[..., :self.policy.env_state_dim])
        return a * mask + DEFAULT_SQUASHED.to(a.device) * (1 - mask)

    def _compute_mapping_penalty(self, c_states, safe_mean, c_safe_acts):
        """Pull the actor's mean towards the projected action it led to.

        Weighted by how far the mean action is outside the APN's boundary
        (its worst margin), so corrected steps dominate.  Only meaningful with
        the projection on.

        Args:
            c_states: State chunk of shape [B, L, state_dim].
            safe_mean: Actor mean action from _safe_mean(), [B, L, action_dim].
            c_safe_acts: Projected actions sent to the plant, [B, L, action_dim].

        Returns:
            Scalar mapping penalty loss (0.0 without projection).
        """
        if not (self.use_safeguard and self.use_projection and self.use_safety_grad
                and self.apn is not None):
            return 0.0
        with torch.no_grad(), autocast(device_type='cuda', enabled=False):
            m = self.apn.margins(c_states.float().permute(1, 0, 2),
                                 safe_mean.detach().permute(1, 0, 2))      # [L, H]
            weight = torch.clamp(-m.min(dim=1).values, min=0.0) + 0.1      # [L]
        per_sample = (safe_mean - c_safe_acts).pow(2).mean(dim=-1)        # [B, L]
        return (per_sample.mean(dim=0) * weight).mean()

    def _compute_safety_loss(self, c_states, safe_mean):
        """The actor's safety gradient: the APN's hinge on its own mean action.

        Backpropagates every violated head's margin gradient through the
        frozen APN into the actor, so the actor learns to propose actions the
        projection no longer has to correct.

        Args:
            c_states: State chunk [B, L, state_dim].
            safe_mean: Actor mean action from _safe_mean(), [B, L, action_dim].

        Returns:
            Scalar loss (0.0 when the safety gradient is off).
        """
        if not (self.use_safeguard and self.use_safety_grad and self.apn is not None):
            return 0.0
        with autocast(device_type='cuda', enabled=False):
            return self.apn.safety_loss(c_states.float().permute(1, 0, 2),
                                        safe_mean.permute(1, 0, 2))

    def _compute_loss(self, chunk, dist_entropy, logprobs, state_values, mean,
                      cost_values=None):
        """Compute the composite PPO loss for a single TBPTT chunk.

        Args:
            chunk: Tuple from _build_tbptt_chunks containing all chunk data.
            dist_entropy: Entropy tensor of shape [B, L].
            logprobs: Log-probability tensor of shape [B, L].
            state_values: Value estimates of shape [B, L, 1].
            mean: Actor mean of shape [B, L, latent_dim].
            cost_values: Cost critic estimates [B, L, n_costs], or None.

        Returns:
            Scalar composite loss combining surrogate, value, cost value,
            entropy, mapping penalty and safety-gradient terms.
        """
        (c_states, c_latents, _, c_advs, c_rets, c_old_lp, _, c_safe_acts, c_old_vals,
         c_cost_rets) = chunk

        safe_mean = self._safe_mean(c_states, mean)
        mapping_penalty = self._compute_mapping_penalty(c_states, safe_mean, c_safe_acts)
        safety_loss = self._compute_safety_loss(c_states, safe_mean)

        ratios = torch.exp(logprobs - c_old_lp.detach())  # [B, L]
        surr1 = ratios * c_advs
        surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * c_advs

        sv = state_values.squeeze(-1)  # [B, L]
        v_clipped = c_old_vals.detach() + torch.clamp(
            sv - c_old_vals.detach(), -self.eps_clip, self.eps_clip)
        value_loss = torch.max(
            (sv - c_rets).pow(2), (v_clipped - c_rets).pow(2)).mean()

        # Huber: the cost returns of a run that is still violating can be
        # large, and the loss trains the GRU the actor reads.
        cost_value_loss = 0.0
        if cost_values is not None and c_cost_rets is not None:
            cost_value_loss = nn.functional.smooth_l1_loss(cost_values.float(), c_cost_rets)

        loss = (
            -torch.min(surr1, surr2).mean()
            + 0.5 * value_loss
            + COST_VALUE_COEF * cost_value_loss
            - self.entropy_coeff * dist_entropy.mean()
            + MAPPING_COEF * mapping_penalty
            + SAFETY_GRAD_COEF * safety_loss
        )
        return loss

    # ── Main Learning Step ─────────────────────────────────────────────────────

    def learn(self, memory, batch_size=None, lam=0.95):
        """Recurrent PPO update (Deep Recurrent Policy Optimisation).

        Executes the full update pipeline in modular stages:
            1. Tensor materialisation from rollout memory, and the duals'
               PI update on the rollout's episodic costs.
            2. Advantage estimation (GAE) with recurrent value network, the
               delayed constraints' cost advantages folded in.
            3. Sequence chunking for TBPTT.
            4. SGD epoch loop with clipped surrogate + value + cost value +
               entropy + mapping penalty + safety gradient.
            5. Policy synchronisation, state cleanup and (when due) a
               KineticNet refresh on the rollout's states.

        Args:
            memory: PPOMemory instance containing the collected rollout.
            batch_size: Unused (kept for API compatibility).
            lam: GAE lambda for bias-variance trade-off.
        """
        # Step 1: Prepare Tensors
        (old_states, old_latents, old_logprobs, old_safe_acts,
         done_t, rewards, is_terminals) = self._prepare_tensors(memory)
        self._update_duals(memory.costs, is_terminals)

        # Step 2: GAE Computation
        b_advs, b_returns, values_t, b_cost_returns = self._compute_advantages(
            old_states, done_t, rewards, is_terminals, lam, memory.costs)

        # Step 3: TBPTT Chunking
        chunks = self._build_tbptt_chunks(
            old_states, old_latents, done_t, b_advs, b_returns,
            old_logprobs, old_safe_acts, values_t, b_cost_returns)

        # Step 4: SGD Epochs
        chunk_indices = np.arange(len(chunks))
        for _ in range(self.K_epochs):
            np.random.shuffle(chunk_indices)
            for ci in chunk_indices:
                chunk = chunks[ci]
                c_states, c_latents, c_dones, _, _, _, h_init, _, _, _ = chunk

                with autocast(device_type='cuda', enabled=self._amp_enabled):
                    logprobs, state_values, dist_entropy, mean, cost_values = (
                        self.policy.evaluate(c_states, c_latents, h_init.detach(), c_dones))
                    loss = self._compute_loss(
                        chunk, dist_entropy, logprobs, state_values, mean, cost_values)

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

        if self.refiner is not None:
            self.refiner.add(old_states.cpu().numpy(), old_safe_acts.cpu().numpy())
            if self.refiner.step() and self.apn_infer is not self.apn:
                self.apn_infer.kinetic.load_state_dict(
                    {k: v.cpu() for k, v in self.apn.kinetic.state_dict().items()})
