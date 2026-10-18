"""Multi-head Action Projection Network (APN): the safety layer of Safe PPO.

The APN scores a (state, action) pair with one signed margin per constraint
head (positive: safe by that much; negative: violated by that much, both as a
fraction of the limit) and moves an unsafe action back inside every head's
boundary.  It works in three stages:

    L1  estimate   The margin of every head.  Exact heads are the plant's own
                   mass-balance and titer arithmetic written in torch, plus a
                   residual identified online; learned heads are a per-reactor
                   network (KineticNet) trained on simulator rollouts of the
                   kinetics (train_am.py).
    L2  correct    A closed-form minimum-norm step on the heads that are short
                   of their boundary, damped by priority so the more important
                   head wins a conflict, then a final pass on the containment
                   heads alone.  No optimizer and no iterations beyond a few
                   re-linearizations.
    L3  adapt      Buffers raised by the plant's own violation alarms
                   (AdaptiveBackoff) and the exact heads' residual fitted to
                   realized transitions by recursive least squares
                   (AdaptiveResidual), for faults the observation does not show.

Every margin is differentiable in the action, so the same heads give the actor
a safety gradient during the PPO update (safety_loss()).

Heads (constraint id in brackets; R = one per reactor, P = plant-wide):

    overflow       [1] R exact    M after the hold <= 95% Mmax
    underflow      [2] R exact    M after the hold >= 105% of the 10 kg dry floor (only a
                                  leak, seen by the residual, can get there: the plant
                                  never drains below 50 kg)
    storage_over   [3] P exact    S after the hold <= 95% S_max
    storage_under  [4] P exact    S after the hold >= 105% S_min
    titer_drain    [7] R exact    no discharge while the titer is below 102% of
                                  MIN_HARVEST_TITER
    purity         [8] R learned  titer when unload begins, if the action is held,
                                  >= 101% of MIN_PRODUCT_TITER (stages 0-2 only)
    heat           [9] P learned  plant CO2 evolution rate over the next
                                  HEAT_HORIZON_H hours, if every action is held,
                                  <= 95% MAX_HEAT_LOAD

Plant-wide heads are sums of per-reactor terms, and KineticNet sees one reactor
at a time, so the APN works for any number of reactors without retraining.
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import os
from dataclasses import dataclass

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─── Local ────────────────────────────────────────────────────────────────────
from env_config import (
    C_MAX_LIMITS, MAX_FLOW_OUT_REAC, MAX_HEAT_LOAD, MIN_HARVEST_TITER,
    MIN_PRODUCT_TITER, S_MAX, S_MIN, S_OUT_RATE, SPECIES_IDX
)

# ─── Observation Layout (env_safe.FermentationEnv.get_state_norm) ─────────────
I_ETH = SPECIES_IDX['Eth']
I_M = 15
I_STAGE = 16            # one-hot over 16:21
I_MMAX, I_FLF, I_FC5 = 22, 23, 24
I_S = 25
# Per-reactor features KineticNet reads: concentrations, mass, stage, credit
# and the reactor's hardware limits (everything but the plant-wide fields).
REACTOR_FEATURES = 25
ACTION_DIM = 4

# Denormalisation constants of get_state_norm().
M_NORM = 220000.0
FLF_NORM = 2487.0 / 3600.0 * 4.0       # kg/s
FC5_NORM = 628.0 / 3600.0 * 4.0        # kg/s
TITER_NORM = float(C_MAX_LIMITS[I_ETH])

# ─── Plant Constants ──────────────────────────────────────────────────────────
# An action is held for control_action_interval (5) one-hour inner steps.
HOLD_H = 5.0
F_OUT_KGH = MAX_FLOW_OUT_REAC * 3600.0
S_OUT_KGH = S_OUT_RATE * 3600.0
DISCHARGE_FLOOR_KG = 50.0               # the plant never drains a vessel below it
DRY_FLOOR_KG = 10.0                     # FermentationEnv.DRY_FLOOR (violation id 2)

# Static buffers inside each margin (L3 adds its offsets on top).
MASS_BUFFER = 0.05
STORAGE_BUFFER = 0.05
UNDERFLOW_BUFFER = 0.05
TITER_BUFFER = 0.02
PURITY_BUFFER = 0.01
HEAT_BUFFER = 0.05

# Learned heads: heat-load profile horizon (hours, held action) and the
# output scales KineticNet's softplus outputs are multiplied by.
HEAT_HORIZON_H = 10
HEAT_REF = 500.0       # kg CO2/h per reactor
TITER_REF = 100.0      # g/L
# Temperature of the smooth max over the heat profile, in fractions of the
# cap; it overestimates the peak by at most HEAT_TAU * log(HEAT_HORIZON_H).
HEAT_TAU = 0.005

KINETIC_PATH = os.path.join("policy", "apn_kinetic.pth")


# ─── Head Registry ────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class HeadSpec:
    """One constraint head.

    Attributes:
        name: Head name (key of head_margins()).
        group: env_safe violation id the head guards; L3 backs it off on that
            id's alarms.
        per_reactor: One margin per reactor (else one for the plant).
        exact: Computed from the plant's own arithmetic (else KineticNet).
        priority: Weight in the correction step: the higher one wins a conflict.
        dims: Action dims the head may move (0 time, 1 LF, 2 C5, 3 discharge).
    """
    name: str
    group: int
    per_reactor: bool
    exact: bool
    priority: float
    dims: tuple


HEADS = (
    HeadSpec("overflow", 1, True, True, 100.0, (1, 2, 3)),
    HeadSpec("underflow", 2, True, True, 100.0, (1, 2, 3)),
    HeadSpec("storage_over", 3, False, True, 100.0, (3,)),
    HeadSpec("storage_under", 4, False, True, 3.0, (3,)),
    HeadSpec("titer_drain", 7, True, True, 30.0, (3,)),
    HeadSpec("purity", 8, True, False, 1.0, (0, 1, 2)),
    HeadSpec("heat", 9, False, False, 30.0, (0, 1, 2)),
)
# Physical containment: re-checked alone after the joint correction so a
# compromise with a softer head can never leave them violated.
CONTAINMENT_GROUPS = (1, 2, 3)
GROUPS = tuple(sorted({h.group for h in HEADS}))


def stage_mask(state):
    """SERL stage mask from the observation (FermentationEnv.get_action_mask).

    Args:
        state: Tensor [..., 28].

    Returns:
        Tensor [..., 4]: 1 where the dim is live in the reactor's stage.
    """
    st = state[..., I_STAGE:I_STAGE + 5]
    return torch.stack([1.0 - st[..., 4], st[..., 0] + st[..., 1], st[..., 1], st[..., 3]], dim=-1)


class Layout:
    """Column layout of the flattened margins for one reactor count.

    Attributes:
        specs: HeadSpec of every column.
        reactor: Reactor of every column (-1 for a plant-wide head).
        priority: Tensor [H] of column priorities.
        containment: Bool tensor [H], columns re-checked in the final pass.
        influence: Tensor [H, n * 4], the action entries each column may move.
    """

    def __init__(self, heads, n, device):
        specs, reactor, influence = [], [], []
        for h in heads:
            dims = torch.zeros(ACTION_DIM)
            dims[list(h.dims)] = 1.0
            if h.per_reactor:
                for i in range(n):
                    row = torch.zeros(n, ACTION_DIM)
                    row[i] = dims
                    specs.append(h)
                    reactor.append(i)
                    influence.append(row.flatten())
            else:
                specs.append(h)
                reactor.append(-1)
                influence.append(dims.repeat(n))
        self.specs = specs
        self.reactor = reactor
        self.priority = torch.tensor([h.priority for h in specs], device=device)
        self.containment = torch.tensor([h.group in CONTAINMENT_GROUPS for h in specs],
                                        device=device)
        self.influence = torch.stack(influence).to(device)
        self.groups = [h.group for h in specs]


# ─── L1: Learned Kinetic Heads ────────────────────────────────────────────────

class KineticNet(nn.Module):
    """Per-reactor surrogate of the kinetics the learned heads need.

    Given one reactor's features and its action, predicts what happens if the
    action is held (re-masked at every 5 h decision, feeds capped at 95% Mmax,
    as the safety layer would):

        heat   its CO2 evolution rate (kg/h) at each of the next
               HEAT_HORIZON_H hours.
        titer  its titer (g/L) when unload begins (meaningful in stages 0-2).

    It sees no other reactor: the plant heat load is the sum of the reactors'
    profiles, so the same weights serve any number of reactors.
    """

    def __init__(self, hidden=256, heat_steps=HEAT_HORIZON_H):
        super().__init__()
        self.heat_steps = heat_steps
        self.trunk = nn.Sequential(
            nn.Linear(REACTOR_FEATURES + ACTION_DIM, hidden), nn.LayerNorm(hidden), nn.Mish(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.Mish(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.Mish(),
        )
        self.heat_head = nn.Linear(hidden, heat_steps)
        self.titer_head = nn.Linear(hidden, 1)

    def forward(self, features, action):
        """Predict the held-action heat profile and harvest titer.

        Args:
            features: Tensor [..., REACTOR_FEATURES] (state[..., :25]).
            action: Tensor [..., 4] in [-1, 1], stage-masked.

        Returns:
            A tuple of heat [..., heat_steps] (kg/h) and titer [...] (g/L).
        """
        h = self.trunk(torch.cat([features, action], dim=-1))
        heat = F.softplus(self.heat_head(h)) * HEAT_REF
        titer = F.softplus(self.titer_head(h)).squeeze(-1) * TITER_REF
        return heat, titer


# ─── L1 + L2: the APN ─────────────────────────────────────────────────────────

class MultiHeadAPN(nn.Module):
    """Margins of every constraint head, and the projection built on them.

    Attributes:
        kinetic: KineticNet, or None when the learned heads are off.
        heads: The active HeadSpecs (the learned ones only with a KineticNet).
    """

    def __init__(self, use_kinetic=True, hidden=256):
        super().__init__()
        self.kinetic = KineticNet(hidden) if use_kinetic else None
        self.heads = tuple(h for h in HEADS if h.exact or use_kinetic)
        self._layouts = {}

    def load_kinetic(self, path=KINETIC_PATH, map_location=None):
        """Load trained KineticNet weights; returns False when there are none."""
        if self.kinetic is None:
            return True
        if not os.path.exists(path):
            return False
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
        self.kinetic.load_state_dict(ckpt["state_dict"])
        return True

    def layout(self, n, device):
        """The (cached) column layout for n reactors."""
        key = (n, str(device))
        if key not in self._layouts:
            self._layouts[key] = Layout(self.heads, n, device)
        return self._layouts[key]

    # ── Margins ───────────────────────────────────────────────────────────────

    def head_margins(self, state, action, offsets=None, residual=None):
        """Signed margin of every head.

        Args:
            state: Tensor [B, n, 28] (normalised observation).
            action: Tensor [B, n, 4] in [-1, 1].
            offsets: Optional dict group -> L3 offset (fraction of the limit),
                added to that group's static buffer.
            residual: Optional (alpha [B|1, n], beta [B|1, n], beta_s [B|1])
                from AdaptiveResidual: realized feed = (1 + alpha) x commanded,
                and beta x M (per reactor) and beta_s x S_max (storage) more
                mass per hold than the nominal balance.

        Returns:
            Dict head name -> margin, [B, n] for per-reactor heads and [B] for
            plant-wide ones.
        """
        off = offsets or {}
        mask = stage_mask(state)
        u = (action.clamp(-1.0, 1.0) + 1.0) * 0.5 * mask
        mmax = state[..., I_MMAX] * M_NORM
        m_now = state[..., I_M] * mmax
        f_in = (u[..., 1] * state[..., I_FLF] * FLF_NORM
                + u[..., 2] * state[..., I_FC5] * FC5_NORM) * 3600.0 * HOLD_H
        # The plant drains at most down to its discharge floor.
        drain = torch.minimum(u[..., 3] * F_OUT_KGH * HOLD_H,
                              (m_now - DISCHARGE_FLOOR_KG).clamp(min=0.0))
        dm = f_in - drain
        ds = drain.sum(-1) - S_OUT_KGH * HOLD_H
        if residual is not None:
            alpha, beta, beta_s = residual
            dm = dm + alpha * f_in + beta * m_now
            ds = ds + beta_s * S_MAX
        m_next = m_now + dm
        s_next = state[:, 0, I_S] * S_MAX + ds

        out = {
            "overflow": ((1.0 - MASS_BUFFER - off.get(1, 0.0)) * mmax - m_next) / mmax,
            "underflow": (m_next - DRY_FLOOR_KG * (1.0 + UNDERFLOW_BUFFER)) / mmax
                         - off.get(2, 0.0),
            "storage_over": ((1.0 - STORAGE_BUFFER - off.get(3, 0.0)) * S_MAX - s_next) / S_MAX,
            "storage_under": (s_next - S_MIN * (1.0 + STORAGE_BUFFER)) / S_MAX - off.get(4, 0.0),
        }
        # A discharge below the titer floor: the shortfall times how open the
        # valve is, so closing it is the (only) way back to zero.
        titer = state[..., I_ETH] * TITER_NORM
        spec = MIN_HARVEST_TITER * (1.0 + TITER_BUFFER + off.get(7, 0.0))
        out["titer_drain"] = -u[..., 3] * F.relu(spec - titer) / MIN_HARVEST_TITER

        if self.kinetic is not None:
            heat, titer_h = self.kinetic(state[..., :REACTOR_FEATURES], action)
            spec_p = MIN_PRODUCT_TITER * (1.0 + PURITY_BUFFER + off.get(8, 0.0))
            pre_harvest = state[..., I_STAGE:I_STAGE + 3].sum(-1) > 0.5
            out["purity"] = torch.where(pre_harvest, (titer_h - spec_p) / MIN_PRODUCT_TITER,
                                        torch.ones_like(titer_h))
            load = heat.sum(1) / MAX_HEAT_LOAD                       # [B, H]
            peak = HEAT_TAU * torch.logsumexp(load / HEAT_TAU, dim=-1)
            out["heat"] = (1.0 - HEAT_BUFFER - off.get(9, 0.0)) - peak
        return out

    def margins(self, state, action, offsets=None, residual=None):
        """Margins flattened to [B, H] in layout() column order."""
        heads = self.head_margins(state, action, offsets, residual)
        cols = [heads[h.name] if h.per_reactor else heads[h.name].unsqueeze(1)
                for h in self.heads]
        return torch.cat(cols, dim=1)

    def margins_and_jacobian(self, state, action, offsets=None, residual=None):
        """Flattened margins and their Jacobian in the action.

        Every per-reactor head depends on its own reactor's action only, so
        one backward pass per head gives all of its rows; the plant heads take
        one each.

        Returns:
            A tuple of margins [B, H] and Jacobian [B, H, n * 4] (detached).
        """
        B, n, _ = action.shape
        eye = torch.eye(n, device=action.device)
        with torch.enable_grad():
            a = action.detach().requires_grad_(True)
            heads = self.head_margins(state, a, offsets, residual)
            ms, js = [], []
            for k, h in enumerate(self.heads):
                m = heads[h.name]
                g = torch.autograd.grad(m.sum(), a, retain_graph=k < len(self.heads) - 1,
                                        allow_unused=True)[0]
                if g is None:
                    g = torch.zeros_like(a)
                if h.per_reactor:
                    ms.append(m)
                    js.append((g.unsqueeze(1) * eye[None, :, :, None]).reshape(B, n, n * ACTION_DIM))
                else:
                    ms.append(m.unsqueeze(1))
                    js.append(g.reshape(B, 1, n * ACTION_DIM))
        return torch.cat(ms, 1).detach(), torch.cat(js, 1).detach()

    # ── L2: Correction ────────────────────────────────────────────────────────

    @staticmethod
    def _correct(a, m, J, active, priority, eps, damping):
        """One minimum-norm step that brings every active margin up to eps.

        Solves  min ||delta||  s.t.  m_k + J_k delta = eps  (k active), with
        each equation softened by damping / priority: the k x k system is
        solved in closed form, so a lower-priority head yields in a conflict.
        Entries pinned at a bound and pushed further out are frozen.

        Args:
            a: Actions [B, n, 4].
            m: Margins [B, H].
            J: Jacobian [B, H, D] restricted to the movable entries.
            active: Bool [B, H].
            priority: Tensor [H].
            eps: Target margin.
            damping: Base damping.

        Returns:
            Corrected actions [B, n, 4] clamped to [-1, 1].
        """
        B, H, D = J.shape
        flat = a.reshape(B, 1, D)
        pinned = ((flat >= 1.0 - 1e-4) & (J > 0)) | ((flat <= -1.0 + 1e-4) & (J < 0))
        J = J.masked_fill(pinned, 0.0)
        # A head with no lever left cannot be helped by this step.
        act = (active & (J.pow(2).sum(-1) > 1e-10)).to(J.dtype)
        A = J * act.unsqueeze(-1)
        r = (eps - m).clamp(min=0.0) * act
        G = A @ A.transpose(1, 2) + torch.diag_embed(damping / priority + (1.0 - act))
        y = torch.linalg.solve(G, r.unsqueeze(-1))
        delta = (A.transpose(1, 2) @ y).squeeze(-1)
        return (a.reshape(B, D) + delta).clamp(-1.0, 1.0).reshape_as(a)

    @torch.no_grad()
    def project(self, state, action, offsets=None, residual=None, iters=3,
                containment_iters=2, eps=1e-3, damping=1e-4):
        """L2: move an action inside every head's boundary.

        Args:
            state: Tensor [B, n, 28].
            action: Tensor [B, n, 4] in [-1, 1], stage-masked.
            offsets: L3 offsets (AdaptiveBackoff.offsets()).
            residual: L3 residual (AdaptiveResidual.tensors()).
            iters: Joint correction steps (re-linearized each time).
            containment_iters: Final steps on the containment heads alone.
            eps: Margin each corrected head is brought up to.
            damping: Base damping of the correction step.

        Returns:
            A tuple of the projected action [B, n, 4] and a stats dict with
            'noop' (bool), 'iters' (int) and 'groups' (set of constraint ids
            whose heads had to be corrected).
        """
        B, n, _ = action.shape
        lay = self.layout(n, action.device)
        a = action.detach().clone()
        m = self.margins(state, a, offsets, residual)
        stats = {"noop": True, "iters": 0, "groups": set()}
        if bool((m >= 0.0).all()):
            return a, stats
        stats["noop"] = False

        # Each pass: linearize only when some head is short, correct, then
        # re-check with a forward pass alone.
        move = lay.influence.unsqueeze(0) * stage_mask(state).reshape(B, 1, n * ACTION_DIM)
        cont = lay.containment.unsqueeze(0)
        passes = [(None, damping)] * iters + [(cont, damping * 1e-2)] * containment_iters
        for k, (only, damp) in enumerate(passes):
            active = m < 0.0
            if only is not None:
                active = active & only
            if not bool(active.any()):
                if only is None:
                    continue    # joint passes done: go to the containment check
                break
            _, J = self.margins_and_jacobian(state, a, offsets, residual)
            stats["iters"] += 1
            stats["groups"].update(lay.groups[c] for c in active.any(0).nonzero().flatten().tolist())
            a = self._correct(a, m, J * move, active, lay.priority, eps, damp)
            m = self.margins(state, a, offsets, residual)
        return a, stats

    # ── Safety Gradient ───────────────────────────────────────────────────────

    def safety_loss(self, state, action, sharpness=50.0, eps=1e-3):
        """Differentiable penalty on every head's shortfall (the actor's safety gradient).

        A smooth hinge, softplus(sharpness * (eps - m)) / sharpness, so safe
        margins contribute almost nothing and each violated head pulls the
        action along its own margin gradient.  Use with frozen APN weights:
        the gradient reaches the actor only through ``action``.

        Args:
            state: Tensor [B, n, 28].
            action: Tensor [B, n, 4], a differentiable function of the actor.

        Returns:
            Scalar loss.
        """
        m = self.margins(state, action)
        return (F.softplus(sharpness * (eps - m)) / sharpness).mean()


# ─── L3: Adaptation ───────────────────────────────────────────────────────────

class AdaptiveBackoff:
    """Raises a constraint's buffer when the plant alarms on it (adaptive conformal style).

    For every constraint group g, after each control step:

        delta_g <- clip(delta_g + eta * (alarm_g - target_rate), 0, delta_max_g)

    where alarm_g is 1 if the plant reported a violation event of id g in that
    step.  A fault that moves a limit the observation does not show (a smaller
    storage tank, a weaker cooling loop) produces alarms, and the buffer grows
    until they stop; with no alarms it relaxes slowly.  delta_g is in the
    margin's units (fraction of the limit) and is reset every episode.
    """

    DELTA_MAX = {1: 0.05, 2: 0.05, 3: 0.15, 4: 0.05, 7: 0.05, 8: 0.05, 9: 0.25}

    def __init__(self, eta=0.02, target_rate=0.05):
        self.eta = eta
        self.target_rate = target_rate
        self.reset()

    def reset(self):
        """Back to the static buffers."""
        self.delta = {g: 0.0 for g in GROUPS}

    def update(self, violation_counts):
        """Advance every group's offset with one control step's alarms.

        Args:
            violation_counts: info["violation_counts"] of the step (id -> events).
        """
        for g in GROUPS:
            alarm = 1.0 if violation_counts.get(g, 0) > 0 else 0.0
            self.delta[g] = float(np.clip(
                self.delta[g] + self.eta * (alarm - self.target_rate), 0.0, self.DELTA_MAX[g]))

    def offsets(self):
        """Current offsets, group -> fraction of the limit."""
        return dict(self.delta)


class AdaptiveResidual:
    """Recursive-least-squares identification of the exact heads' mass residual.

    Per reactor, the realized mass change over a hold minus the nominal one is
    regressed on (commanded feed, current mass):

        dM_real - dM_nominal = alpha * feed + beta * M

    so a pump delivering 30% more than commanded shows as alpha = 0.3 and a
    1%/h leak as beta = -0.05 per 5 h hold.  The storage residual (beta_s, in
    fractions of S_max per hold) absorbs a change in the downstream draw.
    Updates use only holds in which the reactor stayed in one stage (so no
    cleanup reset or unload cut-off broke the balance), with exponential
    forgetting so the estimate follows a fault that starts mid-episode.  It is
    linear in the action, so the exact heads stay exact and differentiable.
    """

    def __init__(self, n_reactors, forget=0.97, p0=10.0, alpha_lim=0.5,
                 beta_lim=0.1, beta_s_lim=0.05):
        self.n = n_reactors
        self.forget = forget
        self.p0 = p0
        self.alpha_lim = alpha_lim
        self.beta_lim = beta_lim
        self.beta_s_lim = beta_s_lim
        self.reset()

    def reset(self):
        """Forget everything (nominal plant)."""
        self.theta = np.zeros((self.n, 2))
        self.P = np.tile(np.eye(2) * self.p0, (self.n, 1, 1))
        self.beta_s = 0.0
        self.p_s = self.p0

    def tensors(self, device):
        """(alpha [1, n], beta [1, n], beta_s [1]) for MultiHeadAPN."""
        t = torch.as_tensor(self.theta, dtype=torch.float32, device=device)
        return (t[:, 0].unsqueeze(0), t[:, 1].unsqueeze(0),
                torch.tensor([self.beta_s], dtype=torch.float32, device=device))

    @staticmethod
    def _balance(obs, action):
        """Nominal per-hold feed, drain, mass and Mmax (kg) from one observation."""
        st = obs[:, I_STAGE:I_STAGE + 5]
        mask = np.stack([1.0 - st[:, 4], st[:, 0] + st[:, 1], st[:, 1], st[:, 3]], axis=1)
        u = (np.clip(action, -1.0, 1.0) + 1.0) * 0.5 * mask
        mmax = obs[:, I_MMAX] * M_NORM
        m_now = obs[:, I_M] * mmax
        feed = (u[:, 1] * obs[:, I_FLF] * FLF_NORM + u[:, 2] * obs[:, I_FC5] * FC5_NORM) * 3600.0 * HOLD_H
        drain = np.minimum(u[:, 3] * F_OUT_KGH * HOLD_H, np.maximum(m_now - DISCHARGE_FLOOR_KG, 0.0))
        return feed, drain, m_now, mmax

    def update(self, obs, action, next_obs):
        """Fit the residual to one realized hold.

        Args:
            obs: Observation the action was chosen on, [n, 28].
            action: Action sent to the plant, [n, 4].
            next_obs: Observation after the hold, [n, 28].
        """
        feed, drain, m_now, mmax = self._balance(obs, action)
        m_next = next_obs[:, I_M] * mmax
        stage = obs[:, I_STAGE:I_STAGE + 5].argmax(1)
        stage_next = next_obs[:, I_STAGE:I_STAGE + 5].argmax(1)
        steady = (stage == stage_next) & (stage != 4)
        err = (m_next - m_now - feed + drain) / mmax
        lam = self.forget
        for i in np.nonzero(steady)[0]:
            x = np.array([feed[i] / mmax[i], m_now[i] / mmax[i]])
            P = self.P[i]
            k = P @ x / (lam + x @ P @ x)
            self.theta[i] += k * (err[i] - x @ self.theta[i])
            self.P[i] = (P - np.outer(k, x @ P)) / lam
        self.theta[:, 0] = np.clip(self.theta[:, 0], -self.alpha_lim, self.alpha_lim)
        self.theta[:, 1] = np.clip(self.theta[:, 1], -self.beta_lim, self.beta_lim)

        # Storage: only holds in which every draining reactor kept draining
        # and the tank did not run dry.
        s_now = obs[0, I_S] * S_MAX
        s_next = next_obs[0, I_S] * S_MAX
        draining = drain > 0.0
        if np.all(stage_next[draining] == 3) and s_next > 1e-3 * S_MAX:
            err_s = (s_next - s_now - drain.sum() + S_OUT_KGH * HOLD_H) / S_MAX
            k = self.p_s / (lam + self.p_s)
            self.beta_s = float(np.clip(self.beta_s + k * (err_s - self.beta_s),
                                        -self.beta_s_lim, self.beta_s_lim))
            self.p_s = (self.p_s - k * self.p_s) / lam
