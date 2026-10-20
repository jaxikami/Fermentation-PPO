"""L0 of the safety layer: the state estimate the APN acts on.

The APN's margins are only as good as the state they are computed from.  Under
sensor noise the raw reading of a reactor's mass or broth can sit several
percent away from the truth, which is as wide as the heads' static buffers: the
projection then trusts a reading that is too low and lets the plant overfill.
StateEstimator filters the measured features before the APN sees them:

    predict    the nominal plant (plant_sim.Plant) holds the action actually
               sent for one decision, from the last estimate, plus the storage
               tank's balance (reactor discharges in, the downstream draw out).
    correct    a scalar Kalman update per feature and reactor, with the
               measurement noise R and the model mismatch Q identified online
               from the plant's own readings.

R comes from the one-step prediction error of the raw readings,
e_t = z_t - f(z_{t-1}), pooled over the reactors and a sliding window: sensor
noise makes it white, with E[(e_t - e_{t-1})^2] ~ 6R, while a fault the
nominal model does not know (a leak, a feed-gain error, slower kinetics) makes
it a slowly varying bias that barely moves that difference.  Q is then set so
the filter's own innovations nu = z - prior stay consistent, E[nu^2] = P + Q + R
(the adaptive-Kalman rule): on the nominal plant the model is exact and Q stays
at its floor, a fault inflates the innovations and with them Q and the gain.
Without noise R is ~0 and the gain is 1: the estimate is the reading, so the
safety layer behaves exactly as without the filter.  Medians keep a single jump
(a stage change, a toxin pulse) from being read as noise.

A fresh charge is a known recipe (plant_sim.Plant.fresh): a reactor at the
start of the episode, or one the model did not expect to have been cleaned
and recharged during the hold, starts from that recipe (fed the last action
for the hours its stage credits show have passed), not from a noisy reading.

The posterior standard deviation of every feature is returned too, so the APN
can widen its containment buffers by the estimate's own uncertainty.
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
from collections import deque

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ────────────────────────────────────────────────────────────────────
from envs.config import BASE_CREDITS, S_MAX
from safety.constants import (
    FC5_NORM, FLF_NORM, HOLD_H, I_CREDIT, I_FC5, I_FLF, I_M, I_MMAX, I_S, I_STAGE, M_NORM,
    S_OUT_KGH
)
from safety.plant_sim import Plant

# Filtered features: the 15 concentrations and the mass of every reactor, and
# the plant's storage level.  Stage, credits and hardware are exact.
REACTOR_DIMS = np.arange(I_M + 1)
# Median of a chi-square(1) variable: median(x^2) / 0.455 estimates E[x^2].
_CHI2_MEDIAN = 0.455
# Variance of a reading taken before the noise level is known: far wider than
# any feature's range, so the first filtered update follows the reading.
_P_UNKNOWN = 1.0


class StateEstimator:
    """Kalman filter of the measured features around the nominal plant.

    Attributes:
        window: Decisions of prediction errors kept for the noise estimates.
        q_floor: Minimum model-mismatch std per hold (normalised units).
        min_q_steps: Decisions of innovations needed before Q leaves its floor.
        x: Current estimate [n, 28] (None before the first reading).
        std: Posterior std of the estimate [n, 28] (0 on unfiltered dims).
    """

    def __init__(self, window=24, q_floor=2e-3, min_q_steps=8):
        self.window = window
        self.q_floor = q_floor
        self.min_q_steps = min_q_steps
        # The noise statistics belong to the sensors, not to a batch: they
        # carry over from one episode to the next (reset() keeps them).
        self._hist_de = deque(maxlen=window)
        self.reset()

    def reset(self):
        """Forget the plant's state (a new episode); keep the sensors' noise estimate."""
        self.x = None
        self.std = None
        self._P = None
        self._action = None
        self._prior = None
        self._raw_prior = None
        self._z_prev = None
        self._e_prev = None
        self._hist_nu = deque(maxlen=self.window)

    # ── Noise identification ─────────────────────────────────────────────────

    def _noise(self):
        """Measurement noise R and model mismatch Q per feature, [F] each (None before data)."""
        if not self._hist_de:
            return None, None
        de2 = np.concatenate(list(self._hist_de))           # [k, F]
        r = np.nan_to_num(np.nanmedian(de2, axis=0) / _CHI2_MEDIAN / 6.0, nan=0.0)
        q = np.full_like(r, self.q_floor ** 2)
        if len(self._hist_nu) >= self.min_q_steps:
            # Innovation excess over what the filter expects without Q (a
            # handful of samples is too noisy to tell a mismatch from noise).
            excess = np.concatenate(list(self._hist_nu))     # nu^2 - P_prev, [k, F]
            q = np.maximum(np.nan_to_num(np.nanmedian(excess, axis=0) / _CHI2_MEDIAN - r,
                                         nan=0.0), q)
        return r, q

    # ── Filter ───────────────────────────────────────────────────────────────

    @staticmethod
    def _features(obs):
        """Filtered features [n, F]: reactor dims, then the storage level."""
        return np.concatenate([obs[:, REACTOR_DIMS], obs[:, I_S:I_S + 1]], axis=1)

    def update(self, z):
        """Correct the estimate with a new reading.

        Args:
            z: Observation [n, 28] (possibly noisy).

        Returns:
            A tuple of the estimate [n, 28] (float32) and its posterior std
            [n, 28] (0 on the dims that are not filtered).
        """
        z = np.asarray(z, dtype=np.float64)
        zf = self._features(z)
        n, F = zf.shape
        r = None
        stage = z[:, I_STAGE:I_STAGE + 5].argmax(1)
        if self._prior is None:
            # First reading: the reading itself, as uncertain as the sensors
            # are, except for a fresh charge, which is known.
            r, _ = self._noise()
            xf = zf.copy()
            P = np.broadcast_to(_P_UNKNOWN if r is None else r, zf.shape).copy()
            fresh = (stage == 0) & (z[:, I_CREDIT] >= 1.0 - 1e-6)
            if fresh.any():
                xf[fresh, :-1] = _fresh_charge(z[fresh], np.zeros((int(fresh.sum()), 4)), 0)
                P[fresh, :-1] = self.q_floor ** 2
        else:
            prior_obs, prior = self._prior
            raw_prior = self._raw_prior
            # A reactor whose stage the model got wrong (a stretched turnaround,
            # a hold that never ended) restarts from its reading.
            same = prior_obs[:, I_STAGE:I_STAGE + 5].argmax(1) == stage
            # An unexpected recharge: the recipe, fed since the cleanup ended.
            recharged = ~same & (stage == 0)
            if recharged.any():
                prior = prior.copy()
                prior[recharged, :-1] = _fresh_charge(z[recharged], self._action[recharged])
            e = np.where(same[:, None], zf - raw_prior, np.nan)
            if self._e_prev is not None:
                self._hist_de.append((e - self._e_prev) ** 2)
            self._e_prev = e
            nu = np.where(same[:, None], zf - prior, np.nan)
            self._hist_nu.append(nu ** 2 - self._P)
            r, q = self._noise()
            if r is None:
                xf, P = zf.copy(), np.full_like(zf, _P_UNKNOWN)
            else:
                P_pri = self._P + q
                with np.errstate(invalid="ignore", divide="ignore"):
                    K = np.where(r > 0.0, P_pri / (P_pri + r), 1.0)
                xf = prior + K * (zf - prior)
                P = (1.0 - K) * P_pri
                xf[~same] = zf[~same]
                P[~same] = r
                xf[recharged, :-1] = (prior + K * (zf - prior))[recharged, :-1]
                P[recharged, :-1] = ((1.0 - K) * (self.q_floor ** 2 + q))[recharged, :-1]
        # The storage level is one reading shared by every row.
        xf[:, -1] = xf[:, -1].mean()
        P[:, -1] = P[:, -1].mean()
        xf = np.maximum(xf, 0.0)
        self._P = P
        self._z_prev = z
        # Never less certain than the reading itself (unknown noise counts as none).
        P_out = np.minimum(P, 0.0 if r is None else r)

        x = z.copy()
        x[:, REACTOR_DIMS] = xf[:, :-1]
        x[:, I_S] = xf[:, -1]
        std = np.zeros_like(z)
        std[:, REACTOR_DIMS] = np.sqrt(P_out[:, :-1])
        std[:, I_S] = np.sqrt(P_out[:, -1])
        self.x, self.std = x, std
        return x.astype(np.float32), std.astype(np.float32)

    def predict(self, action):
        """Predict the next reading from the estimate and from the last raw reading.

        Call after the action is chosen (the action actually sent).

        Args:
            action: Action [n, 4] in [-1, 1] (stage-masked, projected).
        """
        if self.x is None:
            return
        self._action = np.asarray(action, dtype=np.float64)
        n = self.x.shape[0]
        obs = np.concatenate([self.x, self._z_prev], axis=0)
        nxt, s_in = _hold(obs, np.concatenate([action, action], axis=0))
        s_out = S_OUT_KGH * HOLD_H / S_MAX
        s = np.maximum(obs[[0, n], I_S] + np.array([s_in[:n].sum(), s_in[n:].sum()]) - s_out, 0.0)
        self._prior = (nxt[:n], np.concatenate([nxt[:n, REACTOR_DIMS], np.full((n, 1), s[0])], 1))
        self._raw_prior = np.concatenate([nxt[n:, REACTOR_DIMS], np.full((n, 1), s[1])], 1)


def _hold(obs, action):
    """Hold ``action`` for one decision in the nominal plant.

    Args:
        obs: Observations [N, 28].
        action: Actions [N, 4] in [-1, 1].

    Returns:
        A tuple of the predicted per-reactor observation [N, 28] (plant-wide
        dims copied) and each reactor's discharge into storage over the hold,
        as a fraction of S_MAX [N].
    """
    plant = Plant.from_obs(obs[:, :25])
    u = (np.clip(action, -1.0, 1.0).astype(np.float64) + 1.0) / 2.0
    out = np.zeros(len(obs))
    for _ in range(int(HOLD_H)):
        plant.step(u)
        out += plant.last_out
    nxt = np.array(obs, dtype=np.float64)
    nxt[:, :25] = plant.obs()
    return nxt, out / S_MAX


def _fresh_charge(obs, action, hours=None):
    """A freshly charged reactor's features, fed ``action`` for ``hours`` hours.

    Args:
        obs: Observations [N, 28] (hardware dims read; credits for ``hours``).
        action: Actions [N, 4] in [-1, 1].
        hours: Hours since the charge, or None to read them from the stage
            credits used up at the action's time multiplier (at most a hold).

    Returns:
        Features [N, 16]: concentrations and mass, normalised.
    """
    plant = Plant.fresh(obs[:, I_MMAX] * M_NORM, obs[:, I_FLF] * FLF_NORM,
                        obs[:, I_FC5] * FC5_NORM)
    u = (np.clip(action, -1.0, 1.0) + 1.0) / 2.0
    if hours is None:
        mult = u[:, 0] * 1.5 + 0.5
        used = np.maximum(1.0 - obs[:, I_CREDIT], 0.0) * BASE_CREDITS[0]
        hours = np.clip(np.rint(used / mult), 0, int(HOLD_H)).astype(int)
    hours = np.broadcast_to(hours, (len(obs),))
    for h in range(int(hours.max(initial=0))):
        live = hours > h
        sub = plant.subset(np.nonzero(live)[0])
        sub.step(u[live])
        plant.C[live], plant.M[live] = sub.C, sub.M
        plant.stage[live], plant.credits[live] = sub.stage, sub.credits
    return plant.obs()[:, :I_M + 1]
