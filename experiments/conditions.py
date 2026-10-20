"""Randomized training conditions: a random fault and sensor/actuator noise per episode.

Training on the nominal plant alone never produces a delayed-constraint
violation and never hides anything from the GRU (the plant is observed
exactly), so neither the cost duals nor the recurrent memory have anything to
learn.  Each training episode therefore draws

    a fault     envs.disturbances.training_schedule(): an evaluation kind at a
                milder severity and random timings, on TRAINING_FAULT_PROB of
                the episodes;
    noise       Gaussian sensor noise on the measured observation dims and
                multiplicative actuator noise on the flows, each on
                NOISE_PROB of the episodes, with its std drawn from
                [0, NOISE_STD_MAX).

Evaluation (experiments.evaluate, the ablation's scenarios) uses 5% noise and
the full evaluation magnitudes at fixed onsets, outside every range here.
"""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ────────────────────────────────────────────────────────────────────
from envs.disturbances import apply_schedule, training_schedule

# Measured observation dims: concentrations and mass (0-15) plus the global
# storage and feedstock levels (25-27).  Stage, credit, hardware limits and the
# lot ledger (28-29) are known exactly and stay clean.
STATE_NOISE_DIMS = list(range(16)) + [25, 26, 27]
# Action dims that drive physical flows (LF feed, C5 feed, product outflow).
FEED_DIMS = [1, 2, 3]

NOISE_PROB = 0.5
NOISE_STD_MAX = 0.04


class TrainingConditions:
    """Draws and applies one training episode's fault and noise levels.

    Call sample() before env.reset(); pass every observation through
    observe() before the agent sees it and every action through actuate()
    before env.step().  clear() puts the plant back to nominal.

    Attributes:
        rng: np.random.Generator the draws come from.
        label: The current episode's fault ("<kind>_<pattern>") or None.
        state_std: The current episode's sensor-noise std (0: none).
        action_std: The current episode's actuator-noise std (0: none).
    """

    def __init__(self, seed=None, fault_prob=None, noise_prob=NOISE_PROB,
                 noise_std_max=NOISE_STD_MAX):
        """Set up the draws.

        Args:
            seed: Seed of the generator; None draws one from NumPy's global
                RNG, so a run seeded with np.random.seed() is reproducible.
            fault_prob: Probability of a faulted episode (None: the
                disturbances module's TRAINING_FAULT_PROB).
            noise_prob: Probability of each kind of noise in an episode.
            noise_std_max: Upper end of the noise std's range.
        """
        if seed is None:
            seed = int(np.random.randint(2**31 - 1))
        self.rng = np.random.default_rng(seed)
        self.fault_prob = fault_prob
        self.noise_prob = noise_prob
        self.noise_std_max = noise_std_max
        self.label = None
        self.state_std = 0.0
        self.action_std = 0.0

    def sample(self, env):
        """Draw a new episode's conditions and schedule its fault on ``env``."""
        kwargs = {} if self.fault_prob is None else {"fault_prob": self.fault_prob}
        schedule, self.label = training_schedule(self.rng, env.n_reactors, env.max_steps,
                                                 **kwargs)
        apply_schedule(env, schedule)
        self.state_std = self._noise_std()
        self.action_std = self._noise_std()

    def _noise_std(self):
        """One noise std: 0 with probability 1 - noise_prob, else uniform."""
        if self.rng.random() >= self.noise_prob:
            return 0.0
        return float(self.rng.uniform(0.0, self.noise_std_max))

    def clear(self, env):
        """No fault and no noise from now on."""
        env.clear_disturbances()
        self.label = None
        self.state_std = self.action_std = 0.0

    def observe(self, state):
        """The observation with this episode's sensor noise on the measured dims."""
        if self.state_std <= 0.0:
            return state
        noisy = np.array(state, dtype=np.float32, copy=True)
        noisy[:, STATE_NOISE_DIMS] += self.rng.normal(
            0.0, self.state_std, size=(noisy.shape[0], len(STATE_NOISE_DIMS)))
        return noisy

    def actuate(self, action):
        """The action with this episode's multiplicative noise on the flows.

        The noise scales the [0, 1] flow ratio, so a closed valve stays closed.
        """
        if self.action_std <= 0.0:
            return action
        noisy = np.array(action, copy=True)
        ratio = (noisy[:, FEED_DIMS] + 1.0) / 2.0
        ratio *= 1.0 + self.rng.normal(0.0, self.action_std, size=ratio.shape)
        noisy[:, FEED_DIMS] = np.clip(ratio * 2.0 - 1.0, -1.0, 1.0)
        return noisy
