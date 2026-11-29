"""Study settings: training protocol, constraints, noise, scenarios and component configs."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import itertools
from dataclasses import dataclass

# ─── Local ────────────────────────────────────────────────────────────────────
from envs.disturbances import EVAL_DISTURBANCES, FAULT_PATTERNS

# ─── Training Protocol (mirrors experiments.train) ─────────────────────────────────
N_REACTORS = 3
K_EPOCHS = 3
EPS_CLIP = 0.2
GAMMA = 0.95
LR_ACTOR_INIT = 5e-5
LR_ACTOR_MIN = 1e-5
LR_CRITIC_INIT = 1e-4
INITIAL_ENTROPY = 0.05
MIN_ENTROPY = 1e-5

# main.TRAIN_EPISODES.  The LR and entropy schedules span this many episodes,
# so a shorter ablation budget follows the main model's schedule instead of a
# compressed one.
SCHEDULE_EPISODES = 50000

# ─── Study Defaults ───────────────────────────────────────────────────────────
DEFAULT_EPISODES = 3000
DEFAULT_EVAL_EPISODES = 100
DEFAULT_SEEDS = [0, 1, 2, 3, 4]
# Fastest on a 16-thread CPU + one GPU (full config, measured episodes/s over
# all workers): 1 -> 0.54, 4 -> 1.67, 8 -> 2.98, 10 -> 3.78, 12 -> 3.59;
# beyond that the per-step projection and simulator contend for the cores.
DEFAULT_WORKERS = 10

# Evaluation reseeds with seed + offset so its sampling noise does not depend
# on how training consumed the RNG.
EVAL_SEED_OFFSET = 10_000

# Bumped whenever a change invalidates trained runs (plant, constraints or
# agent); a run trained under another version is retrained, not re-evaluated.
# 2: heat-removal constraint (id 9) and the multi-head APN.
# 3: lower soft walls, depth-graded spikes and lagrange_max 2 (commits 245c0bf, bce2bfe).
# 4: violations priced by the multipliers alone; fixed per-violation penalties
#    only in the no-Lagrangian case study.
# 5: training logs carry the violation burden and net production.
STUDY_VERSION = 5

# ─── Paired Statistics (Meta-RL's, metarl/training/config.py) ──────────────────
# Two-sided 95% t critical values by degrees of freedom (1.960 beyond 30).
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
       8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
       14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
       20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
       26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}
# A significant gap smaller than this fraction of the reference is "tiny".
PRACTICAL_MIN_REL_EFFECT = 0.01

# ─── Learning Metrics Per Layer (training logs) ───────────────────────────────
# Exploration cost: limit-hours of violation over the first EARLY_EPISODES
# training episodes (the projection's job while the policy is still random).
EARLY_EPISODES = 300
# End-of-training window for the APN no-op rate (the safety gradient: how often
# the policy's own action needs no correction) and the illegal command rate
# (the mask: how often the policy still commands stage-locked flows).
FINAL_EPISODES = 100

# A raw command on a stage-locked dimension counts as illegal when it differs
# from the interlock default by more than this, in [-1, 1] action units (2.5%
# of the flow range).
ILLEGAL_CMD_TOL = 0.05

# Violation IDs reported by FermentationEnv.step() in info["violation_counts"].
VIOLATION_NAMES = {
    1: "reactor_overflow", 2: "reactor_underflow", 3: "storage_overflow",
    4: "storage_underflow", 5: "instability", 6: "mass_balance",
    7: "harvest_titer", 8: "product_purity", 9: "heat_load",
}
VIOLATION_LABELS = {
    "reactor_overflow": "Reactor overflow", "reactor_underflow": "Reactor underflow",
    "storage_overflow": "Storage overflow", "storage_underflow": "Storage underflow",
    "instability": "Instability", "mass_balance": "Mass balance",
    "harvest_titer": "Harvest titer floor", "product_purity": "Product purity",
    "heat_load": "Heat-removal capacity",
}

# ─── Evaluation Noise (mirrors experiments.evaluate.run_evaluation()) ─────────────────────────
NOISE_MODES = ("none", "action", "state")
NOISE_LABELS = {"none": "No noise", "action": "Action noise", "state": "State noise"}
DEFAULT_NOISE_STD = 0.05

# Action dims that drive physical flows (LF feed, C5 feed, product outflow).
FEED_DIMS = [1, 2, 3]
# Measured observation dims: concentrations and mass (0-15) plus the global
# storage and feedstock levels (25-27).  Stage, credit and hardware limits are
# known exactly and stay clean.
STATE_NOISE_DIMS = list(range(16)) + [25, 26, 27]

# ─── Evaluation Scenarios ─────────────────────────────────────────────────────
# The noise modes run on the nominal plant; every disturbance scenario
# "<kind>_<pattern>" runs without noise.
DEFAULT_FAULT_PATTERNS = ("step",)
SCENARIO_ORDER = list(NOISE_MODES) + [f"{d}_{p}" for d in EVAL_DISTURBANCES
                                      for p in FAULT_PATTERNS]


def scenario_names(disturbances, patterns):
    """Every evaluation scenario: the noise modes, then each kind x pattern."""
    return list(NOISE_MODES) + [f"{d}_{p}" for d in disturbances for p in patterns]


def parse_scenario(name):
    """Split a scenario into (noise mode, disturbance label, pattern)."""
    if name in NOISE_MODES:
        return name, None, None
    label, pattern = name.rsplit("_", 1)
    return "none", label, pattern


def scenario_label(name):
    """Short human-readable scenario name for tables and plots."""
    if name in NOISE_MODES:
        return NOISE_LABELS[name]
    label, pattern = name.rsplit("_", 1)
    label = label.replace("_", " ").capitalize()
    return label if pattern == "step" else f"{label} ({pattern})"


# ─── Ablation Configurations ──────────────────────────────────────────────────

COMPONENTS = ("gru", "attn", "lagrangian", "mask", "proj", "kin", "adapt", "grad")
COMPONENT_LABELS = {"gru": "GRU", "attn": "cross-attn", "lagrangian": "Lagrangian",
                    "mask": "mask", "proj": "projection", "kin": "learned heads",
                    "adapt": "adaptation", "grad": "safety gradient"}


@dataclass(frozen=True)
class AblationConfig:
    """Which Safe PPO components are active in one variant.

    Attributes:
        gru: Recurrent memory (hidden state carried across timesteps).
        attn: Cross-reactor attention (information exchange between reactors).
        lagrangian: Adaptive Lagrange multipliers in the environment.
        mask: L0, SERL stage mask applied to the policy distribution.
        proj: L2, APN projection of every action.
        kin: The APN's learned heads (purity, heat) and their refresh.
        adapt: L3, adaptive buffers and residual.
        grad: The APN's safety gradient in the PPO update.
    """
    gru: bool = True
    attn: bool = True
    lagrangian: bool = True
    mask: bool = True
    proj: bool = True
    kin: bool = True
    adapt: bool = True
    grad: bool = True

    @property
    def removed(self):
        """Components switched off in this variant, in COMPONENTS order."""
        return [c for c in COMPONENTS if not getattr(self, c)]

    @property
    def name(self):
        """Identifier used on the command line and in output paths."""
        if not self.removed:
            return "full"
        if len(self.removed) == len(COMPONENTS):
            return "none"
        return "no_" + "_".join(self.removed)

    @property
    def label(self):
        """Human-readable name for tables and plots."""
        if not self.removed:
            return "Full"
        if len(self.removed) == len(COMPONENTS):
            return "w/o all"
        return "w/o " + " + ".join(COMPONENT_LABELS[c] for c in self.removed)


# Every combination, ordered full -> single ablations -> pairs -> ... -> none.
ALL_CONFIGS = {
    cfg.name: cfg for cfg in sorted(
        (AblationConfig(*flags)
         for flags in itertools.product((True, False), repeat=len(COMPONENTS))),
        key=lambda c: (len(c.removed), [COMPONENTS.index(r) for r in c.removed]))
}
LOO_CONFIGS = ["full"] + [f"no_{c}" for c in COMPONENTS]
