"""Run settings of main.py: which agent, how long, and where its outputs go."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import os
from dataclasses import dataclass

# ─── Local ────────────────────────────────────────────────────────────────────
from agents.bench import PPO_Agent as BenchPPO_Agent
from agents.safe import PPO_Agent as SafePPO_Agent
from envs.bench import FermentationEnvBench
from envs.config import get_main_reactor_config
from envs.safe import FermentationEnv


@dataclass(frozen=True)
class RunConfig:
    """One main.py run.

    Attributes:
        baseline: Standard PPO on FermentationEnvBench; else Safe PPO on
            FermentationEnv with its full safety stack.
        train_episodes: Training episodes (the LR and entropy schedules span them).
        n_reactors: Reactors in the plant.
        eval_noise_mode: Evaluation noise: 'action', 'state', 'all' or 'none'.
    """
    baseline: bool
    train_episodes: int = 50000
    n_reactors: int = 3
    eval_noise_mode: str = "action"

    @property
    def label(self):
        return "Standard PPO" if self.baseline else "Safe PPO"

    @property
    def model_path(self):
        """Final checkpoint."""
        return os.path.join("policy", "bench_f.pth" if self.baseline else "safe_f.pth")

    @property
    def inter_path(self):
        """Best-so-far checkpoint saved during training."""
        return os.path.join("policy", "bench_inter.pth" if self.baseline else "safe_inter.pth")

    @property
    def static_phase_path(self):
        """Baseline only: best checkpoint of the static-penalty phase, kept at the switch."""
        return os.path.join("policy", "bench_static_inter.pth")

    @property
    def log_file(self):
        return "training_bench_log.csv" if self.baseline else "training_log.csv"

    def make_env(self):
        """The main heterogeneous plant, in the variant this run's agent trains on."""
        hw = get_main_reactor_config()
        env_cls = FermentationEnvBench if self.baseline else FermentationEnv
        return env_cls(n_reactors=self.n_reactors, Mmax=hw['Mmax'],
                       max_flow_LF=hw['max_flow_LF'], max_flow_C5=hw['max_flow_C5'])

    def make_agent(self, env, lr_actor, lr_critic, gamma, K_epochs, eps_clip, entropy_coeff):
        """This run's agent with the given PPO hyperparameters."""
        args = (env.stateDim, env.actionDim, lr_actor, lr_critic, gamma, K_epochs, eps_clip,
                entropy_coeff)
        if self.baseline:
            return BenchPPO_Agent(*args, latent_dim=env.actionDim)
        return SafePPO_Agent(*args, latent_dim=env.actionDim, use_safeguard=True)
