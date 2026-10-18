"""Training of the APN's learned heads (apn.KineticNet).

The APN's exact heads are the plant's own arithmetic and are not trained.  The
learned heads regress what one reactor does if its action is held
(am_data_gen.py): its heat-load profile over the next apn.HEAT_HORIZON_H hours
and its titer when unload begins.  Both losses are Huber losses on outputs
scaled by apn.HEAT_REF / apn.TITER_REF; the titer loss is weighted towards the
purity spec, where the purity head's sign is decided.

Usage:
    python am_data_gen.py      # simulate and label the dataset
    python train_am.py         # fit KineticNet -> policy/apn_kinetic.pth
    python validate_am.py      # check the full APN
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import os

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch
import torch.nn.functional as F

# ─── Local ────────────────────────────────────────────────────────────────────
from am_data_gen import DATA_PATH
from apn import HEAT_REF, KINETIC_PATH, TITER_REF, KineticNet
from env_config import MIN_PRODUCT_TITER

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Titer samples within a few g/L of the purity spec weigh up to 3x more.
SPEC_EMPHASIS = 2.0
SPEC_WIDTH = 5.0


def to_tensors(data, device):
    """Dataset dict -> (obs, action, heat, titer, has_titer) tensors on ``device``."""
    titer = np.nan_to_num(data["titer"], nan=0.0)
    return (torch.as_tensor(data["obs"], device=device),
            torch.as_tensor(data["action"], device=device),
            torch.as_tensor(data["heat"], device=device),
            torch.as_tensor(titer, device=device),
            torch.as_tensor(~np.isnan(data["titer"]), device=device))


def kinetic_loss(model, obs, action, heat, titer, has_titer):
    """Huber loss of KineticNet on one batch (scaled targets)."""
    heat_p, titer_p = model(obs, action)
    l_heat = F.smooth_l1_loss(heat_p / HEAT_REF, heat / HEAT_REF, beta=0.02)
    w = (1.0 + SPEC_EMPHASIS * torch.exp(-(titer - MIN_PRODUCT_TITER).abs() / SPEC_WIDTH)) * has_titer
    l_titer = (F.smooth_l1_loss(titer_p / TITER_REF, titer / TITER_REF, beta=0.02, reduction="none")
               * w).sum() / w.sum().clamp(min=1.0)
    return l_heat + l_titer


@torch.no_grad()
def evaluate(model, obs, action, heat, titer, has_titer, batch=16384):
    """Validation metrics: heat MAE/R2, titer MAE and purity-sign accuracy."""
    model.eval()
    hp, tp = [], []
    for i in range(0, len(obs), batch):
        h, t = model(obs[i:i + batch], action[i:i + batch])
        hp.append(h)
        tp.append(t)
    hp, tp = torch.cat(hp), torch.cat(tp)
    res = (hp - heat).pow(2).sum()
    tot = (heat - heat.mean()).pow(2).sum()
    t_true, t_pred = titer[has_titer], tp[has_titer]
    near = (t_true - MIN_PRODUCT_TITER).abs() < SPEC_WIDTH
    sign = (t_pred >= MIN_PRODUCT_TITER) == (t_true >= MIN_PRODUCT_TITER)
    return {
        "heat_mae": float((hp - heat).abs().mean()),
        "heat_r2": float(1.0 - res / tot),
        "titer_mae": float((t_pred - t_true).abs().mean()),
        "purity_sign_acc": float(sign.float().mean()),
        "purity_sign_acc_near_spec": float(sign[near].float().mean()) if near.any() else None,
    }


def fit(model, train, steps, lr, batch=4096, weight_decay=1e-5, val=None, log_every=0):
    """Fit KineticNet for ``steps`` minibatch steps (cosine-decayed AdamW).

    Args:
        model: KineticNet (trained in place).
        train: Tuple from to_tensors().
        steps: Minibatch steps.
        lr: Peak learning rate.
        batch: Minibatch size.
        weight_decay: AdamW weight decay.
        val: Optional validation tuple, evaluated every ``log_every`` steps.
        log_every: Logging period (0: never).

    Returns:
        The last validation metrics (or None).
    """
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.02)
    n = len(train[0])
    metrics = None
    for step in range(1, steps + 1):
        model.train()
        idx = torch.randint(0, n, (batch,), device=train[0].device)
        loss = kinetic_loss(model, *(t[idx] for t in train))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if log_every and val is not None and (step % log_every == 0 or step == steps):
            metrics = evaluate(model, *val)
            print(f"  step {step:6d} | loss {loss.item():.5f} | heat MAE {metrics['heat_mae']:.1f} kg/h "
                  f"R2 {metrics['heat_r2']:.4f} | titer MAE {metrics['titer_mae']:.2f} g/L | "
                  f"purity sign {metrics['purity_sign_acc']:.4f} "
                  f"(near spec {metrics['purity_sign_acc_near_spec']:.3f})", flush=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return metrics


class APNRefiner:
    """DAgger-style refresh of KineticNet on the states the policy visits.

    KineticNet is pretrained on random behaviour.  As the policy improves it
    spends its time in states that behaviour rarely reached, so every ``every``
    PPO updates the refiner relabels a sample of the policy's own (state,
    action) pairs in the vectorized plant, with the actions perturbed so the
    heads keep an accurate gradient around them, and fine-tunes KineticNet on
    them mixed with replayed pretraining data so it does not forget the rest.

    Attributes:
        refreshes: Number of fine-tunes done so far.
    """

    def __init__(self, kinetic, device, every=5, n_label=2048, steps=150, lr=1e-4,
                 buffer_size=20000, replay_size=50000, noise=0.3, seed=0, data_path=DATA_PATH):
        """Set up the buffer and load the replay data.

        Args:
            kinetic: The APN's KineticNet (fine-tuned in place, frozen between refreshes).
            device: Torch device of the KineticNet.
            every: PPO updates between refreshes.
            n_label: Policy pairs relabelled per refresh.
            steps: Fine-tuning minibatch steps per refresh.
            lr: Fine-tuning learning rate.
            buffer_size: Reservoir of the policy's per-reactor (state, action) pairs.
            replay_size: Pretraining pairs kept for replay.
            noise: Std of the Gaussian perturbation of the policy's actions.
            seed: Seed.
            data_path: Pretraining dataset to replay (skipped if missing).
        """
        self.kinetic = kinetic
        self.device = device
        self.every = every
        self.n_label = n_label
        self.steps = steps
        self.lr = lr
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.obs = np.empty((buffer_size, 25), dtype=np.float32)
        self.act = np.empty((buffer_size, 4), dtype=np.float32)
        self.seen = 0
        self.updates = 0
        self.refreshes = 0
        self.replay = None
        if os.path.exists(data_path):
            data = dict(np.load(data_path))
            idx = self.rng.choice(len(data["obs"]), size=min(replay_size, len(data["obs"])),
                                  replace=False)
            self.replay = to_tensors({k: v[idx] for k, v in data.items()}, device)

    def add(self, states, actions):
        """Reservoir-sample the per-reactor pairs of one rollout.

        Args:
            states: Observations [T, n, 28].
            actions: Actions sent to the plant [T, n, 4].
        """
        obs = np.asarray(states, dtype=np.float32)[..., :25].reshape(-1, 25)
        act = np.asarray(actions, dtype=np.float32).reshape(-1, 4)
        size = len(self.obs)
        for o, a in zip(obs, act):
            if self.seen < size:
                slot = self.seen
            else:
                slot = int(self.rng.integers(0, self.seen + 1))
                if slot >= size:
                    self.seen += 1
                    continue
            self.obs[slot] = o
            self.act[slot] = a
            self.seen += 1

    def step(self):
        """Count one PPO update; refresh KineticNet when one is due.

        Returns:
            True if a refresh ran.
        """
        from plant_sim import label, masked_action

        self.updates += 1
        filled = min(self.seen, len(self.obs))
        if self.updates % self.every or filled < self.n_label:
            return False
        idx = self.rng.choice(filled, size=self.n_label, replace=False)
        obs = self.obs[idx]
        stage = obs[:, 16:21].argmax(1)
        action = masked_action(stage, self.act[idx] + self.rng.normal(0.0, self.noise, (len(idx), 4)))
        heat, titer, _ = label(obs, None, action, self.kinetic.heat_steps, workers=1)
        fresh = to_tensors({"obs": obs, "action": action, "heat": heat.astype(np.float32),
                            "titer": titer.astype(np.float32)}, self.device)
        if self.replay is not None:
            pick = torch.randint(0, len(self.replay[0]), (2 * self.n_label,), device=self.device)
            fresh = tuple(torch.cat([f, r[pick]]) for f, r in zip(fresh, self.replay))
        fit(self.kinetic, fresh, self.steps, self.lr, batch=min(1024, len(fresh[0])))
        self.refreshes += 1
        return True


def run_pretraining(data_path=DATA_PATH, out_path=KINETIC_PATH, steps=20000, lr=1e-3,
                    val_frac=0.1, seed=0):
    """Train KineticNet on the generated dataset and save it.

    Args:
        data_path: Dataset from am_data_gen.generate().
        out_path: Checkpoint path.
        steps: Minibatch steps.
        lr: Peak learning rate.
        val_frac: Held-out share.
        seed: Seed.

    Returns:
        Validation metrics of the saved model.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    data = dict(np.load(data_path))
    n = len(data["obs"])
    perm = np.random.default_rng(seed).permutation(n)
    n_val = int(n * val_frac)
    val = to_tensors({k: v[perm[:n_val]] for k, v in data.items()}, device)
    train = to_tensors({k: v[perm[n_val:]] for k, v in data.items()}, device)
    print(f"Training KineticNet on {n - n_val:,} pairs ({n_val:,} held out), device {device}")

    model = KineticNet().to(device)
    metrics = fit(model, train, steps, lr, val=val, log_every=max(steps // 20, 1))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "metrics": metrics}, out_path)
    print(f"Saved {out_path}")
    return metrics


if __name__ == "__main__":
    run_pretraining()
