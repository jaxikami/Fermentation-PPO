import os
import torch
import torch.nn as nn
import torch.optim as optim
import concurrent.futures
import matplotlib
from tqdm import tqdm
import numpy as np
import multiprocessing
from collections import deque

from env_config import get_main_reactor_config
from env_bench import FermentationEnvBench
from storage_forecaster import StorageForecaster, WINDOW_SIZE, HORIZON, FEATURE_DIM, ACTION_DIM_TOTAL, extract_features

# Always use a headless backend for file-only plots to avoid Tkinter thread shutdown errors.
matplotlib.use('Agg', force=True)

# Prevent C++ compiler crash on AMD Windows
torch.backends.cudnn.enabled = False
if hasattr(torch.backends, 'miopen'):
    torch.backends.miopen.enabled = False


def _run_episode(env, agent, epsilon):
    """
    Simulates a full episode and collects raw trajectory data.
    Uses e-greedy exploration (epsilon).
    """
    state_t = env.reset()
    if agent is not None:
        agent.reset()
    done = False

    ep_features = []
    ep_actions = []
    ep_s = []

    while not done:
        # State_t comes from env.step as [n_reactors, 28] which extraction expands to [1, n_reactors, 28]
        # before reducing down to a single [1, 25] flat vector representing the whole plant.
        feats = extract_features(state_t).squeeze(0).numpy()  # shape [25]

        storage_mass = state_t[0][25]  # Normalized global S_mass

        ep_features.append(feats)
        ep_s.append(storage_mass)

        if agent is not None and np.random.rand() > epsilon:
            with torch.no_grad():
                out = agent.select_action(state_t)
                action = out[0]
        else:
            action = np.random.uniform(-1.0, 1.0,
                                       (env.n_reactors, env.actionDim))

        action_flat = action.reshape(-1)
        ep_actions.append(action_flat)

        state_t, _, done, _ = env.step(action)

    return ep_features, ep_actions, ep_s


def get_fresh_buffer(n_episodes=200, use_policy=True, provided_agent=None, show_progress=True):
    """
    Collects a fresh dataset asynchronously.
    Creates inputs of window history + final action -> predicted H-step future storage.
    """
    agent = provided_agent
    n_0 = int(n_episodes * 0.40)
    n_01 = int(n_episodes * 0.25)
    n_02 = int(n_episodes * 0.20)
    n_04 = n_episodes - n_0 - n_01 - n_02

    regimes = [
        (n_0, 0.0),
        (n_01, 0.1),
        (n_02, 0.2),
        (n_04, 0.4),
    ]

    all_feat, all_act, all_s = [], [], []

    # Flatten regimes into a list of tasks
    tasks = []
    for count, eps in regimes:
        tasks.extend([eps] * count)

    def _task_worker(eps):
        cfg = get_main_reactor_config()
        local_env = FermentationEnvBench(
            n_reactors=3, Mmax=cfg['Mmax'],
            max_flow_LF=cfg['max_flow_LF'], max_flow_C5=cfg['max_flow_C5']
        )
        return _run_episode(local_env, agent, epsilon=eps)

    max_workers = max(1, multiprocessing.cpu_count() // 2)
    pbar = tqdm(total=n_episodes, desc="Collecting Forecaster Episodes",
                disable=not show_progress)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as internal_executor:
        futures = [internal_executor.submit(
            _task_worker, eps) for eps in tasks]
        for future in concurrent.futures.as_completed(futures):
            f, a, s = future.result()
            all_feat.append(f)
            all_act.append(a)
            all_s.append(s)
            pbar.update(1)
    pbar.close()

    wins, acts, lbls = [], [], []
    for ep_f, ep_a, ep_s in zip(all_feat, all_act, all_s):
        T = len(ep_s)
        for t in range(WINDOW_SIZE - 1, T - HORIZON):
            wins.append(ep_f[t - WINDOW_SIZE + 1: t + 1])
            acts.append(ep_a[t])
            lbls.append(ep_s[t + HORIZON])

    windows = torch.tensor(np.array(wins), dtype=torch.float32)
    actions = torch.tensor(np.array(acts), dtype=torch.float32)
    labels = torch.tensor(np.array(lbls), dtype=torch.float32).unsqueeze(1)

    return windows, actions, labels


def _build_split(windows, actions, labels, val_split, device):
    """
    80/20 train/test random split with overweighted danger loss.
    """
    BUFFER_NORM = 0.05
    N = len(labels)
    perm = torch.randperm(N)
    windows, actions, labels = windows[perm], actions[perm], labels[perm]

    split_idx = int(N * (1 - val_split))
    train_w, val_w = windows[:split_idx].to(
        device), windows[split_idx:].to(device)
    train_a, val_a = actions[:split_idx].to(
        device), actions[split_idx:].to(device)
    train_l, val_l = labels[:split_idx].to(
        device), labels[split_idx:].to(device)

    # 8x importance to trajectories dropping below Buffer threshold target
    wt = torch.ones_like(train_l)
    wt[train_l < BUFFER_NORM] = 8.0

    return train_w, train_a, train_l, wt, val_w, val_a, val_l


def run_pretraining(epochs=8000, batch_size=2048, n_episodes=500, refresh_interval=250, val_split=0.2, load=False,
                    incremental=False, incremental_epochs=200):
    """
    Trains the Deterministic StorageForecaster. 
    Explicitly removes Pytorch AMP logic to prevent C++ compiler deadlock locking the executor.

    Args:
        incremental (bool): When True, performs a short fine-tuning session suitable for
            periodic calls from the PPO training loop.  All burn-in guards and plateau
            early-exit checks are bypassed so the call completes in `incremental_epochs`
            gradient steps.  The checkpoint is always loaded first in this mode.
        incremental_epochs (int): Number of gradient epochs for an incremental session.
    """
    # Incremental mode: clamp epochs, always load, collect a compact buffer.
    if incremental:
        epochs = incremental_epochs
        load = True
        n_episodes = max(50, n_episodes // 5)   # 5× smaller dataset for speed
        refresh_interval = max(50, incremental_epochs)  # single data refresh at the end

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not incremental:
        print(f"[Forecaster Pretrain] Using {device}")

    provided_agent = None
    try:
        from agent_safe import PPO_Agent
        from env_config import get_main_reactor_config
        cfg = get_main_reactor_config()
        # Use the benchmark environment for data generation — no safety layer or
        # forecaster feedback loop, giving cleaner physics-representative trajectories.
        dummy_env = FermentationEnvBench(
            n_reactors=3, Mmax=cfg['Mmax'], max_flow_LF=cfg['max_flow_LF'], max_flow_C5=cfg['max_flow_C5'])
        provided_agent = PPO_Agent(dummy_env.stateDim, dummy_env.actionDim, lr_actor=3e-5, lr_critic=1e-4, gamma=0.99,
                                   K_epochs=20, eps_clip=0.2, entropy_coeff=0.05, latent_dim=dummy_env.actionDim, use_safeguard=False)
        policy_path = os.path.join("policy", "bench_f.pth")
        if os.path.exists(policy_path):
            sd = torch.load(policy_path, map_location=device,
                            weights_only=True)
            provided_agent.policy.load_state_dict(sd)
            provided_agent.policy_old.load_state_dict(sd)
            provided_agent.policy.eval()
            provided_agent.policy_old.eval()
            provided_agent.storage_forecaster = None  # no forecaster in benchmark mode
            if not incremental:
                print("[Load] Resumed Benchmark PPO Agent for data generation.")
    except Exception as e:
        if not incremental:
            print(f"[Warning] Could not initialize Benchmark PPO Agent: {e}")

    model = StorageForecaster().to(device)
    ckpt_path = os.path.join("policy", "storage_forecaster.pth")
    if load and os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(
            ckpt_path, map_location=device, weights_only=True))
        if not incremental:
            print(f"[Load] Resumed model {ckpt_path}")

    # Incremental runs use a lower LR to avoid disrupting already-converged weights.
    init_lr = 5e-4 if incremental else 2e-3
    optimizer = optim.Adam(model.parameters(), lr=init_lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=refresh_interval, T_mult=2, eta_min=1e-6)
    decay_factor = 0.97

    loss_none = nn.SmoothL1Loss(reduction='none', beta=0.005)
    loss_mean = nn.SmoothL1Loss(reduction='mean', beta=0.005)

    best_val_loss = float("inf")
    val_loss_history = deque(maxlen=200)
    full_train_loss = []
    full_val_loss = []
    plateau_counter = 0
    patience = 2 * refresh_interval
    rel_improvement_thr = 1e-4
    success_count = 0
    required_success_epochs = 200
    success_mae_kg_threshold = 4000.0
    # Burn-in guard: skipped entirely during incremental sessions.
    min_training_epochs = 0 if incremental else 2 * refresh_interval

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future_buffer = None

    if not incremental:
        print(f"[Init] Collecting initial memory ({n_episodes} eps)...")
    windows, actions, labels = get_fresh_buffer(
        n_episodes, provided_agent=provided_agent, show_progress=not incremental)
    train_w, train_a, train_l, train_weights, val_w, val_a, val_l = _build_split(
        windows, actions, labels, val_split, device)

    pbar = tqdm(range(epochs), desc="Forecaster Pretrain", disable=incremental)
    for epoch in pbar:

        if epoch % refresh_interval == 0:
            success_count = 0
            if epoch > 0 and future_buffer is not None:
                if not future_buffer.done():
                    pbar.set_postfix_str("Waiting for dataset completion...")
                new_w, new_a, new_l = future_buffer.result()

                # 50 / 50 reservoir swap: keep a random half of the old buffer
                # and mix in the entire new batch.  This prevents stale episodes
                # from dominating gradient updates while maintaining diversity.
                old_w, old_a, old_l = windows.cpu(), actions.cpu(), labels.cpu()
                N_old = len(old_l)
                keep_idx = torch.randperm(N_old)[:N_old // 2]
                windows = torch.cat([old_w[keep_idx], new_w], dim=0)
                actions = torch.cat([old_a[keep_idx], new_a], dim=0)
                labels = torch.cat([old_l[keep_idx], new_l], dim=0)
                train_w, train_a, train_l, train_weights, val_w, val_a, val_l = _build_split(
                    windows, actions, labels, val_split, device)

                for group in optimizer.param_groups:
                    group['lr'] *= decay_factor
                scheduler.base_lrs = [g['lr'] for g in optimizer.param_groups]

            future_buffer = executor.submit(
                get_fresh_buffer, n_episodes, True, provided_agent, False)

        model.train()
        train_loss_accum = 0.0
        indices = torch.randperm(len(train_l), device=device)

        for start in range(0, len(train_l), batch_size):
            idx = indices[start:start+batch_size]
            b_w, b_a, b_l, b_wt = train_w[idx], train_a[idx], train_l[idx], train_weights[idx]

            optimizer.zero_grad()
            # Foward pass NO AMP explicitly
            pred = model(b_w, b_a)
            loss_elem = loss_none(pred, b_l)
            loss = (loss_elem * b_wt).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss_accum += loss.item() * len(idx)

        scheduler.step()
        avg_train_loss = train_loss_accum / len(train_l)

        model.eval()
        with torch.no_grad():
            val_pred = model(val_w, val_a)
            avg_val_loss = loss_mean(val_pred, val_l).item()
            abs_err = torch.abs(val_pred - val_l)
            val_mae_kg = abs_err.mean().item() * 400000.0
            val_max_abs_err_kg = abs_err.max().item() * 400000.0

        val_loss_history.append(avg_val_loss)
        val_loss_ma200 = float(np.mean(val_loss_history))
        
        full_train_loss.append(avg_train_loss)
        full_val_loss.append(avg_val_loss)

        pbar.set_postfix({'val_l1': f"{avg_val_loss:.5f}",
                         'val_l1_ma200': f"{val_loss_ma200:.5f}",
                          'mae_kg': f"{val_mae_kg:,.0f}",
                          'max_kg': f"{val_max_abs_err_kg:,.0f}",
                          'pat': str(plateau_counter)})

        if best_val_loss == float("inf") or val_loss_ma200 < best_val_loss * (1.0 - rel_improvement_thr):
            best_val_loss = val_loss_ma200
            plateau_counter = 0
        elif epoch >= min_training_epochs:
            plateau_counter += 1
        else:
            # Keep counter at zero during the mandatory burn-in period
            plateau_counter = 0

        # Success criterion: keep validation MAE below 7,500 kg for 200 consecutive epochs.
        # (counter resets whenever training data buffer is refreshed).
        if val_mae_kg < success_mae_kg_threshold and epoch >= min_training_epochs:
            success_count += 1
            if success_count >= required_success_epochs:
                print(f"[Done] Converged successfully at epoch {epoch}")
                break
        else:
            success_count = 0

        if plateau_counter > patience and epoch >= min_training_epochs:
            if not incremental:
                print("[Done] Terminated early due to metric plateau.")
            break

    if future_buffer is not None and not future_buffer.done():
        future_buffer.cancel()
    executor.shutdown(wait=True, cancel_futures=True)

    os.makedirs("policy", exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    if not incremental:
        print(f"Saved model to {ckpt_path}")

    if not incremental:
        import matplotlib.pyplot as plt
        os.makedirs("forecast_plot", exist_ok=True)
        plt.figure(figsize=(10, 5))
        plt.plot(full_train_loss, label='Train Loss')
        plt.plot(full_val_loss, label='Val Loss')
        plt.yscale('log')
        plt.title('Storage Forecaster Pretraining Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Smooth L1 Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("forecast_plot/forecaster_loss.png")
        plt.close()
        print("Saved loss curve to forecast_plot/forecaster_loss.png")

        try:
            from validate_forecaster import validate_forecaster
            print("Generating validation trajectory plot...")
            validate_forecaster(n_test_episodes=2, plot_episode=True)
        except Exception as e:
            print(f"Error running validation: {e}")


if __name__ == "__main__":
    run_pretraining()
