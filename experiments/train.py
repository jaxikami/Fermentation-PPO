"""The PPO training loop of main.py (baseline or Safe PPO)."""

# ─── Standard Library ─────────────────────────────────────────────────────────
from collections import deque
import os
import warnings

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch
import tqdm

# ─── Local ────────────────────────────────────────────────────────────────────
from agents.memory import PPOMemory
from agents.networks import device
from experiments.evaluate import run_evaluation
from reporting.csv_log import initialize_csv, log_to_csv
from reporting.training_plots import plot_training_results

warnings.filterwarnings("ignore", category=UserWarning,
                        message=r".*Detected call of `lr_scheduler\.step\(\)` before `optimizer\.step\(\)`.*")


def _load_policy(agent, path):
    """Load a saved policy checkpoint into both of the agent's policy copies."""
    state_dict = torch.load(path, map_location=device, weights_only=True)
    agent.policy.load_state_dict(state_dict)
    agent.policy_old.load_state_dict(state_dict)


def train(cfg):
    """Run the primary PPO training loop and post-training evaluation.

    Primary training loop orchestrating the PPO Reinforcement Learning algorithm.
    Instantiates the heterogeneous multi-reactor environment, configures the strictly 
    tuned RL hyperparameters and Learning Rate schedules, runs continuous trajectory 
    collection rollouts, and executes batch gradient descent optimization. 
    Performance is tracked and recorded to CSV, automatically saving the best actor models.

    Args:
        cfg: RunConfig of the run.

    Returns:
        None. Saves checkpoints, logs training statistics, plots curves, and
        runs final evaluation.
    """
    print(f"--- Training {cfg.label} (Device: {device}) ---")
    env = cfg.make_env()

    # ---------------- PPO and scheduler hyperparameters ----------------
    update_timestep = int(env.max_steps / env.control_action_interval) * 10
    K_epochs = 3
    eps_clip = 0.2
    gamma = 0.95
    lr_actor_init = 5e-5
    lr_actor_min = 1e-5
    lr_critic_init = 1e-4
    initial_entropy = 0.05
    min_entropy = 1e-5

    # ---------------- Early stopping ----------------
    EARLY_STOP_WARMUP = 5000
    EARLY_STOP_PATIENCE = 3000
    min_improvement = 1e-4
    best_avg_reward = -float('inf')
    no_improve_count = 0
    best_saved = False  # this run has written cfg.inter_path

    # ---------------- Agent and memory ----------------
    agent = cfg.make_agent(env, lr_actor_init, lr_critic_init, gamma, K_epochs,
                           eps_clip, initial_entropy)
    memory = PPOMemory()
    # Pre-allocate contiguous numpy buffers sized to one update window.
    # This eliminates per-step Python list growth and the np.array(list)
    # reconstruction overhead at learn() time (see PPOMemory.reserve).
    memory.reserve(update_timestep, env.n_reactors, env.stateDim, env.actionDim)

    # ---------------- LR scheduler ----------------
    # Linear decay: LR falls monotonically from init → min over the full training
    # run, eliminating the periodic restart spikes that caused catastrophic forgetting.
    scheduler = torch.optim.lr_scheduler.LinearLR(
        agent.optimizer,
        start_factor=1.0,
        end_factor=lr_actor_min / lr_actor_init,
        total_iters=cfg.train_episodes
    )

    all_rewards = []
    window_size = 200
    rewards_window = deque(maxlen=window_size)

    # ---------------- Reward component tracking ----------------
    track_keys = ["prod", "constraint", "smoothing", "eff",
                  "eth_harvested", "raw_mat_penalty",
                  "is_feasible", "violation_count"]
    full_comp_history = {k: [] for k in track_keys}
    comp_window = {k: deque(maxlen=100) for k in track_keys}
    global_step = 0
    ep_action_std = 0.0

    log_files = initialize_csv(cfg.log_file, env.n_reactors, env.species_names)
    pbar = tqdm.trange(1, cfg.train_episodes + 1)
    for episode in pbar:
        # Keep critic learning rate above actor floor.
        lr_critic_min = lr_actor_min * 3
        agent.optimizer.param_groups[3]['lr'] = max(
            agent.optimizer.param_groups[3]['lr'], lr_critic_min)

        curr_lr_a = agent.optimizer.param_groups[0]['lr']
        cos_frac = (curr_lr_a - lr_actor_min) / \
            (lr_actor_init - lr_actor_min + 1e-12)
        agent.entropy_coeff = min_entropy + \
            (initial_entropy - min_entropy) * cos_frac

        state = env.reset()
        agent.reset()  # Clear recurrent state buffer at the start of each episode
        ep_reward = 0
        ep_components = {k: 0.0 for k in track_keys}
        ep_violation_ids = set()
        done = False
        episode_safe_actions = []

        while not done:
            # 1) Agent action selection.
            action, latent_z, log_prob, state_aug = agent.select_action(state)
            episode_safe_actions.append(action)

            # 3) Environment step with mapped physical action.
            state, reward, done, info = env.step(action)
            if not cfg.baseline:
                agent.observe(state, info)

            # 2) Store rollout experience (after step so reward is known).
            memory.append(state_aug, latent_z,
                          np.atleast_1d(log_prob), action,
                          reward, done)

            # Accumulate reward components.
            for k in track_keys:
                if k in info:
                    ep_components[k] += info[k]

            if "violation_ids" in info:
                ep_violation_ids.update(info["violation_ids"])

            ep_reward += np.sum(reward)
            global_step += 1

            if global_step % update_timestep == 0:
                agent.learn(memory)
                memory.clear()

        # Perfect run flag: survived full episode horizon.
        is_perfect_run = 1.0 if env.time_step_count >= env.max_steps else 0.0

        # Advance LR schedule after optimizer has already stepped this episode.
        scheduler.step()
        # Safe-action diversity metric.
        if episode_safe_actions:
            ep_action_std = float(np.std(np.stack(episode_safe_actions)))

        all_rewards.append(ep_reward)
        rewards_window.append(ep_reward)

        for k in ep_components:
            val = ep_components[k]

            # Replace with binary episode-level feasibility signal.
            if k == 'is_feasible':
                val = is_perfect_run

            full_comp_history[k].append(val)
            comp_window[k].append(val)

        if ep_violation_ids:
            cv_type_str = "".join(str(vid) for vid in sorted(ep_violation_ids))
        else:
            cv_type_str = "0"

        # Progress bar: episode totals, violation id, and APN projection stats.
        proj_stats = (agent.get_and_reset_proj_stats()
                      if hasattr(agent, 'get_and_reset_proj_stats') else {})
        pbar.set_postfix({
            'Rwd': f'{ep_reward:.3f}',
            'Prod': f'{ep_components["prod"]:.4f}',
            'RawM': f'{ep_components["raw_mat_penalty"]:.4f}',
            'Cons': f'{ep_components["constraint"]:.4f}',
            'Eff': f'{ep_components["eff"]:.2f}',
            'Smth': f'{ep_components["smoothing"]:.2f}',
            'ActStd': f'{ep_action_std:.2f}',
            'CV_type': cv_type_str,
            'CV_cnt': int(ep_components.get("violation_count", 0)),
            # APN projection diagnostics: % of steps that were already safe,
            # and mean gradient iterations when projection was actually needed.
            'P_noop%': f'{100*proj_stats["noop"]/max(proj_stats["calls"],1):.0f}' if proj_stats else '-',
            'P_avgIt': f'{proj_stats["avg_it"]:.1f}' if proj_stats else '-',
        })

        # Early stopping after warmup.
        if episode > EARLY_STOP_WARMUP and len(rewards_window) == window_size:
            avg_reward = np.mean(rewards_window)

            if avg_reward > best_avg_reward * (1 + min_improvement):
                best_avg_reward = avg_reward
                no_improve_count = 0
                os.makedirs(os.path.dirname(cfg.inter_path), exist_ok=True)
                torch.save(agent.policy.state_dict(), cfg.inter_path)
                best_saved = True
            else:
                no_improve_count += 1

            # CSV logging on improvement or periodic checkpoint.
            if no_improve_count == 0 or episode % 500 == 0:
                reward_data = [
                    ep_components.get("prod",             0.0),
                    ep_components.get("constraint",       0.0),
                    ep_components.get("eff",              0.0),
                    ep_components.get("smoothing",        0.0),
                    ep_components.get("eth_harvested",    0.0),
                ]
                if ep_violation_ids:
                    violation_types_encoded = int(
                        "".join(str(vid) for vid in sorted(ep_violation_ids)))
                else:
                    violation_types_encoded = 0
                violation_time_hours = int(
                    ep_components.get("violation_count", 0))
                for i in range(env.n_reactors):
                    material_data = [env.M[i]] + list(env.C[i])
                    log_data = (
                        [episode, ep_reward, avg_reward] +
                        material_data + reward_data +
                        [violation_types_encoded, violation_time_hours]
                    )
                    log_to_csv(log_files[i], log_data)

            if no_improve_count >= EARLY_STOP_PATIENCE:
                print(f"\n[Early Stopping] No improvement for "
                      f"{EARLY_STOP_PATIENCE} episodes. "
                      f"Best avg reward: {best_avg_reward:.3f}")
                break

    # Evaluate the best checkpoint, not the weights early stopping gave up on.
    if best_saved:
        _load_policy(agent, cfg.inter_path)
    os.makedirs(os.path.dirname(cfg.model_path), exist_ok=True)
    torch.save(agent.policy.state_dict(), cfg.model_path)
    plot_training_results(all_rewards, full_comp_history,
                          benchmark=cfg.baseline)
    run_evaluation(env, agent, noise_mode=cfg.eval_noise_mode, benchmark=cfg.baseline)
