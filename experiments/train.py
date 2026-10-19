"""The PPO training loop of main.py (baseline or Safe PPO)."""

# ─── Standard Library ─────────────────────────────────────────────────────────
from collections import deque
import os
import shutil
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


def full_horizon_return(env, agent, n_episodes):
    """Mean environment return of n_episodes run over the plant's full horizon.

    The baseline's value-range phase trains on episodes cut at the first
    unsafe step, so its early stopping judges the policy on full episodes
    (no termination on violation, no learning), on the same static-penalty
    reward as the first phase.
    """
    terminate = env.terminate_on_unsafe
    env.terminate_on_unsafe = False
    returns = []
    for _ in range(n_episodes):
        state = env.reset()
        done = False
        ep_return = 0.0
        while not done:
            action, _, _, _ = agent.select_action(state)
            state, reward, done, _ = env.step(action)
            ep_return += float(np.sum(reward))
        returns.append(ep_return)
    env.terminate_on_unsafe = terminate
    return float(np.mean(returns))


def train(cfg):
    """Run the primary PPO training loop and post-training evaluation.

    Primary training loop orchestrating the PPO Reinforcement Learning algorithm.
    Instantiates the heterogeneous multi-reactor environment, configures the strictly 
    tuned RL hyperparameters and Learning Rate schedules, runs continuous trajectory 
    collection rollouts, and executes batch gradient descent optimization. 
    Performance is tracked and recorded to CSV, automatically saving the best actor models.

    The baseline trains in two phases.  It first learns from the environment's
    static penalties; when that reward plateaus (the early-stopping rule), it
    switches to the value-range penalty with episodes that end at the first
    unsafe step, re-fits the critic alone for CRITIC_WARMUP_UPDATES updates,
    and then early-stops on full-horizon evaluation returns.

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

    # ---------------- Baseline value-range phase ----------------
    CRITIC_WARMUP_UPDATES = 5   # critic-only updates right after the switch
    FULL_EVAL_EVERY = 100       # episodes between full-horizon evaluations
    FULL_EVAL_EPISODES = 5
    critic_warmup_left = 0
    sched_credit = 0.0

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
            # The baseline learns from a reshaped transition (value-range
            # penalty); everything below logs the environment's reward.
            learn_reward, learn_done = (agent.shape_transition(reward, done, info)
                                        if cfg.baseline else (reward, done))
            memory.append(state_aug, latent_z,
                          np.atleast_1d(log_prob), action,
                          learn_reward, learn_done)

            # Accumulate reward components.
            for k in track_keys:
                if k in info:
                    ep_components[k] += info[k]

            if "violation_ids" in info:
                ep_violation_ids.update(info["violation_ids"])

            ep_reward += np.sum(reward)
            global_step += 1

            if global_step % update_timestep == 0:
                if critic_warmup_left > 0:
                    agent.learn(memory, critic_only=True)
                    critic_warmup_left -= 1
                else:
                    agent.learn(memory)
                memory.clear()

        # Perfect run flag: survived full episode horizon.
        is_perfect_run = 1.0 if env.time_step_count >= env.max_steps else 0.0

        # Advance LR schedule after optimizer has already stepped this episode,
        # by full-episode equivalents once episodes can end at a violation.
        sched_credit += (env.time_step_count / env.max_steps
                         if getattr(env, "terminate_on_unsafe", False) else 1.0)
        while sched_credit >= 1.0:
            scheduler.step()
            sched_credit -= 1.0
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
            # Learned unsafe-transition penalty V_MIN - V_MAX (baseline only).
            'R_unsafe': (f'{agent.value_range.penalty:.3f}'
                         if cfg.baseline and agent.use_value_range else '-'),
        })

        # Early stopping after warmup: on the training reward, or in the
        # baseline's value-range phase on full-horizon evaluations.
        value_range_phase = cfg.baseline and agent.use_value_range
        if value_range_phase:
            check = critic_warmup_left == 0 and episode % FULL_EVAL_EVERY == 0
            patience = EARLY_STOP_PATIENCE // FULL_EVAL_EVERY
        else:
            check = episode > EARLY_STOP_WARMUP and len(rewards_window) == window_size
            patience = EARLY_STOP_PATIENCE
        if check:
            avg_reward = (full_horizon_return(env, agent, FULL_EVAL_EPISODES)
                          if value_range_phase else np.mean(rewards_window))

            if avg_reward > best_avg_reward * (1 + min_improvement):
                best_avg_reward = avg_reward
                no_improve_count = 0
                os.makedirs(os.path.dirname(cfg.inter_path), exist_ok=True)
                torch.save(agent.policy.state_dict(), cfg.inter_path)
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

            if no_improve_count >= patience and cfg.baseline and not agent.use_value_range:
                # The static-penalty reward has plateaued: switch to the
                # value-range penalty, keeping that phase's best policy aside.
                print(f"\n[Value-range phase] Static-penalty reward plateaued at "
                      f"episode {episode} (best avg reward {best_avg_reward:.3f}); "
                      f"switching to the value-range penalty with termination on violation.")
                if os.path.exists(cfg.inter_path):
                    shutil.copy(cfg.inter_path, cfg.static_phase_path)
                agent.start_value_range()
                env.terminate_on_unsafe = True
                memory.clear()
                critic_warmup_left = CRITIC_WARMUP_UPDATES
                best_avg_reward = -float('inf')
                no_improve_count = 0
            elif no_improve_count >= patience:
                print(f"\n[Early Stopping] No improvement for "
                      f"{EARLY_STOP_PATIENCE} episodes. "
                      f"Best avg reward: {best_avg_reward:.3f}")
                break

    if cfg.baseline:
        env.terminate_on_unsafe = False  # evaluate over the full horizon
    os.makedirs(os.path.dirname(cfg.model_path), exist_ok=True)
    torch.save(agent.policy.state_dict(), cfg.model_path)
    plot_training_results(all_rewards, full_comp_history,
                          benchmark=cfg.baseline)
    run_evaluation(env, agent, noise_mode=cfg.eval_noise_mode, benchmark=cfg.baseline)
