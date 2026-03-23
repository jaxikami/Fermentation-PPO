from utils import (
    initialize_csv,
    log_to_csv,
    plot_evaluation_results,
    plot_training_results
)
from agent import PPO_Agent, PPOMemory, device
from env import FermentationEnv, get_main_reactor_config
from collections import deque
import tqdm
import numpy as np
import torch
import os
# Suppress library warnings BEFORE importing heavy libraries
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


# --- CONFIGURATION ---
EVAL_ONLY = False
TRAIN_EPISODES = 50000
MODEL_PATH = 'fermentation_multi_ppo.pth'
LOG_FILE = "training_log.csv"
n_reactors = 3


def run_evaluation(env, agent, n_eval_episodes=1000):
    """
    Evaluation over n_eval_episodes with 5% Gaussian noise on feed-control
    actions (LF, C5, outflow dims). Plots the trajectory of the best episode.
    """
    print(f"--- Evaluating {env.n_reactors}-Reactor Policy "
          f"({n_eval_episodes} episodes, 5% noise on feed controls) ---")

    lagrange_updates_prev = getattr(env, 'lagrange_updates_enabled', True)
    env.lagrange_updates_enabled = False

    NOISE_STD = 0.05  # 5% Gaussian noise on [-1,1] action scale
    # Feed-control indices within each reactor's 4-dim block: 1=LF, 2=C5, 3=Out
    FEED_DIMS = [1, 2, 3]

    best_reward = -float('inf')
    best_trajectory = None

    flow_keys = []
    for i in range(env.n_reactors):
        flow_keys.extend([f'LF_{i+1}', f'C5_{i+1}', f'Out_{i+1}'])

    for ep in tqdm.trange(n_eval_episodes, desc="Eval episodes"):
        state = env.reset()
        done = False
        ep_reward = 0.0
        ep_hard_violations = 0

        # Per-episode trajectory buffers
        reactor_histories = [{name: [] for name in env.species_names}
                             for _ in range(env.n_reactors)]
        mass_histories    = [[] for _ in range(env.n_reactors)]
        storage_history   = []
        stage_histories   = [[] for _ in range(env.n_reactors)]
        flows = {key: [] for key in flow_keys}
        flows['time'] = []

        def record_step(a_reshaped=None):
            current_time = env.time_step_count * env.time_step_duration
            flows['time'].append(current_time)
            storage_history.append(env.S_mass)
            for i in range(env.n_reactors):
                mass_histories[i].append(env.M[i])
                stage_histories[i].append(int(env.current_stage[i]))
                for j, name in enumerate(env.species_names):
                    reactor_histories[i][name].append(env.C[i, j])
            if a_reshaped is not None:
                for i in range(env.n_reactors):
                    flows[f'LF_{i+1}'].append(a_reshaped[i, 1] * env.max_flow_LF[i])
                    flows[f'C5_{i+1}'].append(a_reshaped[i, 2] * env.max_flow_C5[i])
                    flows[f'Out_{i+1}'].append(a_reshaped[i, 3] * env.max_flow_out_reac)
            else:
                for key in flow_keys:
                    flows[key].append(0)

        record_step()  # record initial state before first action

        while not done:
            with torch.no_grad():
                action, _, _ = agent.select_action(state)

            # Add 5% Gaussian noise to feed-control dims only
            noisy_action = action.copy()
            for i in range(env.n_reactors):
                base = i * 4
                for d in FEED_DIMS:
                    noisy_action[base + d] += np.random.normal(0.0, NOISE_STD)
            noisy_action = np.clip(noisy_action, -1.0, 1.0)

            state, reward, done, info = env.step(noisy_action)
            record_step(info.get("actual_a_reshaped"))
            ep_reward += reward
            if info.get("hard_violation", False):
                ep_hard_violations += 1

        if ep_reward > best_reward:
            best_reward = ep_reward
            best_trajectory = {
                'time_hours':       np.array(flows['time']) / 3600.0,
                'reactor_histories': reactor_histories,
                'flows':            flows,
                'mass_histories':   mass_histories,
                'storage_history':  storage_history,
                'stage_histories':  stage_histories,
                'hard_violation_count': ep_hard_violations,
            }

    try:
        print(f"\n[Evaluation] Best episode reward: {best_reward:.3f}")
        t = best_trajectory
        plot_evaluation_results(
            t['time_hours'],
            t['reactor_histories'],
            t['flows'],
            t['mass_histories'],
            t['storage_history'],
            t['stage_histories'],
            t['hard_violation_count'],
        )
    finally:
        env.lagrange_updates_enabled = lagrange_updates_prev


def train():
    print(f"--- Training AM-PPO (Device: {device}) ---")

    cfg = get_main_reactor_config()

    env = FermentationEnv(
        n_reactors=n_reactors,
        Mmax=cfg['Mmax'],
        max_flow_LF=cfg['max_flow_LF'],
        max_flow_C5=cfg['max_flow_C5']
    )

    # Hyperparameters
    update_timestep = env.max_steps * 5
    K_epochs = 10
    eps_clip = 0.2  # Relaxed from 0.1 — allows larger policy updates to escape local optima
    gamma = 0.99
    lr_actor_init = 3e-5
    # was 1e-7; prevents LR freezing at cosine floor (300x drop → 6x drop)
    lr_actor_min = 1e-5
    lr_critic_init = 1e-4
    initial_entropy = 0.05  # was 0.02; wider exploration to escape early local optima
    min_entropy = 1e-5
    # Restart cycle length in episodes (also used for entropy schedule)
    # T_mult=2 means cycles double in length: 2k → 4k → 8k → 16k → 20k
    # Short early cycles give frequent LR impulses to escape plateaus;
    # long later cycles allow stable fine-tuning once a good regime is found.
    LR_T_0 = 2000  # was 10000; faster early restarts

    # Early stopping: per-episode check after warmup
    # Patience is set to 2*LR_T_0 so the agent gets at least one full restart
    # cycle worth of chances before giving up.
    EARLY_STOP_WARMUP = 5000       # don't check before this episode
    EARLY_STOP_PATIENCE = LR_T_0  # = 2000; was 1000, must be >= one full cycle
    min_improvement = 1e-3       # minimum absolute change in 100-ep avg to count
    best_avg_reward = -float('inf')
    no_improve_count = 0

    # Agent initialization: Uses actionDim for latent_dim
    agent = PPO_Agent(
        env.stateDim,
        env.actionDim,
        lr_actor_init,
        lr_critic_init,
        gamma,
        K_epochs,
        eps_clip,
        initial_entropy,
        latent_dim=env.actionDim
    )
    memory = PPOMemory()

    # Cosine Annealing with Warm Restarts scheduler
    # T_0=2000, T_mult=2 → cycle lengths: 2k, 4k, 8k, 16k, 20k episodes
    # Each restart resets LR to initial peak — gives the policy a gradient
    # impulse to escape any local optimum it settled into.
    # Front-loaded with short cycles for exploration; back-loaded with long
    # cycles for stable convergence once a good regime is found.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        agent.optimizer,
        T_0=LR_T_0,
        T_mult=2,       # was 1; each cycle doubles — explore early, refine late
        eta_min=lr_actor_min  # was 1e-7; floor now matches lr_actor_min (1e-5)
    )

    all_rewards = []
    window_size = 200
    rewards_window = deque(maxlen=window_size)

    # TRACKING ALL REWARDS AND PENALTIES
    track_keys = ["prod", "constraint", "smoothing", "eff",
                  "flow_gate_penalty", "eth_harvested", "is_feasible"]
    full_comp_history = {k: [] for k in track_keys}
    comp_window = {k: deque(maxlen=100) for k in track_keys}
    global_step = 0
    ep_action_std = 0.0  # tracks safe-action diversity within the episode

    log_files = initialize_csv(LOG_FILE, env.n_reactors, env.species_names)
    pbar = tqdm.trange(1, TRAIN_EPISODES + 1)
    prev_lr_a = lr_actor_init  # used to detect cosine LR restarts
    for episode in pbar:
        # CosineAnnealingWarmRestarts: step with current 0-indexed episode
        # The scheduler manages all optimizer param groups automatically.
        scheduler.step(episode - 1)

        # CosineAnnealingWarmRestarts uses one shared eta_min for all param groups,
        # so the critic would otherwise drop to the same floor as the actor and lose
        # its learning-rate advantage at the trough.
        # Critic is param_group[3]; enforce its own higher floor here.
        # critic floor = 3× actor floor (3e-5)
        lr_critic_min = lr_actor_min * 3
        agent.optimizer.param_groups[3]['lr'] = max(
            agent.optimizer.param_groups[3]['lr'], lr_critic_min)

        # Detect a LR restart: actor LR is higher than before the step
        # When this happens, reset the patience counter so early stopping
        # cannot trigger during an intentional exploration burst.
        curr_lr_a = agent.optimizer.param_groups[0]['lr']
        if curr_lr_a > prev_lr_a and episode > EARLY_STOP_WARMUP:
            no_improve_count = 0
        prev_lr_a = curr_lr_a
        cos_frac = (curr_lr_a - lr_actor_min) / \
            (lr_actor_init - lr_actor_min + 1e-12)
        agent.entropy_coeff = min_entropy + \
            (initial_entropy - min_entropy) * cos_frac

        state = env.reset()
        ep_reward = 0
        ep_components = {k: 0.0 for k in track_keys}
        ep_violation_id = 0
        done = False
        episode_safe_actions = []  # collect safe actions to measure variance

        while not done:
            # 1. ACTION MAPPING: Agent returns (physical_action, latent_z, log_prob)
            action, latent_z, log_prob = agent.select_action(state)
            episode_safe_actions.append(action)

            # 2. STORE EXPERIENCE: Store as numpy — bulk GPU transfer happens in learn()
            # np.ndarray, stays on CPU
            memory.states.append(state)
            # np.ndarray, stays on CPU
            memory.actions.append(latent_z)
            # np.ndarray, stays on CPU
            memory.logprobs.append(np.atleast_1d(log_prob))

            # 3. ENVIRONMENT STEP: Use the mapped physical action
            state, reward, done, info = env.step(action)

            # Accumulate components (all penalties + production)
            for k in track_keys:
                if k in info:
                    ep_components[k] += info[k]

            # Track which constraint was violated (keep highest)
            vid = info.get("violation_id", 0)
            if vid > 0:
                ep_violation_id = vid

            memory.rewards.append(reward)
            memory.is_terminals.append(done)
            memory.flow_gate_penalties.append(
                info.get("flow_gate_penalty", 0.0))
            ep_reward += reward
            global_step += 1

            if global_step % update_timestep == 0:
                agent.learn(memory)
                memory.clear()

        # --- NEW LOGIC: CALCULATE PERFECT RUN SUCCESS ---
        # Safe is now 1.0 ONLY if the agent survived the entire duration
        is_perfect_run = 1.0 if env.time_step_count >= env.max_steps else 0.0
        # Measure how varied the safe actions were — low std means feasibility net is over-constraining
        if episode_safe_actions:
            ep_action_std = float(np.std(np.stack(episode_safe_actions)))

        all_rewards.append(ep_reward)
        rewards_window.append(ep_reward)

        for k in ep_components:
            val = ep_components[k]

            # Replace step-average with the binary Perfect Run flag
            if k == 'is_feasible':
                val = is_perfect_run

            full_comp_history[k].append(val)
            comp_window[k].append(val)

        # PROGRESS BAR: Per-episode totals for all penalties + hard violation flag
        pbar.set_postfix({
            'Rwd':      f'{ep_reward:.1f}',
            'Prod':     f'{ep_components["prod"]:.2f}',
            'Cons':     f'{ep_components["constraint"]:.3f}',
            'Eff':      f'{ep_components["eff"]:.2f}',
            'Smth':     f'{ep_components["smoothing"]:.3f}',
            'SERLShp':  f'{0.001 * ep_components["flow_gate_penalty"]:.3f}',
            # <0.05 = feasibility net over-constraining
            'ActStd':   f'{ep_action_std:.3f}',
            'CV': ep_violation_id,  # 0=ok, 1=G1, 2=G2, 3=G3 underflow, 4=G4 overflow
        })

        # Early stopping: per-episode, active after warmup
        if episode > EARLY_STOP_WARMUP and len(rewards_window) == window_size:
            avg_reward = np.mean(rewards_window)

            if avg_reward > best_avg_reward + min_improvement:
                best_avg_reward = avg_reward
                no_improve_count = 0
                torch.save(agent.policy.state_dict(), f"best_{MODEL_PATH}")
            else:
                no_improve_count += 1

            # CSV logging on improvement or every 500 episodes
            if no_improve_count == 0 or episode % 500 == 0:
                reward_data = [
                    ep_components.get("prod",             0.0),
                    ep_components.get("constraint",       0.0),
                    ep_components.get("eff",              0.0),
                    ep_components.get("smoothing",        0.0),
                    ep_components.get("flow_gate_penalty", 0.0) *
                    0.001,  # scale to reward units
                    ep_components.get("eth_harvested",    0.0),
                ]
                # 1 if any G1/G2/G3/G4 hit
                violated_flag = int(ep_violation_id > 0)
                for i in range(env.n_reactors):
                    material_data = [env.M[i]] + list(env.C[i])
                    log_data = (
                        [episode, ep_reward, avg_reward] +
                        material_data + reward_data + [violated_flag]
                    )
                    log_to_csv(log_files[i], log_data)

            if no_improve_count >= EARLY_STOP_PATIENCE:
                print(f"\n[Early Stopping] No improvement for "
                      f"{EARLY_STOP_PATIENCE} episodes. "
                      f"Best avg reward: {best_avg_reward:.3f}")
                break

    torch.save(agent.policy.state_dict(), MODEL_PATH)
    plot_training_results(all_rewards, full_comp_history)
    run_evaluation(env, agent)


def evaluate_only():
    print(f"--- Evaluate-Only Mode (Device: {device}) ---")

    cfg = get_main_reactor_config()
    env = FermentationEnv(
        n_reactors=n_reactors,
        Mmax=cfg['Mmax'],
        max_flow_LF=cfg['max_flow_LF'],
        max_flow_C5=cfg['max_flow_C5']
    )

    # Create agent with same architecture/hparams used in training.
    agent = PPO_Agent(
        env.stateDim,
        env.actionDim,
        lr_actor=3e-5,
        lr_critic=1e-4,
        gamma=0.99,
        K_epochs=10,
        eps_clip=0.2,
        entropy_coeff=0.05,
        latent_dim=env.actionDim
    )

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. "
            "Set MODEL_PATH to a valid checkpoint before EVAL_ONLY=True."
        )

    try:
        state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(MODEL_PATH, map_location=device)

    agent.policy.load_state_dict(state_dict)
    agent.policy_old.load_state_dict(agent.policy.state_dict())
    agent.policy.eval()
    agent.policy_old.eval()

    run_evaluation(env, agent)


if __name__ == "__main__":
    if EVAL_ONLY:
        evaluate_only()
    else:
        train()
