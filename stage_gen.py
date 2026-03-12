import numpy as np
from tqdm import tqdm


# Target split for generated pretraining states
NEAR_BOUNDARY_RATIO = 0.8

# A state is considered near boundary when the projected minimum normalized slack
# under the conservative safe action is within this cap.
NEAR_BOUNDARY_MARGIN_MAX = 0.03

def check_feasibility(env_instance, states_norm, actions_batch, tolerance=1.0, return_raw=False):
    """
    Calculates physical feasibility and stage-logic compliance outside of the env timestep.
    Handles 1D (simulation), 2D (batched step), and 3D (training) action inputs.
    """
    # 1. Standardize states to 2D: (Batch, StateDim)
    if states_norm.ndim == 1: 
        states_norm = states_norm[np.newaxis, :]
        
    # 2. Standardize actions to 3D: (Batch, Samples, ActionDim)
    if actions_batch.ndim == 1:
        actions_batch = actions_batch[np.newaxis, np.newaxis, :]
    elif actions_batch.ndim == 2:
        actions_batch = actions_batch[:, np.newaxis, :]
        
    batch_k, samples_n = actions_batch.shape[0], actions_batch.shape[1]
    
    # Clip and scale raw actions [-1, 1] to [0, 1]
    a = (np.clip(actions_batch, -1.0, 1.0) + 1.0) / 2.0
    a_reshaped = a.reshape(batch_k, samples_n, env_instance.n_reactors, 4)
    
    # 3. State extraction from the 18-element reactor blocks
    m_indices = np.array([15 + (i * 18) for i in range(env_instance.n_reactors)])
    
    current_m = (states_norm[:, m_indices] * env_instance.Mmax)
    current_storage = (states_norm[:, -3] * env_instance.S_max)
    current_lf_stock = (states_norm[:, -2] * env_instance.initial_lf)
    current_c5_stock = (states_norm[:, -1] * env_instance.initial_c5)

    # 4. Universal Broadcasting
    current_m = current_m[:, np.newaxis, :]
    current_storage = current_storage[:, np.newaxis, np.newaxis]
    current_lf_stock = current_lf_stock[:, np.newaxis, np.newaxis]
    current_c5_stock = current_c5_stock[:, np.newaxis, np.newaxis]

    # 5. Flow and Multiplier Scaling
    f_in_lf = a_reshaped[:, :, :, 1] * env_instance.max_flow_LF
    f_in_c5 = a_reshaped[:, :, :, 2] * env_instance.max_flow_C5
    f_out_reac = a_reshaped[:, :, :, 3] * env_instance.max_flow_out_reac

    # 6. Mass and Storage Errors (Next-step projection)
    m_next = current_m + (f_in_lf + f_in_c5 - f_out_reac) * env_instance.time_step_duration
    m_err = np.sum(np.maximum(0, 10 - m_next) + np.maximum(0, m_next - env_instance.Mmax), axis=-1) / env_instance.Mmax.mean()
    
    storage_next = current_storage + np.sum(f_out_reac * env_instance.time_step_duration, axis=-1, keepdims=True) - (env_instance.S_out_rate * env_instance.time_step_duration)
    storage_err = (np.maximum(0, env_instance.S_min - storage_next) + np.maximum(0, storage_next - env_instance.S_max)) / env_instance.S_max
    
    # 7. Flow Starvation Exceptions
    lf_starve_err = np.sum(np.maximum(0, f_in_lf * env_instance.time_step_duration - current_lf_stock), axis=-1, keepdims=True) / env_instance.initial_lf
    c5_starve_err = np.sum(np.maximum(0, f_in_c5 * env_instance.time_step_duration - current_c5_stock), axis=-1, keepdims=True) / env_instance.initial_c5
    
    if return_raw:
        return {
            "total_dist": (m_err + storage_err.squeeze(-1) + 
                        lf_starve_err.squeeze(-1) + 
                        c5_starve_err.squeeze(-1)).astype(np.float32),
            "margins": {
                "m_next": m_next,
                "storage_next": storage_next,
                "lf_after": lf_after if 'lf_after' in locals() else current_lf_stock - np.sum(f_in_lf * env_instance.time_step_duration, axis=-1, keepdims=True),
                "c5_after": c5_after if 'c5_after' in locals() else current_c5_stock - np.sum(f_in_c5 * env_instance.time_step_duration, axis=-1, keepdims=True)
            }
        }
    
    # 8. Composite Feasibility Score (Volumetric Only)
    total_err = m_err + storage_err.squeeze(-1) + lf_starve_err.squeeze(-1) + c5_starve_err.squeeze(-1)
    return np.exp(-10.0 * total_err).astype(np.float32)

def _get_guaranteed_safe_action(env_instance, conservative=False):
    """
    A heuristic that prioritizes physical room and resource stocks.
    Acts as a 'Safe Pilot' to verify a state's physical viability.
    """
    # Initialize with -1.0 to map to 0.0 flow across the board
    action = np.full(env_instance.actionDim, -1.0)
    
    # raw action 0.333 maps to mt=1.0 in your environment (m_t = a*1.5 + 0.5)
    # Target m_t = 1.0 -> a*1.5 = 0.5 -> a = 0.333 -> Raw action = (0.333 * 2) - 1 = -0.333
    mt_raw = -0.333 
    
    s_util = env_instance.S_mass / env_instance.S_max
    
    for i in range(env_instance.n_reactors):
        base = i * 4
        stage = env_instance.current_stage[i]
        action[base] = mt_raw
        
        # In 'conservative' mode (look-ahead), we reduce flows 
        # to ensure we don't accidentally trigger a boundary.
        # Max flow is 1.0 in Action space map. -0.6 raw -> 0.2 scale flow.
        flow_scale = -0.6 if conservative else 0.0
        
        # Logic strictly matches SE-RL restricted flow gates
        if stage == 0 and env_instance.total_c5 > 1000 and env_instance.M[i] < env_instance.Mmax[i]*0.9:
            action[base + 2] = flow_scale # Feed C5
        elif stage == 1 and env_instance.total_lf > 1000 and env_instance.M[i] < env_instance.Mmax[i]*0.9:
            action[base + 1] = flow_scale # Feed LF
        elif stage == 3 and s_util < 0.8:
            action[base + 3] = 0.4 # Harvest Outflow raw value map
            
    return action

def get_survival_time(env_instance, lookahead_hours=200):
    """
    Simulates forward using a guaranteed safe policy up to lookahead_hours.
    Strictly evaluates check_feasibility at each step to catch starvation 
    and storage overflow/drain.
    Returns the time to failure (TTF). If it survives the full window 
    and completes the cycle, returns lookahead_hours.
    """
    backup = env_instance._get_full_internal_state()
    survival_time = 0
    
    for _ in range(lookahead_hours):
        safe_action = _get_guaranteed_safe_action(env_instance, conservative=True)
        
        # We manually calculate physics feasibility *before* stepping to catch boundary violations.
        # This catches Starvation, Storage Limits, and Mass Limits.
        feasibility_score = check_feasibility(env_instance, env_instance.get_state_norm(), safe_action)
        if feasibility_score < 0.98:
            break
            
        _, _, done, _ = env_instance.step(safe_action)
        
        if done: # Usually means instability or hard failure
            break
            
        survival_time += 1
        
        # If all reactors have cycled back to Stage 0 (Ready), it's safe!
        # This is the "Cycle Completion" win condition
        if np.all(env_instance.current_stage == 0):
            survival_time = lookahead_hours # Max score
            break
            
    env_instance._set_full_internal_state(backup)
    return survival_time


def _projected_min_margin(env_instance, state_norm, action_raw):
    """
    Returns the minimum normalized slack to the next-step hard limits
    under a candidate action. Positive values are feasible; smaller means
    closer to violating at least one bound.
    """
    a = (np.clip(action_raw, -1.0, 1.0) + 1.0) / 2.0
    a_reshaped = a.reshape(env_instance.n_reactors, 4)

    m_indices = np.array([15 + (i * 18) for i in range(env_instance.n_reactors)])

    current_m = state_norm[m_indices] * env_instance.Mmax
    current_storage = state_norm[-3] * env_instance.S_max
    current_lf_stock = state_norm[-2] * env_instance.initial_lf
    current_c5_stock = state_norm[-1] * env_instance.initial_c5

    dt = env_instance.time_step_duration
    f_in_lf = a_reshaped[:, 1] * env_instance.max_flow_LF
    f_in_c5 = a_reshaped[:, 2] * env_instance.max_flow_C5
    f_out_reac = a_reshaped[:, 3] * env_instance.max_flow_out_reac

    m_next = current_m + (f_in_lf + f_in_c5 - f_out_reac) * dt
    storage_next = current_storage + np.sum(f_out_reac * dt) - (env_instance.S_out_rate * dt)
    lf_after = current_lf_stock - np.sum(f_in_lf * dt)
    c5_after = current_c5_stock - np.sum(f_in_c5 * dt)

    margins = [
        (m_next - 10.0) / env_instance.Mmax,
        (env_instance.Mmax - m_next) / env_instance.Mmax,
        np.array([(storage_next - env_instance.S_min) / env_instance.S_max]),
        np.array([(env_instance.S_max - storage_next) / env_instance.S_max]),
        np.array([lf_after / env_instance.initial_lf]),
        np.array([c5_after / env_instance.initial_c5]),
    ]

    return float(np.min(np.concatenate(margins)))


def _randomize_env_state(env_instance, boundary_focused):
    """Randomize env internal state; boundary_focused=True biases samples near limits."""
    env_instance.reset()

    if boundary_focused:
        # Bias stocks closer to depletion while staying positive.
        env_instance.total_lf = np.random.uniform(1500, env_instance.initial_lf * 0.25)
        env_instance.total_c5 = np.random.uniform(1500, env_instance.initial_c5 * 0.25)

        # Bias storage toward lower or upper edges.
        if np.random.rand() < 0.7:
            env_instance.S_mass = np.random.uniform(env_instance.S_min + 2000, env_instance.S_min + 40000)
        else:
            env_instance.S_mass = np.random.uniform(env_instance.S_max * 0.88, env_instance.S_max * 0.98)
    else:
        env_instance.total_lf = np.random.uniform(5000, env_instance.initial_lf)
        env_instance.total_c5 = np.random.uniform(5000, env_instance.initial_c5)
        env_instance.S_mass = np.random.uniform(env_instance.S_min + 25000, env_instance.S_max * 0.9)

    force_harvest = env_instance.S_mass < (env_instance.S_min + 40000)
    harvest_reactor_chosen = False

    for i in range(env_instance.n_reactors):
        if boundary_focused:
            # Push masses near lower/upper ends to increase chance of tight margins.
            if np.random.rand() < 0.65:
                env_instance.M[i] = np.random.uniform(env_instance.Mmax[i] * 0.84, env_instance.Mmax[i] * 0.98)
            else:
                env_instance.M[i] = np.random.uniform(3000, 20000)
        else:
            env_instance.M[i] = np.random.uniform(5000, env_instance.Mmax[i] * 0.95)

        if force_harvest and not harvest_reactor_chosen and env_instance.M[i] > 20000:
            env_instance.current_stage[i] = 3
            harvest_reactor_chosen = True
        else:
            env_instance.current_stage[i] = np.random.randint(0, 5)

        env_instance.stage_credits[i] = np.random.uniform(0.0, env_instance.base_credits[env_instance.current_stage[i]])
        env_instance.C[i] = np.random.uniform(0, 1000, size=len(env_instance.species_names))
        env_instance.C[i, env_instance.idx['Cell']] = np.random.uniform(0.1, 500)

def _worker_gen_states(args):
    """Worker function for multiprocessing state generation."""
    batch_size, worker_seed, n_reactors, Mmax, max_flow_LF, max_flow_C5 = args
    np.random.seed(worker_seed)
    
    # We must instantiate the env inside the worker to avoid Numba pointer sharing issues across cores
    from env import FermentationEnv
    env_instance = FermentationEnv(n_reactors=n_reactors, Mmax=Mmax, max_flow_LF=max_flow_LF, max_flow_C5=max_flow_C5)
    
    states = []
    ttfs = []
    
    # Adaptive relaxation
    near_margin_cap = NEAR_BOUNDARY_MARGIN_MAX
    near_attempts = 0
    
    near_target = int(round(batch_size * NEAR_BOUNDARY_RATIO))
    general_target = batch_size - near_target
    near_count = 0
    general_count = 0
    
    while (near_count + general_count) < batch_size:
        need_near = near_count < near_target
        need_general = general_count < general_target
        sample_near = need_near and (not need_general or np.random.rand() < 0.9)

        _randomize_env_state(env_instance, boundary_focused=sample_near)
            
        initial_state = env_instance.get_state_norm()
        safe_action = _get_guaranteed_safe_action(env_instance, conservative=True)
        
        feasibility_score = check_feasibility(env_instance, initial_state, safe_action)

        if feasibility_score <= 0.99:
            if sample_near: near_attempts += 1
            continue

        min_margin = _projected_min_margin(env_instance, initial_state, safe_action)
        near_ok = (min_margin >= 0.0) and (min_margin <= near_margin_cap)
        general_ok = min_margin > near_margin_cap
        
        # Calculate Survival Time (Continuous Measure of Safety)
        ttf = get_survival_time(env_instance, lookahead_hours=200)
        
        # We accept states if they are either perfectly safe (ttf=200) 
        # OR if they are valid "near miss" traps (ttf < 200). 
        # This gives the Critic network both safe and unsafe examples to learn from.
        if sample_near and near_ok and near_count < near_target:
            states.append(initial_state)
            ttfs.append(ttf)
            near_count += 1
            near_attempts = 0
        elif (not sample_near) and general_ok and general_count < general_target:
            states.append(initial_state)
            ttfs.append(ttf)
            general_count += 1

        if near_attempts > 5000:
            near_margin_cap = min(0.08, near_margin_cap + 0.005)
            near_attempts = 0
            
    return states, ttfs

def generate_random_states(env_instance, batch_size):
    """
    Generates random states and their expected Survival Times (TTF) using multiprocessing.
    - 80% near-boundary 
    - 20% general safe states
    Returns: (states_array, ttf_array)
    """
    import multiprocessing as mp
    
    num_cores = max(1, mp.cpu_count() - 1) # Leave one core free
    chunk_size = max(1, batch_size // num_cores)
    
    # Handle remainder
    chunks = [chunk_size] * num_cores
    chunks[-1] += batch_size - sum(chunks)
    
    # We pass the env configuration to reconstruct it in each worker
    worker_args = []
    base_seed = np.random.randint(0, 1000000)
    for i, c in enumerate(chunks):
        if c > 0:
            worker_args.append((
                c, 
                base_seed + i,
                env_instance.n_reactors,
                env_instance.Mmax,
                env_instance.max_flow_LF,
                env_instance.max_flow_C5
            ))
            
    all_states = []
    all_ttfs = []
    
    print(f"Generating {batch_size} mathematical states across {num_cores} cores...")
    
    with mp.Pool(processes=num_cores) as pool:
        # Use imap_unordered with tqdm for progress tracking
        results = list(tqdm(pool.imap_unordered(_worker_gen_states, worker_args), total=len(worker_args), desc="Generating Batches"))
        
    for chunk_states, chunk_ttfs in results:
        all_states.extend(chunk_states)
        all_ttfs.extend(chunk_ttfs)
        
    # Shuffle the results to mix the chunks
    combined = list(zip(all_states, all_ttfs))
    np.random.shuffle(combined)
    all_states, all_ttfs = zip(*combined)
        
    return np.array(all_states, dtype=np.float32), np.array(all_ttfs, dtype=np.float32)
