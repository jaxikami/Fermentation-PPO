import os
import torch
import numpy as np

import matplotlib
matplotlib.use('Agg', force=True)
import matplotlib.pyplot as plt

from tqdm import tqdm

from env_bench import FermentationEnvBench
from env_config import get_main_reactor_config
from storage_forecaster import StorageForecaster, extract_features, WINDOW_SIZE, HORIZON

# Prevent AMD bugs
torch.backends.cudnn.enabled = False
if hasattr(torch.backends, 'miopen'):
    torch.backends.miopen.enabled = False

def validate_forecaster(n_test_episodes=50, plot_episode=True):
    """
    Evaluates the GRU tracking performance. 
    Generates trajectories without the 'safeguard' so it observes raw system flows.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Det. StorageForecaster Validation ({device}) ---")

    model_path = os.path.join("policy", "storage_forecaster.pth")
    if not os.path.exists(model_path):
        print(f"Error: Could not find trained model at {model_path}.")
        return

    forecaster = StorageForecaster().to(device)
    forecaster.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    forecaster.eval()

    cfg = get_main_reactor_config()
    env = FermentationEnvBench(n_reactors=3, Mmax=cfg['Mmax'], max_flow_LF=cfg['max_flow_LF'], max_flow_C5=cfg['max_flow_C5'])

    agent = None
    try:
        from agent_safe import PPO_Agent
        agent = PPO_Agent(env.stateDim, env.actionDim, lr_actor=3e-5, lr_critic=1e-4, gamma=0.99, K_epochs=20, eps_clip=0.2, entropy_coeff=0.05, latent_dim=env.actionDim, use_safeguard=False)
        agent_path = os.path.join("policy", "bench_f.pth")
        if os.path.exists(agent_path):
            sd = torch.load(agent_path, map_location=device, weights_only=True)
            # Patch 28-dim old checkpoints to 29-dim by padding zero weights for the drop_rate feature
            if 'actor_base.0.weight' in sd and sd['actor_base.0.weight'].shape[1] == 28 and agent.policy.actor_base[0].weight.shape[1] == 29:
                for key in ['actor_base.0.weight', 'critic.0.weight']:
                    old_w = sd[key]
                    new_w = torch.cat([old_w, torch.zeros(old_w.shape[0], 1).to(old_w.device)], dim=1)
                    sd[key] = new_w

            agent.policy.load_state_dict(sd)
            agent.policy_old.load_state_dict(sd)
            agent.policy.eval()
            agent.policy_old.eval()
            
            # Explicitly neuter safeguard injection to simulate 'what if' tracking
            agent.storage_forecaster = None
        else:
            agent = None
    except Exception as e:
        agent = None

    all_errors = []
    plot_time, plot_actual, plot_predict = [], [], []

    print(f"Running {n_test_episodes} validation episodes...")
    with torch.no_grad():
        for ep in tqdm(range(n_test_episodes)):
            state = env.reset()
            if agent is not None:
                agent.reset()
            done = False
            ep_feat, ep_act, ep_s = [], [], []

            while not done:
                feat = extract_features(state).squeeze(0) # [25]
                norm_s = float(state[0, 25])
                
                if agent is not None:
                    out = agent.select_action(state)
                    action = out[0]
                else:
                    action = np.random.uniform(-1.0, 1.0, (env.n_reactors, env.actionDim))
                
                ep_feat.append(feat)
                ep_act.append(torch.from_numpy(action.flatten()).float())
                ep_s.append(norm_s)
                
                state, _, done, _ = env.step(action)
                
            T = len(ep_s)
            for t in range(WINDOW_SIZE - 1, T - HORIZON):
                window = torch.stack(ep_feat[t - WINDOW_SIZE + 1: t+1]).unsqueeze(0).to(device)
                act = ep_act[t].unsqueeze(0).to(device)
                
                pred_s = forecaster(window, act).item()
                actual_s = ep_s[t + HORIZON]
                
                pred_kg = pred_s * 400000.0
                actual_kg = actual_s * 400000.0
                all_errors.append(abs(pred_kg - actual_kg))
                
                if ep == 0 and plot_episode:
                    plot_time.append(t)
                    plot_actual.append(actual_kg)
                    plot_predict.append(pred_kg)

    if len(all_errors) > 0:
        mae = np.mean(all_errors)
        print("\n--- Results ---")
        print(f"Total Prediction Horizons: {len(all_errors)}")
        print(f"MAE: {mae:,.1f} kg")
    
    if plot_episode and len(plot_time) > 0:
        plt.figure(figsize=(12, 6))
        x_hours = (np.array(plot_time) + HORIZON) * env.control_action_interval
        
        plt.plot(x_hours, plot_actual, label="Actual Future Storage", color='blue', linewidth=2)
        plt.plot(x_hours, plot_predict, label="GRU Prediction", color='red', linestyle='--', linewidth=2)
        plt.axhline(env.S_min, color='black', linestyle=':', label="Underflow Danger Threshold")
        
        plt.title(f"Storage Forecast vs Actual Trajectory (Lookahead={HORIZON*env.control_action_interval}hr)")
        plt.xlabel("Simulation Absolute Time (Hours)")
        plt.ylabel("Global Storage Mass (kg)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        os.makedirs("forecast_plot", exist_ok=True)
        plt.savefig("forecast_plot/forecaster_val_det.png")
        print("\nTrajectory visual saved to forecast_plot/forecaster_val_det.png")
        plt.close()

if __name__ == "__main__":
    validate_forecaster()
