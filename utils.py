import matplotlib.pyplot as plt
import numpy as np
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def plot_training_results(rewards, window):
    plt.figure(figsize=(12, 6))
    plt.plot(rewards, alpha=0.3, color='tab:blue', label='Episode Reward')
    moving_avg = [np.mean(rewards[max(0, i-window+1):i+1]) for i in range(len(rewards))]
    plt.plot(moving_avg, color='red', linewidth=2, label=f'MA Window {window}')
    plt.title('Training Rewards'); plt.xlabel('Episode'); plt.ylabel('Reward'); plt.legend(); plt.show()

def evaluate_policy(env, agent):
    state = env.reset()
    history = {n: [] for n in env.species_names + ['M', 'F_fib', 'F_c5', 'Time']}
    done = False
    
    while not done:
        with torch.no_grad():
            act = agent.policy.actor_mean(agent.policy.actor_base(torch.FloatTensor(state).to(device))).cpu().numpy()
        state, reward, done = env.step(act)
        history['M'].append(env.M); history['F_fib'].append(env.target_F_fibers); history['F_c5'].append(env.target_F_C5)
        history['Time'].append(env.time_step_count * env.time_step_duration / 3600.0)
        for i, name in enumerate(env.species_names): history[name].append(env.C[i])

    # Plot results
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    axs[0,0].plot(history['Time'], history['Eth'], label='Eth'); axs[0,0].plot(history['Time'], history['G'], label='G'); axs[0,0].legend()
    axs[0,1].plot(history['Time'], history['M'], label='Mass'); axs[0,1].legend()
    axs[1,0].plot(history['Time'], history['CS'], label='Cellulose'); axs[1,0].legend()
    axs[1,1].plot(history['Time'], history['F'], label='Furfural'); axs[1,1].legend()
    plt.tight_layout(); plt.show()
    return (history['Eth'][-1] * history['M'][-1]) / 1000.0