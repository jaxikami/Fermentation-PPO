import numpy as np
import matplotlib.pyplot as plt
import time
import csv
from collections import defaultdict

# ############################################################################
# --- PERFORMANCE PROFILING & LOGGING ---
# ############################################################################

class TimeProfiler:
    def __init__(self):
        self.total_times = defaultdict(float)
        self.current_starts = {}

    def start(self, category):
        self.current_starts[category] = time.perf_counter()

    def stop(self, category):
        if category in self.current_starts:
            elapsed = time.perf_counter() - self.current_starts[category]
            self.total_times[category] += elapsed
            del self.current_starts[category]

def initialize_csv(file_name, species_names):
    """Initializes log for multi-reactor tracking."""
    with open(file_name, mode='w', newline='') as file:
        writer = csv.writer(file)
        # Headers for both reactors
        r1_headers = ['R1_Mass'] + [f'R1_{name}' for name in species_names]
        r2_headers = ['R2_Mass'] + [f'R2_{name}' for name in species_names]
        writer.writerow(['Episode', 'Reward', 'AvgReward', 'Entropy'] + r1_headers + r2_headers)

def log_to_csv(file_name, data_row):
    with open(file_name, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(data_row)

# ############################################################################
# --- PLOTTING ---
# ############################################################################

def plot_training_results(rewards, window):
    rewards_arr = np.array(rewards)
    y_min, y_max = np.percentile(rewards_arr, 1), np.percentile(rewards_arr, 99)
    plt.figure(figsize=(12, 5))
    plt.plot(rewards, alpha=0.3, color='tab:blue', label='Episode Reward')
    moving_avg = [np.mean(rewards[max(0, i - window + 1):i + 1]) for i in range(len(rewards))]
    plt.plot(moving_avg, color='red', linewidth=2, label='Moving Average')
    plt.ylim(y_min - 0.1, y_max + 0.1)
    plt.title('Multi-Reactor Training Progress')
    plt.xlabel('Episode'); plt.ylabel('Normalized Reward')
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.show()

def plot_evaluation_results(time_hours, data_r1, data_r2, flows):
    """
    Plots dual-reactor dynamics with color-coded control actions.
    - Reactor 1: Blue/Cyan (Cool)
    - Reactor 2: Red/Orange (Warm)
    """
    plt.figure(figsize=(16, 10))
    
    # 1. Main Concentrations (Ethanol and Biomass)
    plt.subplot(2, 2, 1)
    # Reactor 1
    plt.plot(time_hours, data_r1['Eth'], color='blue', label='R1 Ethanol')
    plt.plot(time_hours, data_r1['Cell'], color='cyan', linestyle='--', label='R1 Biomass')
    # Reactor 2
    plt.plot(time_hours, data_r2['Eth'], color='red', label='R2 Ethanol')
    plt.plot(time_hours, data_r2['Cell'], color='orange', linestyle='--', label='R2 Biomass')
    plt.title('Main Product & Yeast Growth [cite: 682]')
    plt.xlabel('Hours'); plt.ylabel('Concentration (g/kg)'); plt.legend(); plt.grid(True)

    # 2. Control Actions (Flow Rates) and Reactor Masses
    ax1 = plt.subplot(2, 2, 2)
    ax1.plot(time_hours, data_r1['M'], color='blue', alpha=0.5, label='R1 Mass')
    ax1.plot(time_hours, data_r2['M'], color='red', alpha=0.5, label='R2 Mass')
    ax1.set_ylabel('Mass (kg)'); ax1.set_ylim(0, 250000)
    
    ax2 = ax1.twinx()
    # Distinct colors for each control action
    ax2.plot(time_hours, flows['F1'], color='navy', linewidth=1.5, label='R1 Fiber Flow')
    ax2.plot(time_hours, flows['C5_1'], color='darkcyan', linewidth=1.5, label='R1 C5 Flow')
    ax2.plot(time_hours, flows['F2'], color='darkred', linewidth=1.5, label='R2 Fiber Flow')
    ax2.plot(time_hours, flows['C5_2'], color='darkorange', linewidth=1.5, label='R2 C5 Flow')
    ax2.set_ylabel('Control Flow Rates (kg/s)'); ax2.set_ylim(bottom=0)
    
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc='upper left', fontsize='small')
    plt.title('Scheduling & Control Actions [cite: 141, 436]')

    # 3. Substrate Depletion (Glucose and Xylose)
    plt.subplot(2, 2, 3)
    plt.plot(time_hours, data_r1['G'], color='blue', label='R1 Glucose')
    plt.plot(time_hours, data_r1['X'], color='cyan', label='R1 Xylose')
    plt.plot(time_hours, data_r2['G'], color='red', label='R2 Glucose')
    plt.plot(time_hours, data_r2['X'], color='orange', label='R2 Xylose')
    plt.title('C6 and C5 Sugar Depletion [cite: 689]')
    plt.xlabel('Hours'); plt.ylabel('Concentration (g/kg)'); plt.legend(); plt.grid(True)

    # 4. Inhibitor Dynamics (Furfural and Acetic Acid)
    plt.subplot(2, 2, 4)
    # Acetic acid is produced as hemicellulose is hydrolyzed [cite: 27, 29, 932]
    plt.plot(time_hours, data_r1['F'], color='blue', label='R1 Furfural')
    plt.plot(time_hours, data_r1['AC'], color='cyan', linestyle=':', label='R1 Acetate')
    plt.plot(time_hours, data_r2['F'], color='red', label='R2 Furfural')
    plt.plot(time_hours, data_r2['AC'], color='orange', linestyle=':', label='R2 Acetate')
    plt.title('Fermentation Inhibitors [cite: 29]')
    plt.xlabel('Hours'); plt.ylabel('Concentration (g/kg)'); plt.legend(); plt.grid(True)

    plt.tight_layout(); plt.show()