import numpy as np
import matplotlib.pyplot as plt
import time
import csv
from collections import defaultdict

# ############################################################################
# --- PERFORMANCE PROFILING ---
# ############################################################################

class TimeProfiler:
    """
    Utility for measuring execution time of different code blocks.
    """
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

# ############################################################################
# --- LOGGING ---
# ############################################################################

def initialize_csv(file_name, species_names):
    """
    Creates the training log file with appropriate headers.
    """
    with open(file_name, mode='w', newline='') as file:
        writer = csv.writer(file)
        state_headers = ['Final_Mass'] + [f'Final_{name}' for name in species_names]
        writer.writerow(['Episode', 'TotalReward', 'AvgReward', 'EntropyCoeff'] + state_headers)

def log_to_csv(file_name, data_row):
    """
    Appends a row of training data to the CSV file.
    """
    with open(file_name, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(data_row)

# ############################################################################
# --- PLOTTING ---
# ############################################################################

def plot_training_results(rewards, window):
    """
    Plots the reward history with a moving average.
    """
    rewards_arr = np.array(rewards)
    
    # Clip outliers for better visualization
    y_min = np.percentile(rewards_arr, 1)
    y_max = np.percentile(rewards_arr, 99)
    y_range = y_max - y_min
    if y_range == 0: y_range = 1.0
    y_min -= 0.1 * y_range
    y_max += 0.1 * y_range
    
    x_axis = range(1, len(rewards) + 1)
    plt.figure(figsize=(12, 6))
    
    # Raw rewards
    plt.plot(x_axis, rewards, alpha=0.3, label='Episode Reward', color='tab:blue')
    
    # Moving average
    moving_avg = [np.mean(rewards[max(0, i - window + 1):i + 1]) for i in range(len(rewards))]
    plt.plot(x_axis, moving_avg, color='red', linewidth=2, label=f'{window}-Episode Moving Average')
    
    plt.ylim(y_min, y_max)
    plt.title('Reward vs Episode (Outliers Clipped)')
    plt.xlabel('Episode')
    plt.ylabel('Reward (Total Ethanol kg)')
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_evaluation_results(time_hours, C_vals, M_vals, F_fibers_vals, F_C5_vals):
    """
    Generates a 4-panel plot showing the fermentation dynamics.
    """
    plt.figure(figsize=(14, 10))
    
    # 1. Key Concentrations
    plt.subplot(2, 2, 1)
    plt.plot(time_hours, C_vals['Eth'], label='Ethanol', color='green')
    plt.plot(time_hours, C_vals['G'], label='Glucose', color='blue')
    plt.plot(time_hours, C_vals['X'], label='Xylose', color='orange')
    plt.plot(time_hours, C_vals['Cell'], label='Biomass', color='red')
    plt.title('Key Concentrations')
    plt.xlabel('Hours')
    plt.ylabel('Concentration (g/L)')
    plt.grid(True)
    plt.legend()

    # 2. Mass and Flows
    ax1 = plt.subplot(2, 2, 2)
    ax1.plot(time_hours, M_vals, color='tab:blue', label='Mass')
    ax1.set_ylabel('Total Mass (kg)', color='tab:blue')
    
    ax2 = ax1.twinx()
    ax2.plot(time_hours, F_fibers_vals, color='tab:orange', linestyle='--', label='Fiber Flow')
    ax2.plot(time_hours, F_C5_vals, color='tab:green', linestyle=':', label='C5 Flow')
    ax2.set_ylabel('Flow Rates (kg/s)', color='tab:orange')
    ax2.set_ylim(bottom=0)
    
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    plt.title('Mass and Control Flows')
    plt.grid(True)

    # 3. Substrates
    plt.subplot(2, 2, 3)
    plt.plot(time_hours, C_vals['CS'], label='Cellulose')
    plt.plot(time_hours, C_vals['XS'], label='Xylan')
    plt.title('Polymeric Substrates')
    plt.xlabel('Hours')
    plt.ylabel('Concentration (g/L)')
    plt.grid(True)
    plt.legend()

    # 4. Inhibitors
    plt.subplot(2, 2, 4)
    plt.plot(time_hours, C_vals['F'], label='Furfural')
    plt.plot(time_hours, C_vals['AC'], label='Acetic Acid')
    plt.title('Inhibitors')
    plt.xlabel('Hours')
    plt.ylabel('Concentration (g/L)')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.show()