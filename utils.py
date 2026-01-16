import numpy as np
import matplotlib.pyplot as plt
import csv
from collections import defaultdict

# --- LOGGING UTILS ---

def initialize_csv(file_name, species_names):
    """Initializes log for multi-reactor tracking with 15 species."""
    with open(file_name, mode='w', newline='') as file:
        writer = csv.writer(file)
        # Headers for both reactors
        r1_headers = ['R1_Mass'] + [f'R1_{name}' for name in species_names]
        r2_headers = ['R2_Mass'] + [f'R2_{name}' for name in species_names]
        comp_headers = ['Prod_Rew', 'Mat_Pen', 'Vol_Pen', 'Conc_Pen', 'Alive_Bon']
        writer.writerow(['Episode', 'Reward', 'AvgReward', 'Entropy'] + comp_headers + r1_headers + r2_headers)

def log_to_csv(file_name, data_row):
    with open(file_name, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(data_row)

# --- PLOTTING UTILS ---

def plot_evaluation_results(time_hours, data_r1, data_r2, flows, m1_history, m2_history):
    """
    Plots dual-reactor dynamics for 15 species using the established 6-subplot layout.
    """
    plt.figure(figsize=(18, 14))
    
    # 1. Product Concentration (Ethanol)
    plt.subplot(3, 2, 1)
    plt.plot(time_hours, data_r1['Eth'], color='blue', label='R1 Ethanol')
    plt.plot(time_hours, data_r2['Eth'], color='red', label='R2 Ethanol')
    plt.title('Product (Ethanol) Concentration'); plt.ylabel('g/kg'); plt.legend(); plt.grid(True)

    # 2. Control Actions (Dual Axis)
    ax1 = plt.subplot(3, 2, 2)
    ln1 = ax1.plot(time_hours, flows['F1'], color='navy', label='R1 Fiber (LF)')
    ln2 = ax1.plot(time_hours, flows['F2'], color='darkred', label='R2 Fiber (LF)')
    ax1.set_ylabel('Fiber Flow (kg/s)', color='navy'); ax1.set_ylim(bottom=0)
    
    ax2 = ax1.twinx()
    ln3 = ax2.plot(time_hours, flows['C5_1'], color='darkcyan', linestyle='--', label='R1 C5')
    ln4 = ax2.plot(time_hours, flows['C5_2'], color='darkorange', linestyle='--', label='R2 C5')
    ax2.set_ylabel('C5 Flow (kg/s)', color='darkcyan'); ax2.set_ylim(bottom=0)
    
    lns = ln1 + ln2 + ln3 + ln4
    labs = [l.get_label() for l in lns]
    ax1.legend(lns, labs, loc='upper right', fontsize='x-small')
    plt.title('Control Flow Rates'); plt.grid(True)

    # 3. Biomass (Yeast)
    plt.subplot(3, 2, 3)
    plt.plot(time_hours, data_r1['Cell'], color='cyan', label='R1 Biomass')
    plt.plot(time_hours, data_r2['Cell'], color='orange', label='R2 Biomass')
    plt.title('Biomass Concentration'); plt.ylabel('g/kg'); plt.legend(); plt.grid(True)

    # 4. Total Reactor Mass Tracking
    plt.subplot(3, 2, 4)
    plt.plot(time_hours, m1_history, color='blue', label='R1 Mass')
    plt.plot(time_hours, m2_history, color='red', label='R2 Mass')
    # Capacity Limits: R1=220k, R2=220k
    plt.axhline(y=220000, color='blue', linestyle=':', alpha=0.3, label='R1 Max')
    plt.axhline(y=220000, color='red', linestyle=':', alpha=0.3, label='R2 Max')
    plt.title('Reactor Volume/Mass Tracking'); plt.ylabel('Mass (kg)'); plt.legend(); plt.grid(True)

    # 5. Primary Substrates (Sugars)
    plt.subplot(3, 2, 5)
    plt.plot(time_hours, data_r1['G'], color='blue', alpha=0.6, label='R1 Glucose')
    plt.plot(time_hours, data_r1['X'], color='blue', linestyle=':', label='R1 Xylose')
    plt.plot(time_hours, data_r2['G'], color='red', alpha=0.6, label='R2 Glucose')
    plt.plot(time_hours, data_r2['X'], color='red', linestyle=':', label='R2 Xylose')
    plt.title('Sugar Depletion'); plt.xlabel('Hours'); plt.ylabel('g/kg'); plt.legend(fontsize='x-small'); plt.grid(True)

    # 6. Inhibitor Profile (Furfural & HMF)
    plt.subplot(3, 2, 6)
    plt.plot(time_hours, data_r1['F'], color='cyan', label='R1 Furfural')
    plt.plot(time_hours, data_r1['HMF'], color='cyan', linestyle='--', label='R1 HMF')
    plt.plot(time_hours, data_r2['F'], color='orange', label='R2 Furfural')
    plt.plot(time_hours, data_r2['HMF'], color='orange', linestyle='--', label='R2 HMF')
    plt.title('Inhibitor Levels'); plt.xlabel('Hours'); plt.ylabel('g/kg'); plt.legend(fontsize='x-small'); plt.grid(True)

    plt.tight_layout(); plt.show()