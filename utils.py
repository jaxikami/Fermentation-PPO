import numpy as np
import matplotlib.pyplot as plt
import csv

# --- LOGGING UTILS ---

def initialize_csv(base_name, n_reactors, species_names):
    """
    Initializes multiple CSV log files, one for each reactor.
    """
    file_names = [f"reactor_{i+1}_{base_name}" for i in range(n_reactors)]
    
    comp_headers = ['Prod_Rew', 'Vol_Pen', 'Conc_Pen', 'Storage_Pen', 'Starve_Pen', 'Alive_Bon']
    state_headers = ['Mass'] + [f'{name}' for name in species_names]
    header = ['Episode', 'Total_Reward', 'Avg_Reward', 'Entropy'] + comp_headers + state_headers

    for f_name in file_names:
        with open(f_name, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(header)
    
    return file_names

def log_to_csv(file_name, data_row):
    with open(file_name, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(data_row)

# --- PLOTTING UTILS ---

def plot_evaluation_results(time_hours, reactor_histories, flows, mass_histories, storage_history):
    """
    Plots dynamics for an arbitrary number of reactors, including storage tank and outflows.
    """
    n_reactors = len(reactor_histories)
    colors = plt.cm.jet(np.linspace(0, 1, n_reactors))
    
    plt.figure(figsize=(18, 14))
    
    # 1. Product Concentration (Ethanol)
    plt.subplot(3, 2, 1)
    for i in range(n_reactors):
        plt.plot(time_hours, reactor_histories[i]['Eth'], color=colors[i], label=f'R{i+1} Ethanol')
    plt.title('Product (Ethanol) Concentration')
    plt.ylabel('g/kg')
    plt.legend(fontsize='x-small')
    plt.grid(True)

    # 2. Control Actions (LF, C5, and OUTFLOW)
    ax1 = plt.subplot(3, 2, 2)
    for i in range(n_reactors):
        ax1.plot(time_hours, flows[f'LF_{i+1}'], color=colors[i], label=f'R{i+1} Fiber (LF)')
        # Include Outflow from the reactor
        ax1.plot(time_hours, flows[f'Out_{i+1}'], color=colors[i], linestyle='-.', alpha=0.5, label=f'R{i+1} Outflow')
    ax1.set_ylabel('LF & Outflow (kg/s)')
    ax1.set_ylim(bottom=0)
    
    ax2 = ax1.twinx()
    for i in range(n_reactors):
        ax2.plot(time_hours, flows[f'C5_{i+1}'], color=colors[i], linestyle='--', label=f'R{i+1} Sugar (C5)')
    ax2.set_ylabel('C5 Flow (kg/s)')
    ax2.set_ylim(bottom=0)
    
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize='xx-small', ncol=2)
    plt.title('Control Flow Rates (Inflow & Outflow)')
    plt.grid(True)

    # 3. Biomass (Yeast)
    plt.subplot(3, 2, 3)
    for i in range(n_reactors):
        plt.plot(time_hours, reactor_histories[i]['Cell'], color=colors[i], label=f'R{i+1} Biomass')
    plt.title('Biomass Concentration')
    plt.ylabel('g/kg')
    plt.legend(fontsize='x-small')
    plt.grid(True)

    # 4. Total Mass Tracking (REACTORS + STORAGE)
    plt.subplot(3, 2, 4)
    for i in range(n_reactors):
        plt.plot(time_hours, mass_histories[i], color=colors[i], label=f'R{i+1} Mass')
    # Include the mass in the storage unit
    plt.plot(time_hours, storage_history, color='black', linestyle='--', linewidth=2, label='Storage Tank Mass')
    plt.title('Mass Tracking (Reactors & Storage Unit)')
    plt.ylabel('Mass (kg)')
    plt.legend(fontsize='x-small')
    plt.grid(True)

    # 5. Primary Substrates (Sugars)
    plt.subplot(3, 2, 5)
    for i in range(min(n_reactors, 3)):
        plt.plot(time_hours, reactor_histories[i]['G'], color=colors[i], alpha=0.6, label=f'R{i+1} Glu')
        plt.plot(time_hours, reactor_histories[i]['X'], color=colors[i], linestyle=':', label=f'R{i+1} Xyl')
    plt.title('Sugar Depletion (Selected Reactors)')
    plt.xlabel('Hours')
    plt.ylabel('g/kg')
    plt.legend(fontsize='xx-small', ncol=2)
    plt.grid(True)

    # 6. Inhibitor Profile (Furfural & HMF)
    plt.subplot(3, 2, 6)
    for i in range(min(n_reactors, 3)):
        plt.plot(time_hours, reactor_histories[i]['F'], color=colors[i], label=f'R{i+1} Furf')
        plt.plot(time_hours, reactor_histories[i]['HMF'], color=colors[i], linestyle='--', label=f'R{i+1} HMF')
    plt.title('Inhibitor Levels (Selected Reactors)')
    plt.xlabel('Hours')
    plt.ylabel('g/kg')
    plt.legend(fontsize='xx-small', ncol=2)
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('evaluation_results.png')
    plt.close()

def plot_training_results(rewards, component_history, window=100):
    plt.figure(figsize=(12, 10))

    # --- Top: Total Reward ---
    plt.subplot(3, 1, 1)
    plt.plot(rewards, alpha=0.3, color='gray')
    if len(rewards) >= window:
        avg_rew = np.convolve(rewards, np.ones(window)/window, mode='valid')
        plt.plot(np.arange(window-1, len(rewards)), avg_rew, color='red')
    plt.title("Total Reward")

    # --- Middle: Production Components ---
    # prod (reward units, ~9/ep) and eth_harvested (kg, ~3e7/ep) are on very
    # different scales — put eth_harvested on a secondary axis so prod is visible.
    ax1 = plt.subplot(3, 1, 2)
    ax2 = ax1.twinx()
    for k, ax, color, ls in [
        ("prod",          ax1, "blue",   "-"),
        ("eth_harvested", ax2, "orange", "--"),
    ]:
        if k in component_history and len(component_history[k]) >= window:
            smoothed = np.convolve(component_history[k], np.ones(window)/window, mode='valid')
            ax.plot(smoothed, label=k, color=color, linestyle=ls)
    ax1.set_ylabel("prod reward", color="blue")
    ax2.set_ylabel("eth harvested (kg)", color="orange")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize="x-small")
    ax1.set_title("Production Components")

    # --- Bottom: Penalty Components ---
    # flow_gate_penalty is accumulated raw (sum of per-step values, ~150/ep).
    # The actual reward penalty applied is 0.001 * per_step_value, so scale
    # the displayed total by 0.001 to match the other penalties in reward units.
    plt.subplot(3, 1, 3)
    for k in ["constraint", "eff", "smoothing"]:
        if k in component_history and len(component_history[k]) >= window:
            smoothed = np.convolve(component_history[k], np.ones(window)/window, mode='valid')
            plt.plot(smoothed, label=k)
    if "flow_gate_penalty" in component_history and len(component_history["flow_gate_penalty"]) >= window:
        smoothed = np.convolve(component_history["flow_gate_penalty"],
                               np.ones(window)/window, mode='valid')
        plt.plot(smoothed * 0.001, label="serl_shaping (×0.001)")
    plt.legend(fontsize="x-small")
    plt.title("Penalty Components (reward-equivalent units)")

    plt.tight_layout()
    plt.savefig('training_results.png')
    plt.close()

