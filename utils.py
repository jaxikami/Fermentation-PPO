import numpy as np
import matplotlib.pyplot as plt
import csv

# --- LOGGING UTILS ---

def initialize_csv(file_name, species_names, n_reactors=1):
    """
    Initializes log for multi-reactor tracking. 
    By default, logs the state of the first reactor to keep CSV size manageable.
    """
    with open(file_name, mode='w', newline='') as file:
        writer = csv.writer(file)
        # Headers for reward components
        comp_headers = ['Prod_Rew', 'Mat_Pen', 'Vol_Pen', 'Conc_Pen', 'Alive_Bon']
        
        # Headers for the first reactor (as configured in the current main.py)
        state_headers = ['R1_Mass'] + [f'R1_{name}' for name in species_names]
        
        writer.writerow(['Episode', 'Reward', 'AvgReward', 'Entropy'] + comp_headers + state_headers)

def log_to_csv(file_name, data_row):
    with open(file_name, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(data_row)

# --- PLOTTING UTILS ---

def plot_evaluation_results(time_hours, reactor_histories, flows, mass_histories):
    """
    Plots dynamics for an arbitrary number of reactors.
    reactor_histories: list of dicts (one per reactor)
    mass_histories: list of lists (one per reactor)
    """
    n_reactors = len(reactor_histories)
    # Using a colormap to handle multiple reactors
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

    # 2. Control Actions
    ax1 = plt.subplot(3, 2, 2)
    for i in range(n_reactors):
        ax1.plot(time_hours, flows[f'LF_{i+1}'], color=colors[i], label=f'R{i+1} Fiber (LF)')
    ax1.set_ylabel('Fiber Flow (kg/s)')
    ax1.set_ylim(bottom=0)
    
    ax2 = ax1.twinx()
    for i in range(n_reactors):
        ax2.plot(time_hours, flows[f'C5_{i+1}'], color=colors[i], linestyle='--', label=f'R{i+1} C5')
    ax2.set_ylabel('C5 Flow (kg/s)')
    ax2.set_ylim(bottom=0)
    
    ax1.legend(loc='upper right', fontsize='xx-small', ncol=2)
    plt.title('Control Flow Rates')
    plt.grid(True)

    # 3. Biomass (Yeast)
    plt.subplot(3, 2, 3)
    for i in range(n_reactors):
        plt.plot(time_hours, reactor_histories[i]['Cell'], color=colors[i], label=f'R{i+1} Biomass')
    plt.title('Biomass Concentration')
    plt.ylabel('g/kg')
    plt.legend(fontsize='x-small')
    plt.grid(True)

    # 4. Total Reactor Mass Tracking
    plt.subplot(3, 2, 4)
    for i in range(n_reactors):
        plt.plot(time_hours, mass_histories[i], color=colors[i], label=f'R{i+1} Mass')
    plt.title('Reactor Volume/Mass Tracking')
    plt.ylabel('Mass (kg)')
    plt.legend(fontsize='x-small')
    plt.grid(True)

    # 5. Primary Substrates (Sugars) - Focus on Reactor 1 and 2 if many exist to avoid clutter
    plt.subplot(3, 2, 5)
    for i in range(min(n_reactors, 3)): # Plotting up to 3 reactors for clarity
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
    
    # Total Reward
    plt.subplot(3, 1, 1)
    plt.plot(rewards, alpha=0.3, color='gray')
    if len(rewards) >= window:
        avg_rew = np.convolve(rewards, np.ones(window)/window, mode='valid')
        plt.plot(np.arange(window-1, len(rewards)), avg_rew, color='red')
    plt.title("Total Reward")
    
    # Positive Reward Components
    plt.subplot(3, 1, 2)
    for k in ["prod", "alive"]:
        if k in component_history and len(component_history[k]) >= window:
            plt.plot(np.convolve(component_history[k], np.ones(window)/window, mode='valid'), label=k)
    plt.legend()
    plt.title("Positive Reward Components")

    # Negative Penalty Components
    plt.subplot(3, 1, 3)
    for k in ["mat", "vol", "conc", "smooth"]:
        if k in component_history and len(component_history[k]) >= window:
            plt.plot(np.convolve(component_history[k], np.ones(window)/window, mode='valid'), label=k)
    plt.legend()
    plt.title("Penalty Components")
    
    plt.tight_layout()
    plt.savefig('training_results.png')
    plt.close()