import numpy as np
import matplotlib.pyplot as plt
import csv

# --- LOGGING UTILS ---


def initialize_csv(base_name, n_reactors, species_names):
    """
    Initializes one CSV log file per reactor with a clean column schema:
      - Identity:   Episode, Total_Reward, Avg_Reward
      - Material:   Mass, <species × 15>
      - Reward:     prod, constraint, eff, smoothing, serl_shaping, eth_harvested
      - Flag:       constraint_violated  (0/1, 1 = any G1/G2/G3 hit this episode)
    """
    file_names = [f"reactor_{i+1}_{base_name}" for i in range(n_reactors)]

    material_headers = ['Mass'] + list(species_names)
    reward_headers = ['prod', 'constraint', 'eff', 'smoothing',
                      'serl_shaping', 'eth_harvested']
    header = (['Episode', 'Total_Reward', 'Avg_Reward'] +
              material_headers + reward_headers + ['constraint_violated'])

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


STAGE_NAMES = {0: 'C5 Feed', 1: 'LF+C5 Feed',
               2: 'Reaction', 3: 'Harvest', 4: 'Cleanup'}
STAGE_COLORS = {0: '#4E9AF1', 1: '#F1A14E',
                2: '#6DBF67', 3: '#E05C5C', 4: '#9B59B6'}


def plot_evaluation_results(time_hours, reactor_histories, flows,
                            mass_histories, storage_history, stage_histories,
                            hard_violation_count=0):
    """
        Save evaluation plots as:
            1) One PNG per reactor with reactor-specific trajectories.
            2) One separate total-system summary PNG laid out as 1x2.
    """
    n_reactors = len(reactor_histories)
    reactor_colors = plt.cm.tab10(np.linspace(0, 0.9, n_reactors))

    def smooth_signal(values, window=7):
        arr = np.asarray(values, dtype=np.float64)
        if arr.size < 3 or window <= 1:
            return arr
        w = min(window, arr.size)
        kernel = np.ones(w, dtype=np.float64) / float(w)
        smoothed = np.convolve(arr, kernel, mode='same')
        return smoothed

    t = np.array(time_hours)
    # Stage colour legend entries
    from matplotlib.patches import Patch
    legend_patches = [Patch(color=STAGE_COLORS[s], label=STAGE_NAMES[s])
                      for s in sorted(STAGE_NAMES)]

    # ------------------------------------------------------------------ #
    # ONE FIGURE PER REACTOR                                             #
    # ------------------------------------------------------------------ #
    stride = max(1, len(t) // 250)
    t_plot = t[::stride]

    for i in range(n_reactors):
        fig_r, axes_r = plt.subplots(2, 2, figsize=(14, 9))
        fig_r.suptitle(f'Evaluation Detail - Reactor {i+1} (Best Episode)',
                       fontsize=13, fontweight='bold')

        # (0,0) Stage schedule for this reactor
        ax_sched = axes_r[0, 0]
        stages = np.array(stage_histories[i], dtype=int)
        start_idx = 0
        while start_idx < len(stages):
            current_stage = stages[start_idx]
            end_idx = start_idx + 1
            while end_idx < len(stages) and stages[end_idx] == current_stage:
                end_idx += 1
            t0 = t[start_idx]
            t1 = t[end_idx] if end_idx < len(t) else t[-1]
            ax_sched.barh(
                0, t1 - t0, left=t0, height=0.65,
                color=STAGE_COLORS[current_stage], edgecolor='none', alpha=0.9
            )
            start_idx = end_idx
        ax_sched.set_yticks([0])
        ax_sched.set_yticklabels([f'R{i+1}'])
        ax_sched.set_xlim(t[0], t[-1])
        ax_sched.set_xlabel('Time (hours)')
        ax_sched.set_title('Stage Scheduling')
        ax_sched.legend(handles=legend_patches, loc='lower right',
                        fontsize='xx-small', ncol=2)
        ax_sched.grid(axis='x', linestyle='--', alpha=0.4)

        # (0,1) Reactor concentrations
        ax_conc = axes_r[0, 1]
        ax_conc.plot(t, reactor_histories[i]['Eth'],
                     label='Ethanol', linewidth=1.8)
        ax_conc.plot(t, reactor_histories[i]['Cell'],
                     label='Biomass', linewidth=1.5)
        ax_conc.plot(t, reactor_histories[i]['G'], label='Glucose', alpha=0.85)
        ax_conc.plot(t, reactor_histories[i]['X'], label='Xylose', alpha=0.85)
        ax_conc.plot(t, reactor_histories[i]['F'],
                     label='Furfural', linestyle='--')
        ax_conc.plot(t, reactor_histories[i]
                     ['HMF'], label='HMF', linestyle=':')
        ax_conc.set_title('Species Concentrations')
        ax_conc.set_xlabel('Time (hours)')
        ax_conc.set_ylabel('g/kg')
        ax_conc.legend(fontsize='xx-small', ncol=2)
        ax_conc.grid(True, linestyle='--', alpha=0.4)

        # (1,0) Control flows for this reactor
        ax_flow = axes_r[1, 0]
        ax_flow.plot(t_plot, smooth_signal(flows[f'LF_{i+1}'])[::stride],
                     label='LF', linewidth=1.8)
        ax_flow.plot(t_plot, smooth_signal(flows[f'C5_{i+1}'])[::stride],
                     label='C5', linewidth=1.6, linestyle='--')
        ax_flow.plot(t_plot, smooth_signal(flows[f'Out_{i+1}'])[::stride],
                     label='Out', linewidth=1.4, linestyle='-.')
        ax_flow.set_title('Control Flows (Smoothed)')
        ax_flow.set_xlabel('Time (hours)')
        ax_flow.set_ylabel('kg/s')
        ax_flow.set_ylim(bottom=0)
        ax_flow.legend(fontsize='x-small')
        ax_flow.grid(True, linestyle='--', alpha=0.4)

        # (1,1) Mass tracking for this reactor
        ax_mass = axes_r[1, 1]
        ax_mass.plot(
            t, mass_histories[i], color=reactor_colors[i], label='Reactor Mass')
        ax_mass.set_title('Mass Tracking')
        ax_mass.set_xlabel('Time (hours)')
        ax_mass.set_ylabel('Reactor Mass (kg)')
        ax_mass.legend(fontsize='x-small', loc='upper right')
        ax_mass.grid(True, linestyle='--', alpha=0.4)

        fig_r.tight_layout()
        fig_r.savefig(f'evaluation_reactor_{i+1}.png', dpi=150)
        plt.close(fig_r)

    # ------------------------------------------------------------------ #
    # TOTAL SUMMARY FIGURE: 1 x 3                                        #
    # ------------------------------------------------------------------ #
    fig_total, axes_total = plt.subplots(1, 3, figsize=(18, 5.5))
    fig_total.suptitle('Evaluation Total Summary - Best Episode',
                       fontsize=13, fontweight='bold')

    # (0) Total ethanol mass + storage mass
    ax_eth = axes_total[0]
    ax_storage = ax_eth.twinx()
    eth_mass_total = np.zeros(len(t))
    for i in range(n_reactors):
        eth_conc = np.array(reactor_histories[i]['Eth'])
        reactor_mass = np.array(mass_histories[i])
        eth_mass_total += eth_conc * reactor_mass / 1000.0
    ax_eth.plot(t, eth_mass_total, color='tab:green', linewidth=2.0,
                label='Total Ethanol (kg)')
    ax_storage.plot(t, storage_history, color='black', linestyle='--',
                    linewidth=1.7, label='Storage Mass (kg)')
    ax_eth.set_title('Total Product and Storage')
    ax_eth.set_xlabel('Time (hours)')
    ax_eth.set_ylabel('Total Ethanol (kg)', color='tab:green')
    ax_eth.tick_params(axis='y', labelcolor='tab:green')
    ax_storage.set_ylabel('Storage Mass (kg)', color='black')
    ax_storage.tick_params(axis='y', labelcolor='black')
    lines1, lab1 = ax_eth.get_legend_handles_labels()
    lines2, lab2 = ax_storage.get_legend_handles_labels()
    ax_eth.legend(lines1 + lines2, lab1 + lab2,
                  fontsize='x-small', loc='upper left')
    ax_eth.grid(True, linestyle='--', alpha=0.4)

    # (1) Total flows across all reactors
    ax_flow_total = axes_total[1]
    total_lf = np.zeros(len(t_plot))
    total_c5 = np.zeros(len(t_plot))
    total_out = np.zeros(len(t_plot))
    for i in range(n_reactors):
        total_lf += smooth_signal(flows[f'LF_{i+1}'])[::stride]
        total_c5 += smooth_signal(flows[f'C5_{i+1}'])[::stride]
        total_out += smooth_signal(flows[f'Out_{i+1}'])[::stride]
    ax_flow_total.plot(t_plot, total_lf, label='Total LF', linewidth=1.8)
    ax_flow_total.plot(t_plot, total_c5, label='Total C5',
                       linewidth=1.8, linestyle='--')
    ax_flow_total.plot(t_plot, total_out, label='Total Out',
                       linewidth=1.6, linestyle='-.')
    ax_flow_total.set_title('Total Control Flows')
    ax_flow_total.set_xlabel('Time (hours)')
    ax_flow_total.set_ylabel('kg/s')
    ax_flow_total.set_ylim(bottom=0)
    ax_flow_total.legend(fontsize='x-small')
    ax_flow_total.grid(True, linestyle='--', alpha=0.4)

    # (2) Total Hard Violations Bar Chart
    ax_viol = axes_total[2]
    ax_viol.bar(['Hard\nViolations'], [hard_violation_count],
                color='maroon', width=0.4)
    ax_viol.set_title('Constraint Violations')
    ax_viol.set_ylabel('Count (timesteps)')
    ax_viol.yaxis.get_major_locator().set_params(integer=True)
    ax_viol.grid(axis='y', linestyle='--', alpha=0.4)

    fig_total.tight_layout()
    fig_total.savefig('evaluation_total.png', dpi=150)
    plt.close(fig_total)


def plot_training_results(rewards, component_history, window=100):
    plt.figure(figsize=(12, 10))

    # --- Top: Total Reward ---
    plt.subplot(3, 1, 1)
    plt.plot(rewards, alpha=0.3, color='gray')
    if len(rewards) >= window:
        avg_rew = np.convolve(rewards, np.ones(window)/window, mode='valid')
        plt.plot(np.arange(window-1, len(rewards)), avg_rew, color='red')

        # Focus y-axis on the moving average specifically so spikes don't hide progress
        pad = (max(avg_rew) - min(avg_rew)) * 0.1
        plt.ylim(min(avg_rew) - max(1.0, pad), max(avg_rew) + max(1.0, pad))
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
            smoothed = np.convolve(
                component_history[k], np.ones(window)/window, mode='valid')
            ax.plot(smoothed, label=k, color=color, linestyle=ls)
    ax1.set_ylabel("prod reward", color="blue")
    ax2.set_ylabel("eth harvested (kg)", color="orange")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               loc="upper left", fontsize="x-small")
    ax1.set_title("Production Components")

    # --- Bottom: Penalty Components ---
    # flow_gate_penalty is accumulated raw (sum of per-step values, ~150/ep).
    # The actual reward penalty applied is 0.001 * per_step_value, so scale
    # the displayed total by 0.001 to match the other penalties in reward units.
    plt.subplot(3, 1, 3)
    for k in ["constraint", "eff", "smoothing"]:
        if k in component_history and len(component_history[k]) >= window:
            smoothed = np.convolve(
                component_history[k], np.ones(window)/window, mode='valid')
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
