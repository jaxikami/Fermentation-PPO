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
                            mass_histories, storage_history, stage_histories):
    """
    Two-figure evaluation plot for the best-reward episode.

    Figure 1 (2×2):  Scheduling | Ethanol
                     Control Flows | Mass Tracking

    Figure 2 (1×3):  Biomass | Sugar Depletion | Inhibitors
    """
    n_reactors = len(reactor_histories)
    reactor_colors = plt.cm.tab10(np.linspace(0, 0.5, n_reactors))

    def smooth_signal(values, window=7):
        arr = np.asarray(values, dtype=np.float64)
        if arr.size < 3 or window <= 1:
            return arr
        w = min(window, arr.size)
        kernel = np.ones(w, dtype=np.float64) / float(w)
        smoothed = np.convolve(arr, kernel, mode='same')
        return smoothed

    # ------------------------------------------------------------------ #
    # FIGURE 1:  2 × 2 overview                                          #
    # ------------------------------------------------------------------ #
    fig1, axes1 = plt.subplots(2, 2, figsize=(18, 11))
    fig1.suptitle('Evaluation Overview — Best Episode',
                  fontsize=14, fontweight='bold')

    # ── (0,0)  Reactor Scheduling ─────────────────────────────────────
    ax_sched = axes1[0, 0]
    t = np.array(time_hours)

    for i in range(n_reactors):
        stages = np.array(stage_histories[i], dtype=int)
        y_center = n_reactors - 1 - i          # reactor 1 at top
        bar_height = 0.7

        # Draw a filled rectangle for every stage segment
        start_idx = 0
        while start_idx < len(stages):
            current_stage = stages[start_idx]
            # Find where this stage ends
            end_idx = start_idx + 1
            while end_idx < len(stages) and stages[end_idx] == current_stage:
                end_idx += 1
            t0 = t[start_idx]
            t1 = t[end_idx] if end_idx < len(t) else t[-1]
            ax_sched.barh(
                y_center, t1 - t0, left=t0, height=bar_height,
                color=STAGE_COLORS[current_stage], edgecolor='none', alpha=0.85
            )
            start_idx = end_idx

    ax_sched.set_yticks(range(n_reactors))
    ax_sched.set_yticklabels([f'R{n_reactors - i}' for i in range(n_reactors)])
    ax_sched.set_xlabel('Time (hours)')
    ax_sched.set_title('Reactor Stage Scheduling')
    ax_sched.set_xlim(t[0], t[-1])

    # Stage colour legend
    from matplotlib.patches import Patch
    legend_patches = [Patch(color=STAGE_COLORS[s], label=STAGE_NAMES[s])
                      for s in sorted(STAGE_NAMES)]
    ax_sched.legend(handles=legend_patches, loc='lower right',
                    fontsize='x-small', ncol=2)
    ax_sched.grid(axis='x', linestyle='--', alpha=0.4)

    # ── (0,1)  Product (Ethanol) Concentration ───────────────────────
    ax_eth = axes1[0, 1]
    ax_eth_mass = ax_eth.twinx()

    # Compute total ethanol mass (kg) = sum_i [ Eth_i (g/kg) * M_i (kg) / 1000 ]
    eth_mass_total = np.zeros(len(t))
    for i in range(n_reactors):
        eth_conc = np.array(reactor_histories[i]['Eth'])
        reactor_mass = np.array(mass_histories[i])
        eth_mass_total += eth_conc * reactor_mass / 1000.0
        ax_eth.plot(t, eth_conc,
                    color=reactor_colors[i], label=f'R{i+1} conc.')

    ax_eth_mass.plot(t, eth_mass_total,
                     color='black', linestyle='--', linewidth=1.5,
                     label='Total EtOH (kg)')
    ax_eth_mass.set_ylabel('Total Ethanol (kg)', color='black')
    ax_eth_mass.tick_params(axis='y', labelcolor='black')
    ax_eth_mass.set_ylim(bottom=0)

    ax_eth.set_title('Product (Ethanol) Concentration')
    ax_eth.set_xlabel('Time (hours)')
    ax_eth.set_ylabel('Concentration (g/kg)')
    lines1, lab1 = ax_eth.get_legend_handles_labels()
    lines2, lab2 = ax_eth_mass.get_legend_handles_labels()
    ax_eth.legend(lines1 + lines2, lab1 + lab2,
                  loc='upper left', fontsize='x-small')
    ax_eth.grid(True, linestyle='--', alpha=0.4)

    # ── (1,0)  Control Flow Rates ─────────────────────────────────────
    ax_lf = axes1[1, 0]
    ax_c5 = ax_lf.twinx()
    stride = max(1, len(t) // 250)  # keep overview readable for long episodes
    t_plot = t[::stride]
    for i in range(n_reactors):
        lf_i = smooth_signal(flows[f'LF_{i+1}'])[::stride]
        out_i = smooth_signal(flows[f'Out_{i+1}'])[::stride]
        c5_i = smooth_signal(flows[f'C5_{i+1}'])[::stride]
        ax_lf.plot(t_plot, lf_i,
                   color=reactor_colors[i], linewidth=1.8, label=f'R{i+1} LF')
        ax_lf.plot(t_plot, out_i,
                   color=reactor_colors[i], linestyle='-.', alpha=0.8,
                   linewidth=1.4, label=f'R{i+1} Out')
        ax_c5.plot(t_plot, c5_i,
                   color=reactor_colors[i], linestyle='--', linewidth=1.6,
                   alpha=0.9, label=f'R{i+1} C5')
    ax_lf.set_ylabel('LF & Outflow (kg/s)')
    ax_c5.set_ylabel('C5 Flow (kg/s)', color='gray')
    ax_lf.set_ylim(bottom=0)
    ax_c5.set_ylim(bottom=0)
    ax_lf.set_title('Control Flow Rates (Smoothed & Decimated)')
    ax_lf.set_xlabel('Time (hours)')
    lines1, lab1 = ax_lf.get_legend_handles_labels()
    lines2, lab2 = ax_c5.get_legend_handles_labels()
    ax_lf.legend(lines1 + lines2, lab1 + lab2,
                 loc='upper center', bbox_to_anchor=(0.5, -0.18),
                 fontsize='xx-small', ncol=3)
    ax_lf.grid(True, linestyle='--', alpha=0.4)

    # ── (1,1)  Mass Tracking ──────────────────────────────────────────
    ax_mass = axes1[1, 1]
    ax_storage = ax_mass.twinx()
    for i in range(n_reactors):
        ax_mass.plot(t, mass_histories[i],
                     color=reactor_colors[i], label=f'R{i+1} Mass')
    ax_storage.plot(t, storage_history, color='black', linestyle='--',
                    linewidth=2.0, label='Storage Tank')
    ax_mass.set_title('Mass Tracking (Reactors & Storage)')
    ax_mass.set_xlabel('Time (hours)')
    ax_mass.set_ylabel('Reactor Mass (kg)')
    ax_storage.set_ylabel('Storage Mass (kg)', color='black')
    ax_storage.tick_params(axis='y', labelcolor='black')
    lines1, lab1 = ax_mass.get_legend_handles_labels()
    lines2, lab2 = ax_storage.get_legend_handles_labels()
    ax_mass.legend(lines1 + lines2, lab1 + lab2, fontsize='x-small', loc='upper right')
    ax_mass.grid(True, linestyle='--', alpha=0.4)

    fig1.tight_layout()
    fig1.savefig('evaluation_overview.png', dpi=150)
    plt.close(fig1)

    # ------------------------------------------------------------------ #
    # FIGURE 2:  1 × 3 biological detail                                 #
    # ------------------------------------------------------------------ #
    fig2, axes2 = plt.subplots(1, 3, figsize=(18, 5))
    fig2.suptitle('Evaluation Detail — Best Episode',
                  fontsize=14, fontweight='bold')

    # ── Biomass ──────────────────────────────────────────────────────
    ax_bio = axes2[0]
    for i in range(n_reactors):
        ax_bio.plot(t, reactor_histories[i]['Cell'],
                    color=reactor_colors[i], label=f'R{i+1}')
    ax_bio.set_title('Biomass Concentration')
    ax_bio.set_xlabel('Time (hours)')
    ax_bio.set_ylabel('g/kg')
    ax_bio.legend(fontsize='x-small')
    ax_bio.grid(True, linestyle='--', alpha=0.4)

    # ── Sugar Depletion ───────────────────────────────────────────────
    ax_sug = axes2[1]
    for i in range(n_reactors):
        ax_sug.plot(t, reactor_histories[i]['G'],
                    color=reactor_colors[i], alpha=0.85,
                    label=f'R{i+1} Glu')
        ax_sug.plot(t, reactor_histories[i]['X'],
                    color=reactor_colors[i], linestyle=':',
                    label=f'R{i+1} Xyl')
    ax_sug.set_title('Sugar Depletion')
    ax_sug.set_xlabel('Time (hours)')
    ax_sug.set_ylabel('g/kg')
    ax_sug.legend(fontsize='xx-small', ncol=2)
    ax_sug.grid(True, linestyle='--', alpha=0.4)

    # ── Inhibitor Levels ─────────────────────────────────────────────
    ax_inh = axes2[2]
    for i in range(n_reactors):
        ax_inh.plot(t, reactor_histories[i]['F'],
                    color=reactor_colors[i],
                    label=f'R{i+1} Furf')
        ax_inh.plot(t, reactor_histories[i]['HMF'],
                    color=reactor_colors[i], linestyle='--',
                    label=f'R{i+1} HMF')
    ax_inh.set_title('Inhibitor Levels')
    ax_inh.set_xlabel('Time (hours)')
    ax_inh.set_ylabel('g/kg')
    ax_inh.legend(fontsize='xx-small', ncol=2)
    ax_inh.grid(True, linestyle='--', alpha=0.4)

    fig2.tight_layout()
    fig2.savefig('evaluation_detail.png', dpi=150)
    plt.close(fig2)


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
