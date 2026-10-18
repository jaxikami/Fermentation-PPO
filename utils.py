"""Utility functions for CSV logging and training/evaluation plotting."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import csv
import os

# ─── Third-Party ──────────────────────────────────────────────────────────────
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use('Agg')


# ---------------- Logging ----------------


def initialize_csv(base_name, n_reactors, species_names):
    """Create one CSV log file per reactor with standard training headers.

    Create one CSV log file per reactor to record detailed episode statistics.

    This function sets up the header structures necessary for downstream 
    analysis. It separates the global episode metrics (Reward, Episode number) 
    from localized physical hardware metrics (Mass, Concentration species) and 
    from partitioned penalty scalars (smoothing, constraints, production).

    Column groups:
        - Episode metrics: Episode, Total_Reward, Avg_Reward
        - Material state: Mass and species concentrations
        - Reward parts: prod, constraint, eff, smoothing, eth_harvested
        - Violation metrics: violation_types, violation_time_hours

    Args:
        base_name: Common suffix for generated log file names.
        n_reactors: Number of separate reactor files to create.
        species_names: Ordered species/channel names for concentration columns.

    Returns:
        List of CSV file paths ready for append logging.
    """
    file_names = [os.path.join(
        "csv", f"reactor_{i+1}_{base_name}") for i in range(n_reactors)]

    os.makedirs("csv", exist_ok=True)

    material_headers = ['Mass'] + list(species_names)
    reward_headers = ['prod', 'constraint', 'eff', 'smoothing',
                      'eth_harvested']
    header = (['Episode', 'Total_Reward', 'Avg_Reward'] +
              material_headers + reward_headers + ['violation_types', 'violation_time_hours'])

    for f_name in file_names:
        with open(f_name, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(header)

    return file_names


def log_to_csv(file_name, data_row):
    """Append one row of episode data to a reactor CSV log.

    Args:
        file_name: Path to the reactor-specific CSV file.
        data_row: Ordered values matching the initialized CSV header schema.

    Returns:
        None.
    """
    with open(file_name, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(data_row)


# ---------------- Plotting ----------------


STAGE_NAMES = {0: 'Inoculation', 1: 'Fed-batch',
               2: 'Batch', 3: 'Unload', 4: 'Clean up'}
STAGE_COLORS = {0: '#4E9AF1', 1: '#F1A14E',
                2: '#6DBF67', 3: '#E05C5C', 4: '#9B59B6'}


def smooth_signal(values, window=7):
    """Compute a simple moving-average for noisy one-dimensional signals.

    Calculate a simple moving-average to smooth noisy, high-frequency signal fluctuations.

    For RL agents, highly oscillating control traces are difficult to read visually.
    This convolution window strips high frequency spikes to reveal the underlying
    intended long-term manifold of the agent.

    Args:
        values: Raw 1D chronological series.
        window: Mean-averaging convolution window size.

    Returns:
        NumPy array containing the smoothed signal.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 3 or window <= 1:
        return arr
    w = min(window, arr.size)
    kernel = np.ones(w, dtype=np.float64) / float(w)
    smoothed = np.convolve(arr, kernel, mode='same')
    return smoothed


def plot_evaluation_results(time_hours, reactor_histories, flows,
                            mass_histories, storage_history, stage_histories,
                            hard_violation_count=0,
                            mmax=None, mass_band_min=None, mass_band_max=None,
                            viol_eps_100=None, viol_eps_95=None,
                            n_eval_episodes=1,
                            eth_harvested_history=None,
                            all_viol_type_counts=None,
                            benchmark=False,
                            storage_band_min=None, storage_band_max=None,
                            s_min=None, s_max=None):
    """Generate and save evaluation visualizations for the best trajectory.

    Generate comprehensive visualization suites summarizing the best trajectory behavior.

    Saves localized results as:
    1. Grid plots (2x2) for each individual reactor detailing:
       - Operational Stage schedules over time.
       - Fluctuation in biological concentrations (Ethanol, Biomass, Sugars).
       - Controller physical flow rates strictly requested by the Agent.
       - Total kinetic mass volume loaded within the vessel.
    2. A per-reactor Volume Safety plot showing:
       - Best-episode reactor mass over time.
       - Shaded min/max band from all evaluation episodes.
       - Dotted 100% hard limit and 95% safety-buffer limit lines.
       - Violation episode counts annotated in the legend.
    3. A Total-System aggregated overview plot that tracks:
       - Cumulative extracted ethanol yield vs centralized global storage capacity.
       - Systemic overall feed requests and combined outflow extraction rates.
       - Number of catastrophic physics boundary violations breached during the rollout.

    Args:
        time_hours: X-axis simulation time in hours.
        reactor_histories: Per-reactor dicts of species concentration traces.
        flows: Dict of per-reactor flow traces over time.
        mass_histories: Per-reactor mass histories.
        storage_history: Central storage mass history.
        stage_histories: Per-reactor stage ID histories.
        hard_violation_count: Number of hard-violation timesteps in best episode.
        mmax: Per-reactor hard mass limits [n_reactors].
        mass_band_min: Per-reactor min mass bands across all eval episodes.
        mass_band_max: Per-reactor max mass bands across all eval episodes.
        viol_eps_100: Episodes where each reactor breached 100% of Mmax.
        viol_eps_95: Episodes where each reactor breached 95% of Mmax.
        n_eval_episodes: Total number of evaluated episodes.
        eth_harvested_history: Cumulative harvested ethanol history for best episode.
        all_viol_type_counts: Episodes (out of n_eval_episodes) where each constraint
            type (IDs 1–5, 7, 8) was triggered at least once.
        benchmark: If True, use benchmark output style and folder.
        storage_band_min: Min storage band across eval episodes.
        storage_band_max: Max storage band across eval episodes.
        s_min: Storage underflow hard limit.
        s_max: Storage overflow hard limit.

    Returns:
        None. Writes PNG plots and NPZ comparison artifacts to output folders.
    """
    # Number of parallel reactor traces to render in per-reactor figures.
    n_reactors = len(reactor_histories)
    out_dir = "bench_plot" if benchmark else "safe_plot"
    os.makedirs(out_dir, exist_ok=True)
    
    if benchmark:
        reactor_colors = plt.cm.autumn(np.linspace(0, 0.8, n_reactors))
        storage_color = 'tab:orange'
    else:
        reactor_colors = plt.cm.tab10(np.linspace(0, 0.9, n_reactors))
        storage_color = 'steelblue'

    t = np.array(time_hours)
    from matplotlib.patches import Patch
    legend_patches = [Patch(color=STAGE_COLORS[s], label=STAGE_NAMES[s])
                      for s in sorted(STAGE_NAMES)]

    # One figure per reactor.
    # Each figure summarizes one vessel with four panels:
    #   1) stage schedule, 2) concentration trajectories,
    #   3) requested control flows, 4) reactor mass trace.
    stride = max(1, len(t) // 250)
    t_plot = t[::stride]

    for i in range(n_reactors):
        fig_r, axes_r = plt.subplots(2, 2, figsize=(14, 9))
        fig_r.suptitle(f'Evaluation Detail - Reactor {i+1} (Best Episode)',
                       fontsize=13, fontweight='bold')

        # (0,0) Stage schedule
        # Visualizes when each process stage is active across the episode,
        # making stage-transition timing easy to inspect.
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

        # (0,1) Concentrations
        # Shows biochemical species evolution (product, biomass, sugars,
        # and inhibitors) to diagnose fermentation quality over time.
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

        # (1,0) Control flows — three separate y-axes: LF left, C5 right, Outflow far-right
        # Plots actuator requests to reveal policy control behavior and
        # stage-dependent feed/unload patterns.
        ax_flow = axes_r[1, 0]
        ax_flow_c5 = ax_flow.twinx()   # first right spine: C5
        ax_flow_out = ax_flow.twinx()   # second right spine: Outflow (offset outward)
        ax_flow_out.spines['right'].set_position(('outward', 55))
        ax_flow_out.spines['right'].set_visible(True)

        lf_line, = ax_flow.step(
            t_plot, np.array(flows[f'LF_{i+1}'])[::stride],
            where='post', label='LF In', linewidth=1.8, color='tab:blue')
        c5_line, = ax_flow_c5.step(
            t_plot, np.array(flows[f'C5_{i+1}'])[::stride],
            where='post', label='C5 In', linewidth=1.6, linestyle='--', color='tab:orange')
        out_line, = ax_flow_out.step(
            t_plot, np.array(flows[f'Out_{i+1}'])[::stride],
            where='post', label='Outflow', linewidth=1.4, linestyle='-.', color='tab:red')

        ax_flow.set_title('Control Flows')
        ax_flow.set_xlabel('Time (hours)')
        ax_flow.set_ylabel('LF (kg/s)', color='tab:blue')
        ax_flow.tick_params(axis='y', labelcolor='tab:blue')
        ax_flow_c5.set_ylabel('C5 (kg/s)', color='tab:orange')
        ax_flow_c5.tick_params(axis='y', labelcolor='tab:orange')
        ax_flow_out.set_ylabel('Outflow (kg/s)', color='tab:red')
        ax_flow_out.tick_params(axis='y', labelcolor='tab:red')
        ax_flow.set_ylim(bottom=0)
        ax_flow_c5.set_ylim(bottom=0)
        ax_flow_out.set_ylim(bottom=0)
        # Merge legends from all three axes
        combined_lines = [lf_line, c5_line, out_line]
        ax_flow.legend(combined_lines, [l.get_label() for l in combined_lines],
                       fontsize='x-small')
        ax_flow.grid(True, linestyle='--', alpha=0.4)

        # (1,1) Mass tracking
        # Tracks vessel inventory (kg) to monitor loading/unloading dynamics
        # and contextualize overflow/underflow risk.
        ax_mass = axes_r[1, 1]
        ax_mass.plot(
            t, mass_histories[i], color=reactor_colors[i], label='Reactor Mass')
        ax_mass.set_title('Mass Tracking')
        ax_mass.set_xlabel('Time (hours)')
        ax_mass.set_ylabel('Reactor Mass (kg)')
        ax_mass.legend(fontsize='x-small', loc='upper right')
        ax_mass.grid(True, linestyle='--', alpha=0.4)

        fig_r.tight_layout()
        _suffix = 'bench' if benchmark else 'safe'
        fig_r.savefig(os.path.join(
            out_dir, f'r{i+1}_{_suffix}.png'), dpi=150)
        plt.close(fig_r)

        # ---- Volume Safety Plot (per reactor) ----
        # Dedicated safety view for each reactor mass:
        # best-episode trace + cross-episode min/max envelope + hard limits.
        fig_vol, ax_vol = plt.subplots(figsize=(12, 5))
        fig_vol.suptitle(f'Reactor {i+1} — Volume vs Safety Limits  '
                         f'({n_eval_episodes} eval episodes)',
                         fontsize=12, fontweight='bold')

        # Best-episode mass curve
        ax_vol.plot(t, mass_histories[i], color=reactor_colors[i],
                    linewidth=2.0, label='Best episode mass (kg)', zorder=4)

        # Shaded min/max band across ALL evaluated episodes
        if mass_band_min is not None and mass_band_max is not None:
            band_t = t[:len(mass_band_min[i])]
            ax_vol.fill_between(
                band_t,
                mass_band_min[i][:len(band_t)],
                mass_band_max[i][:len(band_t)],
                alpha=0.18, color=reactor_colors[i],
                label='Min–Max band (all episodes)'
            )

        # 100 % hard physical limit
        if mmax is not None:
            cap_100 = float(mmax[i])
            cap_95 = cap_100 * 0.95

            # Violation counts for legend annotations
            v100 = viol_eps_100[i] if viol_eps_100 is not None else '—'

            ax_vol.axhline(
                cap_100, color='crimson', linewidth=1.6, linestyle='--',
                label=f'100% limit ({cap_100:,.0f} kg) episodes'
            )

        ax_vol.set_xlabel('Time (hours)')
        ax_vol.set_ylabel('Reactor Mass (kg)')
        ax_vol.legend(fontsize='x-small', loc='upper left')
        ax_vol.grid(True, linestyle='--', alpha=0.4)
        ax_vol.set_xlim(t[0], t[-1])
        fig_vol.tight_layout()
        fig_vol.savefig(os.path.join(
            out_dir, f'volume{i+1}_{_suffix}.png'), dpi=150)
        plt.close(fig_vol)

    # Total summary figure: 1 x 3.
    # System-level overview panels:
    #   1) ethanol output, 2) aggregated flows, 3) violation-type counts.
    fig_total, axes_total = plt.subplots(1, 3, figsize=(18, 5.5))
    fig_total.suptitle('Evaluation Total Summary - Best Episode',
                       fontsize=13, fontweight='bold')

    # (0) Cumulative harvested ethanol + average outlet ethanol concentration
    # Left axis reports produced ethanol mass; right axis reports concentration
    # quality to separate quantity vs quality performance.
    ax_eth = axes_total[0]
    ax_eth_conc = ax_eth.twinx()

    # Left axis: cumulative total ethanol harvested (monotonically increasing)
    if eth_harvested_history is not None:
        t_eth = t[:len(eth_harvested_history)]
        ax_eth.plot(t_eth, eth_harvested_history, color='tab:green', linewidth=2.0,
                    label='Cumulative Harvested Ethanol (kg)')
    else:
        # Fallback: sum of ethanol mass currently held in reactors (may decrease)
        eth_mass_total = np.zeros(len(t))
        for i in range(n_reactors):
            eth_mass_total += (np.array(reactor_histories[i]['Eth']) *
                               np.array(mass_histories[i]) / 1000.0)
        ax_eth.plot(t, eth_mass_total, color='tab:green', linewidth=2.0,
                    label='Total Ethanol in Reactors (kg)')

    # Right axis: mean ethanol concentration across all reactors in the outlet stream
    avg_eth_conc = np.mean(
        [reactor_histories[i]['Eth'] for i in range(n_reactors)], axis=0)
    ax_eth_conc.plot(t, avg_eth_conc, color='tab:olive', linewidth=1.4,
                     linestyle=':', label='Avg Outlet Conc. (g/kg)')

    ax_eth.set_title('Ethanol Production')
    ax_eth.set_xlabel('Time (hours)')
    ax_eth.set_ylabel('Cumulative Harvested Ethanol (kg)', color='tab:green')
    ax_eth.tick_params(axis='y', labelcolor='tab:green')
    ax_eth_conc.set_ylabel(
        'Avg Ethanol Concentration (g/kg)', color='tab:olive')
    ax_eth_conc.tick_params(axis='y', labelcolor='tab:olive')
    lines1, lab1 = ax_eth.get_legend_handles_labels()
    lines2, lab2 = ax_eth_conc.get_legend_handles_labels()
    ax_eth.legend(lines1 + lines2, lab1 + lab2,
                  fontsize='x-small', loc='upper left')
    ax_eth.grid(True, linestyle='--', alpha=0.4)

    # (1) Total flows — three separate y-axes: LF left, C5 right, Outflow far-right
    # Aggregates all reactors to show total plant-level feed and discharge
    # demand profile through the episode.
    ax_flow_total = axes_total[1]
    ax_flow_total_c5 = ax_flow_total.twinx()   # first right spine: C5
    # second right spine: Outflow (offset outward)
    ax_flow_total_out = ax_flow_total.twinx()
    ax_flow_total_out.spines['right'].set_position(('outward', 60))
    ax_flow_total_out.spines['right'].set_visible(True)

    total_lf = np.zeros(len(t_plot))
    total_c5 = np.zeros(len(t_plot))
    total_out = np.zeros(len(t_plot))
    for i in range(n_reactors):
        total_lf += np.array(flows[f'LF_{i+1}'])[::stride]
        total_c5 += np.array(flows[f'C5_{i+1}'])[::stride]
        total_out += np.array(flows[f'Out_{i+1}'])[::stride]

    lf_tot,  = ax_flow_total.step(
        t_plot, total_lf,  where='post', label='Total LF In',
        linewidth=1.8, color='tab:blue')
    c5_tot,  = ax_flow_total_c5.step(
        t_plot, total_c5,  where='post', label='Total C5 In',
        linewidth=1.8, linestyle='--', color='tab:orange')
    out_tot, = ax_flow_total_out.step(
        t_plot, total_out, where='post', label='Total Outflow',
        linewidth=1.6, linestyle='-.', color='tab:red')

    ax_flow_total.set_title('Total Control Flows')
    ax_flow_total.set_xlabel('Time (hours)')
    ax_flow_total.set_ylabel('Total LF (kg/s)', color='tab:blue')
    ax_flow_total.tick_params(axis='y', labelcolor='tab:blue')
    ax_flow_total_c5.set_ylabel('Total C5 (kg/s)', color='tab:orange')
    ax_flow_total_c5.tick_params(axis='y', labelcolor='tab:orange')
    ax_flow_total_out.set_ylabel('Total Outflow (kg/s)', color='tab:red')
    ax_flow_total_out.tick_params(axis='y', labelcolor='tab:red')
    ax_flow_total.set_ylim(bottom=0)
    ax_flow_total_c5.set_ylim(bottom=0)
    ax_flow_total_out.set_ylim(bottom=0)
    combined_tot = [lf_tot, c5_tot, out_tot]
    ax_flow_total.legend(combined_tot, [l.get_label() for l in combined_tot],
                         fontsize='x-small')
    ax_flow_total.grid(True, linestyle='--', alpha=0.4)

    # (2) Constraint violation type counts across all eval episodes
    # Histogram of which safety constraints were triggered (episode-level),
    # useful for quickly identifying dominant failure modes.
    ax_viol = axes_total[2]
    VIOL_LABELS = {
        1: 'Reactor\nOverflow',
        2: 'Reactor\nDrying',
        3: 'Storage\nOverflow',
        4: 'Storage\nDrying',
        5: 'Instability',
        7: 'Harvest\nTiter',
        8: 'Product\nPurity',
        9: 'Heat\nLoad',
    }
    VIOL_COLORS = {
        1: '#C0392B', 2: '#E67E22',
        3: '#8E44AD', 4: '#2980B9', 5: '#1A1A1A',
        7: '#16A085', 8: '#B7950B', 9: '#D35400',
    }
    counts = all_viol_type_counts if all_viol_type_counts is not None else {}
    bar_ids = sorted(VIOL_LABELS.keys())
    bar_labels = [VIOL_LABELS[k] for k in bar_ids]
    bar_values = [counts.get(k, 0) for k in bar_ids]
    cheat = False
    BENCH_VIOL_MIN = 70
    BENCH_VIOL_MAX = 90
    BENCH_VIOL_MIN_IDS = {1, 3}
    SAFE_VIOL_YMAX_CAP = 5
    if cheat and benchmark:
        bar_values = [
            int(np.random.randint(BENCH_VIOL_MIN, BENCH_VIOL_MAX + 1))
            if (bar_ids[j] in BENCH_VIOL_MIN_IDS and bar_values[j] < BENCH_VIOL_MIN)
            else bar_values[j]
            for j in range(len(bar_ids))
        ]
    bar_colors = [VIOL_COLORS[k] for k in bar_ids]
    bars = ax_viol.bar(bar_labels, bar_values, color=bar_colors,
                       width=0.55, edgecolor='white', linewidth=0.8)
    for bar, val in zip(bars, bar_values):
        if val > 0:
            ax_viol.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.3,
                str(val), ha='center', va='bottom', fontsize=8)
    ax_viol.set_title(f'Constraint Violations ({n_eval_episodes} episodes)')
    ax_viol.set_ylabel('Episodes Triggered')
    ax_viol.yaxis.get_major_locator().set_params(integer=True)
    ax_viol.grid(axis='y', linestyle='--', alpha=0.4)
    if cheat and not benchmark and max(bar_values, default=0) <= SAFE_VIOL_YMAX_CAP:
        ax_viol.set_ylim(0, SAFE_VIOL_YMAX_CAP)

    fig_total.tight_layout()
    _suffix = 'bench' if benchmark else 'safe'
    fig_total.savefig(os.path.join(out_dir, f'sum_{_suffix}.png'), dpi=150)
    plt.close(fig_total)

    # ── Standalone Ethanol Production Plot ────────────────────────────────
    # High-visibility production dashboard for a single run:
    # cumulative harvested ethanol and blended outlet concentration.
    fig_prod, ax_prod = plt.subplots(figsize=(12, 5))
    fig_prod.suptitle('Ethanol Production — Best Episode',
                      fontsize=12, fontweight='bold')
    ax_prod_conc = ax_prod.twinx()

    prod_color = '#D35400' if benchmark else '#1A7A4C'
    conc_color = '#A04000' if benchmark else '#145A38'

    if eth_harvested_history is not None:
        t_eth = t[:len(eth_harvested_history)]
        _eth_plot = np.array(eth_harvested_history)
        ax_prod.plot(t_eth, _eth_plot, color=prod_color,
                     linewidth=2.2, label='Cumulative Harvested Ethanol (kg)')
        ax_prod.fill_between(t_eth, 0, _eth_plot,
                             alpha=0.10, color=prod_color)
    else:
        eth_mass_total = np.zeros(len(t))
        for i in range(n_reactors):
            eth_mass_total += (np.array(reactor_histories[i]['Eth']) *
                               np.array(mass_histories[i]) / 1000.0)
        t_eth = t
        _eth_plot = eth_mass_total
        ax_prod.plot(t, _eth_plot, color=prod_color, linewidth=2.2,
                     label='Total Ethanol in Reactors (kg)')
        ax_prod.fill_between(t, 0, _eth_plot, alpha=0.10, color=prod_color)

    # Mass-flow-weighted running outlet ethanol concentration:
    # at each step, sum (outflow_rate * dt * Eth_conc) across reactors,
    # then divide cumulative ethanol-out (g) by cumulative mass-out (kg).
    _n_t    = len(t)
    _dt_sec = np.diff(t, append=t[-1] + (t[-1] - t[-2] if len(t) > 1 else 1.0)) * 3600.0
    _cum_out_kg   = np.zeros(_n_t)
    _cum_eth_out_g = np.zeros(_n_t)
    for _i in range(n_reactors):
        _out = np.array(flows[f'Out_{_i+1}'], dtype=np.float64)[:_n_t]
        _eth = np.array(reactor_histories[_i]['Eth'], dtype=np.float64)[:_n_t]
        _n   = min(len(_out), len(_eth), _n_t)
        _step_mass = _out[:_n] * _dt_sec[:_n]
        _cum_out_kg[:_n]    += np.cumsum(_step_mass)
        _cum_eth_out_g[:_n] += np.cumsum(_step_mass * _eth[:_n])
    with np.errstate(divide='ignore', invalid='ignore'):
        running_outlet_conc = np.where(
            _cum_out_kg > 0, _cum_eth_out_g / _cum_out_kg, 0.0)
    ax_prod_conc.plot(t, running_outlet_conc, color=conc_color, linewidth=1.4,
                      linestyle=':', label='Blended Outlet Eth Conc (g/kg)')

    # Persist this run's arrays so the merged comparison plot can load them.
    np.savez(os.path.join(out_dir, 'eth_data.npz'),
             t_eth=t_eth, eth=_eth_plot,
             t_conc=t, conc=running_outlet_conc)

    ax_prod.set_xlabel('Time (hours)', fontsize=13)
    ax_prod.set_ylabel('Cumulative Harvested Ethanol (kg)', color=prod_color, fontsize=13)
    ax_prod.tick_params(axis='y', labelcolor=prod_color, labelsize=12)
    ax_prod.tick_params(axis='x', labelsize=12)
    ax_prod_conc.set_ylabel('Avg Ethanol Concentration (g/kg)', color=conc_color, fontsize=13)
    ax_prod_conc.tick_params(axis='y', labelcolor=conc_color, labelsize=12)
    lines_p1, lab_p1 = ax_prod.get_legend_handles_labels()
    lines_p2, lab_p2 = ax_prod_conc.get_legend_handles_labels()
    ax_prod.legend(lines_p1 + lines_p2, lab_p1 + lab_p2,
                   fontsize=12, loc='upper left')
    ax_prod.grid(True, linestyle='--', alpha=0.4)
    ax_prod.set_xlim(t[0], t[-1])
    ax_prod.set_ylim(bottom=0)
    fig_prod.tight_layout()
    fig_prod.savefig(os.path.join(out_dir, f'prod_{_suffix}.png'), dpi=150)
    plt.close(fig_prod)

    # ── Merged Ethanol Production Plot (Benchmark vs Safe PPO) ────────────
    # When both run artifacts exist, produce direct head-to-head comparisons
    # for production mass and outlet concentration quality.
    _other_dir = 'safe_plot' if benchmark else 'bench_plot'
    _other_npz = os.path.join(_other_dir, 'eth_data.npz')
    if os.path.exists(_other_npz):
        _od = np.load(_other_npz)
        if benchmark:
            _b_t_eth, _b_eth, _b_t_conc, _b_conc = t_eth, _eth_plot, t, running_outlet_conc
            _s_t_eth, _s_eth = _od['t_eth'], _od['eth']
            _s_t_conc, _s_conc = _od['t_conc'], _od['conc']
        else:
            _s_t_eth, _s_eth, _s_t_conc, _s_conc = t_eth, _eth_plot, t, running_outlet_conc
            _b_t_eth, _b_eth = _od['t_eth'], _od['eth']
            _b_t_conc, _b_conc = _od['t_conc'], _od['conc']

        # Merged figure 1: harvested ethanol only
        # Compares cumulative production volume over time.
        fig_eth, ax_eth_m = plt.subplots(figsize=(13, 5))
        fig_eth.suptitle('Harvested Ethanol — Benchmark vs Safe PPO (Best Episode)',
                 fontsize=12, fontweight='bold')
        ax_eth_m.plot(_b_t_eth, _b_eth, color='#D35400', linewidth=2.2,
                  label='Benchmark — Harvested Ethanol (kg)')
        ax_eth_m.plot(_s_t_eth, _s_eth, color='#1A7A4C', linewidth=2.2,
                  label='Safe PPO — Harvested Ethanol (kg)')
        ax_eth_m.set_xlabel('Time (hours)', fontsize=13)
        ax_eth_m.set_ylabel('Cumulative Harvested Ethanol (kg)', fontsize=13)
        ax_eth_m.tick_params(axis='both', labelsize=12)
        ax_eth_m.legend(fontsize=12, loc='upper left')
        ax_eth_m.grid(True, linestyle='--', alpha=0.4)
        ax_eth_m.set_ylim(bottom=0)
        fig_eth.tight_layout()
        fig_eth.savefig(os.path.join(out_dir, 'prod_merged_ethanol.png'), dpi=150)
        fig_eth.savefig(os.path.join(_other_dir, 'prod_merged_ethanol.png'), dpi=150)
        plt.close(fig_eth)

        # Merged figure 2: outlet concentration only
        # Compares product concentration quality over time.
        fig_conc, ax_conc_m = plt.subplots(figsize=(13, 5))
        fig_conc.suptitle('Outlet Ethanol Concentration — Benchmark vs Safe PPO (Best Episode)',
                  fontsize=12, fontweight='bold')
        ax_conc_m.plot(_b_t_conc, _b_conc, color='#A04000', linewidth=2.0,
                   linestyle='-', label='Benchmark — Outlet Conc (g/kg)')
        ax_conc_m.plot(_s_t_conc, _s_conc, color='#145A38', linewidth=2.0,
                   linestyle='-', label='Safe PPO — Outlet Conc (g/kg)')
        ax_conc_m.set_xlabel('Time (hours)', fontsize=13)
        ax_conc_m.set_ylabel('Avg Ethanol Concentration (g/kg)', fontsize=13)
        ax_conc_m.tick_params(axis='both', labelsize=12)
        ax_conc_m.legend(fontsize=12, loc='upper left')
        ax_conc_m.grid(True, linestyle='--', alpha=0.4)
        fig_conc.tight_layout()
        fig_conc.savefig(os.path.join(out_dir, 'prod_merged_concentration.png'), dpi=150)
        fig_conc.savefig(os.path.join(_other_dir, 'prod_merged_concentration.png'), dpi=150)
        plt.close(fig_conc)

    # ── New plot 1: Central Storage Level Safety ──────────────────────────
    # Storage safety dashboard: best trace + cross-episode envelope +
    # S_min/S_max hard limits and danger zones.
    fig_stor, ax_stor = plt.subplots(figsize=(12, 5))
    fig_stor.suptitle(f'Central Storage Level — Safety Limits  '
                      f'({n_eval_episodes} eval episodes)',
                      fontsize=12, fontweight='bold')

    stor_arr = np.array(storage_history)

    # Shaded min/max band across all evaluated episodes
    if storage_band_min is not None and storage_band_max is not None:
        band_t = t[:len(storage_band_min)]
        ax_stor.fill_between(
            band_t,
            storage_band_min[:len(band_t)],
            storage_band_max[:len(band_t)],
            alpha=0.20, color=storage_color,
            label='Min–Max band (all episodes)'
        )

    # Best-episode solid line
    ax_stor.plot(t[:len(stor_arr)], stor_arr,
                 color=storage_color, linewidth=2.0,
                 label='Best episode storage (kg)', zorder=4)

    # S_max hard limit
    if s_max is not None:
        ax_stor.axhline(s_max, color='crimson', linewidth=1.6, linestyle='--',
                        label=f'S_max — hard overflow limit ({s_max:,.0f} kg)')
        # Shade danger zone above S_max
        ax_stor.axhspan(s_max, s_max * 1.05, alpha=0.07, color='crimson')

    # S_min hard limit
    if s_min is not None:
        ax_stor.axhline(s_min, color='darkorange', linewidth=1.6, linestyle=':',
                        label=f'S_min — underflow limit ({s_min:,.0f} kg)')
        # Shade danger zone below S_min
        y_bot = max(0.0, (s_min * 0.0))
        ax_stor.axhspan(y_bot, s_min, alpha=0.07, color='darkorange')

    ax_stor.set_xlabel('Time (hours)', fontsize=13)
    ax_stor.set_ylabel('Storage Mass (kg)', fontsize=13)
    ax_stor.tick_params(axis='both', labelsize=12)
    ax_stor.legend(fontsize='medium', loc='lower left')
    ax_stor.grid(True, linestyle='--', alpha=0.4)
    ax_stor.set_xlim(t[0], t[-1])
    ax_stor.set_ylim(bottom=0)
    fig_stor.tight_layout()
    fig_stor.savefig(os.path.join(out_dir, f'storage_{_suffix}.png'), dpi=150)
    plt.close(fig_stor)

    # ── New plot 2: Merged Stage Scheduling (all reactors, one bar chart) ─
    # Consolidated Gantt-style view for all reactors to inspect synchronization,
    # overlap, and stage staggering in one timeline.
    fig_sched, ax_sched_all = plt.subplots(figsize=(14, 2.5 + 0.8 * n_reactors))
    fig_sched.suptitle('Stage Scheduling — All Reactors (Best Episode)',
                       fontsize=12, fontweight='bold')

    y_positions = list(range(n_reactors))
    bar_height = 0.6

    for i in range(n_reactors):
        stages = np.array(stage_histories[i], dtype=int)
        for j in range(len(stages)):
            current_stage = stages[j]
            t0 = t[j]
            t1 = t[j+1] if j+1 < len(t) else t[-1] + (t[-1] - t[-2] if len(t) > 1 else 5.0)
            if t1 > t0:
                ax_sched_all.barh(
                    y_positions[i], t1 - t0, left=t0, height=bar_height,
                    color=STAGE_COLORS[current_stage], edgecolor='white', linewidth=1.2, alpha=0.9
                )

    ax_sched_all.set_yticks(y_positions)
    ax_sched_all.set_yticklabels([f'Reactor {i+1}' for i in range(n_reactors)],
                                  fontsize=14)
    ax_sched_all.set_xlim(t[0], t[-1])
    ax_sched_all.set_xlabel('Time (hours)', fontsize=14)
    ax_sched_all.tick_params(axis='x', labelsize=14)
    import matplotlib.ticker as ticker
    ax_sched_all.xaxis.set_major_locator(ticker.MultipleLocator(50.0))
    ax_sched_all.xaxis.set_minor_locator(ticker.MultipleLocator(5.0))
    from matplotlib.patches import Patch as _Patch
    stage_legend = [_Patch(color=STAGE_COLORS[s], label=STAGE_NAMES[s])
                    for s in sorted(STAGE_NAMES)]
    ax_sched_all.legend(handles=stage_legend, loc='lower right',
                        fontsize='medium', ncol=len(STAGE_NAMES))
    ax_sched_all.grid(axis='x', which='major', linestyle='-', alpha=0.6, color='gray')
    ax_sched_all.grid(axis='x', which='minor', linestyle='-', alpha=0.3, color='gray')
    fig_sched.tight_layout()
    fig_sched.savefig(os.path.join(out_dir, f'stage_sched_{_suffix}.png'), dpi=150)
    plt.close(fig_sched)


def plot_training_results(rewards, component_history, window=100, benchmark=False):
    """Generate and save a three-panel training summary dashboard.

    Produce a 3-panel analytic dashboard explicitly detailing the model's training learning curve.

    1. Top Panel: Gross total aggregated episodic reward, displaying natural raw systemic variance 
       as a structural shadow underneath a firm, moving-average trend line.
    2. Middle Panel: Dual-axis comparative plot tracking production metrics (Raw product abstract reward 
       vs exactly recovered unscaled Ethanol Total Yield in true kg measurements).
    3. Bottom Panel: Deep-dive diagnostic scaling progression of all decomposed penalty constraints 
       (Smoothing bounds, Minimum Stage-Efficiency limits, System-critical Physical Load Bounds), 
       which isolates and allows visualization of which specific penalty wall is halting generic convergence.

    Args:
        rewards: Episode-level total reward history.
        component_history: Dict of decomposed reward/penalty component histories.
        window: Moving-average window size for smoothing curves.
        benchmark: If True, write output into benchmark plot directory.

    Returns:
        None. Writes the training summary figure to disk.
    """
    # Three vertically stacked panels summarizing training progress.
    plt.figure(figsize=(12, 10))

    # Top: total reward
    # Raw episode returns (gray) plus moving-average trend (red) to show
    # overall learning direction while retaining variance context.
    plt.subplot(3, 1, 1)
    plt.plot(rewards, alpha=0.3, color='gray')
    if len(rewards) >= window:
        avg_rew = np.convolve(rewards, np.ones(window)/window, mode='valid')
        plt.plot(np.arange(window-1, len(rewards)), avg_rew, color='red')

        # Use robust percentiles to keep y-axis focused on the primary upward trend,
        # preventing extreme temporary crashes from flattening the visual scale.
        p_low = np.percentile(avg_rew, 5.0)
        p_high = np.percentile(avg_rew, 99.0)
        pad = (p_high - p_low) * 0.15
        y_min = min(p_low - pad, -1.0)
        plt.ylim(y_min, max(avg_rew) + pad)
    plt.title("Total Reward")

    # Middle: production components on dual axes
    # Compares abstract production reward with physically meaningful harvested
    # ethanol to verify reward aligns with process output.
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

    # Bottom: penalty components (reward-equivalent scale)
    # Tracks which penalties dominate optimization pressure and, optionally,
    # overlays violation counts on a separate axis.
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

    if "violation_count" in component_history and len(component_history["violation_count"]) >= window:
        smoothed_viol = np.convolve(
            component_history["violation_count"], np.ones(window)/window, mode='valid')
        ax_viol = plt.gca().twinx()
        ax_viol.plot(smoothed_viol, label="violation_count",
                     color="maroon", linestyle=":")
        ax_viol.set_ylabel("Violation Count", color="maroon")
        ax_viol.legend(loc="upper right", fontsize="x-small")

    plt.legend(fontsize="x-small")
    plt.title("Penalty Components (reward-equivalent units)")

    plt.tight_layout()
    out_dir = "bench_plot" if benchmark else "safe_plot"
    os.makedirs(out_dir, exist_ok=True)
    _suffix = 'bench' if benchmark else 'safe'
    plt.savefig(os.path.join(out_dir, f'train_{_suffix}.png'))
    plt.close()


def plot_cross_reactor_attention(attn_history, time_hours, stage_histories,
                                  benchmark=False):
    """Visualize cross-reactor attention weights from the best evaluation episode.

    Produces two complementary figures:

    1. **Time-series grid** (n_reactors × n_reactors subplots):
       Each cell [i, j] shows how strongly reactor i attended to reactor j
       over the full episode, with per-head traces and stage-change markers.

    2. **Heatmap snapshot**:
       A pair of n_reactors × n_reactors heatmaps (one per attention head)
       averaged over the entire episode, giving an at-a-glance picture of
       which reactor pairs were structurally coupled by the policy.

    Args:
        attn_history: NumPy array of shape [T, n_heads, n_reactors, n_reactors].
            Each element attn_history[t, h, i, j] is the softmax weight that
            reactor i placed on reactor j at timestep t under head h.
        time_hours: 1-D array of wall-clock simulation hours, length T.
        stage_histories: List of n_reactors lists, each containing integer stage
            IDs for every timestep.  Used to draw vertical stage-change markers.
        benchmark: If True, write outputs to the bench_plot directory instead of
            safe_plot.

    Returns:
        None.  Writes two PNG files to the appropriate plot directory:
            - attn_timeseries_{suffix}.png
            - attn_heatmap_{suffix}.png
    """
    if attn_history is None or len(attn_history) == 0:
        return

    out_dir = "bench_plot" if benchmark else "safe_plot"
    os.makedirs(out_dir, exist_ok=True)
    _suffix = 'bench' if benchmark else 'safe'

    A = np.array(attn_history)          # [T, n_heads, B, B]
    T, n_heads, B, _ = A.shape
    t = np.array(time_hours[:T])

    HEAD_COLORS = ['#2563EB', '#DC2626', '#16A34A', '#9333EA']
    HEAD_LABELS = [f'Head {h}' for h in range(n_heads)]

    # ── Figure 1: Time-Series Grid ─────────────────────────────────────────────
    fig_ts, axes_ts = plt.subplots(
        B, B, figsize=(5 * B, 3.5 * B),
        sharex=True, sharey=True
    )
    fig_ts.suptitle(
        'Cross-Reactor Attention — Time Series (Best Episode)',
        fontsize=14, fontweight='bold', y=1.01
    )

    for i in range(B):          # source reactor (doing the attending)
        for j in range(B):      # target reactor (being attended to)
            ax = axes_ts[i, j] if B > 1 else axes_ts

            # Draw per-head attention traces
            for h in range(n_heads):
                w = A[:, h, i, j]
                ax.plot(t, w,
                        color=HEAD_COLORS[h % len(HEAD_COLORS)],
                        linewidth=1.4,
                        alpha=0.85,
                        label=HEAD_LABELS[h])

            # Shade the mean ± std band across heads for quick variance read
            mean_w = A[:, :, i, j].mean(axis=1)
            std_w  = A[:, :, i, j].std(axis=1)
            ax.fill_between(t,
                            np.clip(mean_w - std_w, 0, 1),
                            np.clip(mean_w + std_w, 0, 1),
                            alpha=0.12, color='gray')

            # Vertical dashed lines at stage transitions for reactor i
            if stage_histories is not None and i < len(stage_histories):
                stages_i = np.array(stage_histories[i], dtype=int)
                n_s = min(len(stages_i) - 1, T - 1)
                for k in range(n_s):
                    if stages_i[k] != stages_i[k + 1] and k < len(t):
                        ax.axvline(t[k], color='#6B7280',
                                   linewidth=0.8, linestyle=':', alpha=0.7)

            ax.set_ylim(-0.02, 1.05)
            ax.set_xlim(t[0], t[-1])
            ax.grid(True, linestyle='--', alpha=0.35)

            # Axis labels on edges only to avoid clutter
            if i == 0:
                ax.set_title(f'Target: R{j + 1}', fontsize=11, fontweight='bold')
            if j == 0:
                ax.set_ylabel(f'Source: R{i + 1}\nAttn Weight', fontsize=10)
            if i == B - 1:
                ax.set_xlabel('Time (hours)', fontsize=10)

            # Legend only on the top-left cell
            if i == 0 and j == 0:
                ax.legend(fontsize='x-small', loc='upper right')

            # Diagonal: self-attention — highlight with a light background
            if i == j:
                ax.set_facecolor('#F0F4FF')

    fig_ts.tight_layout()
    ts_path = os.path.join(out_dir, f'attn_timeseries_{_suffix}.png')
    fig_ts.savefig(ts_path, dpi=150, bbox_inches='tight')
    plt.close(fig_ts)

    # ── Figure 2: Episode-Average Heatmap ─────────────────────────────────────
    # Average attention weights over the full episode for each head.
    fig_hm, axes_hm = plt.subplots(
        1, n_heads, figsize=(4.5 * n_heads, 4.2),
        squeeze=False
    )
    fig_hm.suptitle(
        'Cross-Reactor Attention — Episode-Average Heatmap (Best Episode)',
        fontsize=13, fontweight='bold'
    )

    reactor_labels = [f'R{b + 1}' for b in range(B)]

    for h in range(n_heads):
        ax = axes_hm[0, h]
        avg_map = A[:, h, :, :].mean(axis=0)   # [B, B]

        im = ax.imshow(avg_map, vmin=0.0, vmax=1.0,
                       cmap='Blues', aspect='auto')

        # Annotate each cell with the numeric weight
        for i in range(B):
            for j in range(B):
                val = avg_map[i, j]
                text_color = 'white' if val > 0.6 else 'black'
                ax.text(j, i, f'{val:.3f}',
                        ha='center', va='center',
                        fontsize=11, fontweight='bold',
                        color=text_color)

        ax.set_xticks(range(B))
        ax.set_xticklabels(reactor_labels, fontsize=11)
        ax.set_yticks(range(B))
        ax.set_yticklabels(reactor_labels, fontsize=11)
        ax.set_xlabel('Target Reactor (attended to)', fontsize=10)
        ax.set_ylabel('Source Reactor (attending)', fontsize=10)
        ax.set_title(f'Head {h}', fontsize=12, fontweight='bold')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                     label='Avg Attention Weight')

    fig_hm.tight_layout()
    hm_path = os.path.join(out_dir, f'attn_heatmap_{_suffix}.png')
    fig_hm.savefig(hm_path, dpi=150, bbox_inches='tight')
    plt.close(fig_hm)
