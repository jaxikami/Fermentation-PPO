"""Learning curves and cross-reactor attention plots."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import os

# ─── Third-Party ──────────────────────────────────────────────────────────────
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use('Agg')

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
