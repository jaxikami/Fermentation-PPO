"""Benchmark-vs-Safe constraint violations across evaluation conditions (experiments.compare)."""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm

# ─── Local ────────────────────────────────────────────────────────────────────
from experiments.ablation.config import (NOISE_MODES, VIOLATION_LABELS, VIOLATION_NAMES,
                                         scenario_label)

matplotlib.use('Agg')

# Same colours as the prod_merged*.png comparisons.
AGENT_COLORS = {'Standard PPO': '#D35400', 'Safe PPO': '#1A7A4C'}


def plot_violation_comparison(rows, out_path):
    """Plot both agents' constraint violations in every evaluation condition.

    Top: total violation events per episode, one bar per agent and condition
    (error bars: one std over episodes), then the share of episodes with at
    least one violation.  Below: one heatmap per agent of the
    violation events per episode of each constraint, on a shared colour scale
    so the two agents read against each other.  A white gap separates the
    noise modes on the nominal plant from the disturbance scenarios.

    Args:
        rows: One dict per (agent, scenario) from experiments.compare.evaluate().
        out_path: PNG destination.
    """
    agents = list(dict.fromkeys(r['agent'] for r in rows))
    scenarios = list(dict.fromkeys(r['scenario'] for r in rows))
    by_key = {(r['agent'], r['scenario']): r for r in rows}
    labels = [scenario_label(s) for s in scenarios]
    n_noise = sum(s in NOISE_MODES for s in scenarios)
    names = list(VIOLATION_NAMES.values())
    x = np.arange(len(scenarios))

    fig, axes = plt.subplots(2 + len(agents), 1,
                             figsize=(max(10, 0.85 * len(scenarios) + 3), 7.5 + 3.6 * len(agents)),
                             gridspec_kw={'height_ratios': [1.1, 1.0] + [1.0] * len(agents)})
    fig.suptitle('Constraint violations — Benchmark vs Safe PPO by evaluation condition',
                 fontsize=13, fontweight='bold')

    # ── Totals per condition ──────────────────────────────────────────────
    width = 0.8 / len(agents)

    def bar_panel(ax, key, std_key, ylabel, title):
        for k, agent in enumerate(agents):
            vals = [by_key[(agent, s)][key] for s in scenarios]
            std = [by_key[(agent, s)][std_key] for s in scenarios] if std_key else None
            bars = ax.bar(x + (k - (len(agents) - 1) / 2) * width, vals, width, yerr=std,
                          color=AGENT_COLORS.get(agent), label=agent, capsize=2,
                          error_kw={'linewidth': 0.8})
            if std_key is None:
                ax.bar_label(bars, fmt='%.0f', fontsize=7, padding=1)
        if 0 < n_noise < len(scenarios):
            ax.axvline(n_noise - 0.5, color='grey', linestyle='--', linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=10)
        ax.set_xlim(-0.5, len(scenarios) - 0.5)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, loc='left', fontsize=11)
        ax.legend(fontsize=10, loc='upper left')
        ax.grid(axis='y', linestyle='--', alpha=0.4)
        ax.set_axisbelow(True)

    bar_panel(axes[0], 'violation_events', 'violation_events_std',
              'Violation events per episode', 'All constraints')
    bar_panel(axes[1], 'violation_episode_pct', None,
              'Episodes with a violation (%)', 'Episodes with any violation')
    axes[1].set_ylim(0, 112)

    # ── Per-constraint heatmaps (shared scale) ────────────────────────────
    grids = {agent: np.array([[by_key[(agent, s)][f'{n}_events'] for s in scenarios]
                              for n in names], dtype=float) for agent in agents}
    top = max(float(g.max()) for g in grids.values())
    # A square-root scale keeps rare violations visible next to frequent ones.
    norm = PowerNorm(gamma=0.5, vmin=0.0, vmax=top if top > 0 else 1.0)
    for ax, agent in zip(axes[2:], agents):
        g = grids[agent]
        mesh = ax.pcolormesh(g, cmap='Blues', norm=norm, edgecolors='white', linewidth=1.5)
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                v = g[i, j]
                text = '0' if v == 0 else (f'{v:.0f}' if v >= 10 else
                                           f'{v:.1f}' if v >= 1 else f'{v:.2f}')
                ax.text(j + 0.5, i + 0.5, text, ha='center', va='center', fontsize=7.5,
                        color='white' if norm(v) > 0.6 else 'black')
        if 0 < n_noise < len(scenarios):
            ax.axvline(n_noise, color='white', linewidth=5)
        ax.set_xticks(x + 0.5)
        ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=10)
        ax.set_yticks(np.arange(len(names)) + 0.5)
        ax.set_yticklabels([VIOLATION_LABELS[n] for n in names], fontsize=10)
        ax.invert_yaxis()
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f'{agent} — violation events per episode, by constraint',
                     loc='left', fontsize=11, color=AGENT_COLORS.get(agent, 'black'))
        cbar = fig.colorbar(mesh, ax=ax, fraction=0.025, pad=0.01)
        cbar.outline.set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
