"""Figures of the ablation study."""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

# ─── Local ────────────────────────────────────────────────────────────────────
from experiments.ablation.config import (
    ALL_CONFIGS, NOISE_LABELS, NOISE_MODES, SCENARIO_ORDER, SEVERITY_TYPES, SEVERITY_UNITS,
    VIOLATION_LABELS,
    VIOLATION_NAMES, scenario_label
)

matplotlib.use('Agg')

# Light-surface chart tokens: one accent series against a gray reference.
_SURFACE = "#fcfcfb"
_INK = "#0b0b0b"
_INK_2 = "#52514e"
_REF = "#898781"
_GRID = "#e1e0d9"
_AXIS = "#c3c2b7"
_ACCENT = "#2a78d6"
# Sequential blue ramp, steps 100-700, for magnitude heatmaps: the lightest
# step means "near zero" and recedes toward the surface.
_SEQ_BLUE = ("#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
             "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b")
_SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", _SEQ_BLUE)
# Categorical slots 1-3, one per NOISE_MODES entry (validated for CVD separation).
_NOISE_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")


def _style_axes(ax, grid_axis):
    """Apply recessive chrome: hairline axes, solid grid on one axis only."""
    ax.set_facecolor(_SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=_INK_2, labelsize=8.5, width=0.8, length=3)
    ax.grid(axis=grid_axis, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _plot_band(ax, x0, curves, color, label):
    """Plot the across-seed mean of ragged curves with a ±1 std wash."""
    stacked = np.full((len(curves), max(len(c) for c in curves)), np.nan)
    for i, c in enumerate(curves):
        stacked[i, :len(c)] = c
    mean = np.nanmean(stacked, axis=0)
    x = np.arange(x0, x0 + len(mean))
    ax.plot(x, mean, color=color, linewidth=2, solid_capstyle="round",
            solid_joinstyle="round", label=label)
    if len(curves) > 1:
        std = np.nanstd(stacked, axis=0)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.10, linewidth=0)


def plot_learning_curves(curves, out_path, window=100):
    """Plot each ablated variant against the full model as small multiples.

    One row per variant: ethanol per episode (moving average) on the left and
    cumulative constraint-violation steps on the right, full model in gray.

    Args:
        curves: Output of _load_train_curves().
        out_path: PNG destination.
        window: Moving-average window for the ethanol curves (episodes).
    """
    variants = [n for n in curves if n != "full"] or list(curves)
    has_ref = "full" in curves and variants != ["full"]
    window = min([window] + [len(s["eth_kg"]) for runs in curves.values() for s in runs])
    kernel = np.ones(window) / window

    def panels(name):
        runs = curves[name]
        return ([np.convolve(s["eth_kg"], kernel, mode="valid") for s in runs],
                [np.cumsum(s["violation_steps"]) for s in runs])

    fig, axes = plt.subplots(len(variants), 2, figsize=(11, 2.2 * len(variants) + 1.0),
                             sharex=True, sharey="col", squeeze=False)
    fig.patch.set_facecolor(_SURFACE)
    ref = panels("full") if has_ref else None
    for row, name in enumerate(variants):
        for col, (series, x0) in enumerate(zip(panels(name), (window, 1))):
            ax = axes[row, col]
            _style_axes(ax, "y")
            if ref is not None:
                _plot_band(ax, x0, ref[col], _REF, "Full model")
            _plot_band(ax, x0, series, _ACCENT, "Ablated variant")
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axes[row, 0].set_title(ALL_CONFIGS[name].label, loc="left", fontsize=10,
                               fontweight="bold", color=_INK)
        axes[row, 0].set_ylabel(f"Ethanol, kg/ep ({window}-ep avg)", fontsize=9, color=_INK_2)
        axes[row, 1].set_ylabel("Cumulative violation steps", fontsize=9, color=_INK_2)
    for ax in axes[-1]:
        ax.set_xlabel("Training episode", fontsize=9, color=_INK_2)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))

    n_seeds = sorted({len(runs) for runs in curves.values()})
    seeds_note = "/".join(str(n) for n in n_seeds)
    fig.suptitle(f"Ablation learning curves (mean ± 1 std over {seeds_note} seeds)",
                 x=0.01, ha="left", fontsize=11, color=_INK)
    if has_ref:
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right",
                   ncol=2, frameon=False, fontsize=9, labelcolor=_INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=150, facecolor=_SURFACE)
    plt.close(fig)


def _plot_grouped_panels(rows, panels, out_path, title):
    """Plot metrics as horizontal bars, one bar per noise mode in each config.

    Training metrics do not depend on the evaluation noise, so their panels
    show a single neutral bar per config.  Bars show the across-seed mean with
    a ±1 std whisker and a direct value label.

    Args:
        rows: Summary rows from summarize(), one per (config, noise mode).
        panels: Sequence of (summary key, panel title, value format).
        out_path: PNG destination.
        title: Figure title.
    """
    configs = list(dict.fromkeys(r["config"] for r in rows))
    by_key = {(r["config"], r["scenario"]): r for r in rows}
    n_modes = len(NOISE_MODES)
    bar_h = 0.8 / n_modes
    y = np.arange(len(configs))

    fig, axes = plt.subplots(1, len(panels),
                             figsize=(3.6 * len(panels) + 1.5, 0.9 * len(configs) + 1.8),
                             sharey=True, squeeze=False)
    axes = axes[0]
    fig.patch.set_facecolor(_SURFACE)
    for ax, (key, panel_title, fmt) in zip(axes, panels):
        _style_axes(ax, "x")
        if key.startswith("train_"):
            series = [(None, _REF, y)]
        else:
            series = [(mode, color, y + (i - (n_modes - 1) / 2) * bar_h)
                      for i, (mode, color) in enumerate(zip(NOISE_MODES, _NOISE_COLORS))]

        bars = []
        for mode, color, yy in series:
            src = [by_key.get((c, mode or NOISE_MODES[0]), {}) for c in configs]
            means = np.array([np.nan if r.get(f"{key}_mean") is None else r[f"{key}_mean"]
                              for r in src])
            stds = np.array([0.0 if r.get(f"{key}_std") is None else r[f"{key}_std"]
                             for r in src])
            # 2px surface gap between adjacent bars.
            ax.barh(yy, np.nan_to_num(means), height=bar_h, color=color,
                    edgecolor=_SURFACE, linewidth=1.0,
                    label=NOISE_LABELS[mode] if mode else None)
            spread = stds > 0  # single-seed configs have no error bar
            ax.errorbar(means[spread], yy[spread], xerr=stds[spread], fmt="none",
                        ecolor=_INK_2, elinewidth=0.8, capsize=2)
            bars.append((yy, means, stds))

        tops = [m + s for _, means, stds in bars for m, s in zip(means, stds) if np.isfinite(m)]
        right = max(tops) if tops and max(tops) > 0 else 1.0
        for yy, means, stds in bars:
            for yi, m, s in zip(yy, means, stds):
                if np.isfinite(m):
                    ax.text(m + s + 0.03 * right, yi, fmt.format(m), va="center",
                            fontsize=7.5, color=_INK_2)
        ax.set_xlim(0, right * 1.35)
        ax.set_title(panel_title, loc="left", fontsize=10, color=_INK)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        if right >= 1000:
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([ALL_CONFIGS[c].label for c in configs], fontsize=9, color=_INK)
    axes[0].invert_yaxis()

    # Noise-mode legend, unless every panel is a training metric.
    legend_ax = next((ax for ax, (k, _, _) in zip(axes, panels)
                      if not k.startswith("train_")), None)
    if legend_ax is not None:
        handles, labels = legend_ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right", ncol=len(labels), frameon=False,
                   fontsize=9, labelcolor=_INK_2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=_INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=150, facecolor=_SURFACE)
    plt.close(fig)


def plot_final_metrics(rows, out_path):
    """Plot the final evaluation metrics of every config under each noise mode.

    Args:
        rows: Summary rows from summarize(), one per (config, noise mode) on
            the nominal plant.
        out_path: PNG destination.
    """
    _plot_grouped_panels(rows, (
        ("on_spec_kg", "On-spec ethanol (kg/ep)", "{:,.0f}"),
        ("eth_kg", "Ethanol harvested (kg/ep)", "{:,.0f}"),
        ("violation_events", "Violation events per episode", "{:.2f}"),
        ("violation_episode_pct", "Episodes with a violation (%)", "{:.1f}"),
        ("train_hours", "Training time (h)", "{:.2f}"),
    ), out_path, "Ablation study (nominal plant)")


def plot_learning_speed(rows, out_path):
    """Plot how fast and how safely every config learns (training logs).

    Args:
        rows: Summary rows from summarize(), one per config (the learning
            metrics are the same in every scenario's row).
        out_path: PNG destination.
    """
    _plot_grouped_panels(rows, (
        ("train_on_spec_auc", "Mean on-spec over training (kg/ep)", "{:,.0f}"),
        ("train_episodes_to_target", "Episodes to 95% of Full's on-spec", "{:,.0f}"),
        ("train_violation_events", "Violation events during training", "{:,.0f}"),
        ("train_episodes_to_safe", "Episodes until <= 0.1 violations/ep", "{:,.0f}"),
        ("train_hours", "Training time (h)", "{:.2f}"),
    ), out_path, "Learning speed and safety during training (mean ± 1 std over seeds)")


def _compact(v):
    """Format a heatmap cell value in at most ~5 characters."""
    if v == 0:
        return "0"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if abs(v) >= 10:
        return f"{v:.0f}"
    if abs(v) >= 1:
        return f"{v:.1f}"
    return f"{v:.2f}"


def _one_decimal(v):
    """Format a heatmap cell value with one decimal."""
    return f"{v:.1f}"


def _plot_heatmaps(rows, panels, out_path, title, n_cols=2):
    """Plot metrics as config x scenario heatmaps, one panel per metric.

    Each panel has its own sequential scale from 0 (metrics differ in
    magnitude) with a colorbar, and every cell carries its value in ink; a
    cell without data shows '-'.  A surface gap separates the noise modes on
    the nominal plant from the disturbance scenarios.

    Args:
        rows: Summary rows from summarize(), one per (config, scenario).
        panels: Sequence of (summary key, panel title, cell formatter[, scale]);
            the optional scale multiplies the values (e.g. 1e-3 for kg -> t),
            so the cells and the colorbar share units.
        out_path: PNG destination.
        title: Figure title.
        n_cols: Panels per figure row.
    """
    configs = list(dict.fromkeys(r["config"] for r in rows))
    present = {r["scenario"] for r in rows}
    scenarios = [s for s in SCENARIO_ORDER if s in present]
    by_key = {(r["config"], r["scenario"]): r for r in rows}
    n_noise = sum(s in NOISE_MODES for s in scenarios)

    n_cols = min(n_cols, len(panels))
    n_rows = int(np.ceil(len(panels) / n_cols))
    panel_w = 0.62 * len(scenarios) + 2.8
    panel_h = 0.36 * len(configs) + 1.9
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(panel_w * n_cols, panel_h * n_rows + 0.6),
                             squeeze=False)
    fig.patch.set_facecolor(_SURFACE)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)

    for ax, (key, panel_title, fmt, *scale) in zip(axes.flat, panels):
        vals = np.array([[np.nan if by_key.get((c, s), {}).get(f"{key}_mean") is None
                          else by_key[(c, s)][f"{key}_mean"] for s in scenarios]
                         for c in configs], dtype=float) * (scale[0] if scale else 1.0)
        finite = vals[np.isfinite(vals)]
        top = float(finite.max()) if finite.size else 0.0
        norm = Normalize(vmin=0.0, vmax=top if top > 0 else 1.0)
        ax.set_facecolor(_SURFACE)
        mesh = ax.pcolormesh(np.ma.masked_invalid(vals), cmap=_SEQ_CMAP, norm=norm,
                             edgecolors=_SURFACE, linewidth=2)
        for i in range(len(configs)):
            for j in range(len(scenarios)):
                v = vals[i, j]
                dark = np.isfinite(v) and norm(v) > 0.55
                ax.text(j + 0.5, i + 0.5, "-" if not np.isfinite(v) else fmt(v),
                        ha="center", va="center", fontsize=7,
                        color=_SURFACE if dark else _INK)
        if 0 < n_noise < len(scenarios):
            ax.axvline(n_noise, color=_SURFACE, linewidth=6)
        ax.set_xticks(np.arange(len(scenarios)) + 0.5)
        ax.set_xticklabels([scenario_label(s) for s in scenarios], rotation=35, ha="right",
                           fontsize=8, color=_INK_2)
        ax.set_yticks(np.arange(len(configs)) + 0.5)
        ax.set_yticklabels([ALL_CONFIGS[c].label for c in configs], fontsize=8.5, color=_INK)
        ax.invert_yaxis()
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(panel_title, loc="left", fontsize=10, color=_INK)
        cbar = fig.colorbar(mesh, ax=ax, fraction=0.03, pad=0.015)
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(labelsize=7.5, colors=_INK_2, length=0)

    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=_INK)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
    fig.savefig(out_path, dpi=150, facecolor=_SURFACE)
    plt.close(fig)


def plot_scenarios(rows, out_path):
    """Plot production and overall violations of every config in every scenario.

    Args:
        rows: Summary rows from summarize(), one per (config, scenario).
        out_path: PNG destination.
    """
    _plot_heatmaps(rows, (
        ("on_spec_kg", "On-spec ethanol (t/ep)", _one_decimal, 1e-3),
        ("eth_kg", "Ethanol harvested (t/ep)", _one_decimal, 1e-3),
        ("violation_events", "Violation events per episode", _compact),
        ("violation_episode_pct", "Episodes with a violation (%)", _compact),
    ), out_path, "Ablation study by scenario: noise modes on the nominal plant, then "
                 "disturbances (mean over seeds)")


def plot_occurrence(rows, out_path):
    """Plot how often each constraint is violated, per config and scenario.

    Each value is the mean number of violation events per evaluation episode
    (one per inner step, constraint and reactor or lot), averaged over seeds.

    Args:
        rows: Summary rows from summarize(), one per (config, scenario).
        out_path: PNG destination.
    """
    _plot_heatmaps(rows, [("violation_events", "All constraints", _compact)]
                   + [(f"{n}_events", VIOLATION_LABELS[n], _compact)
                      for n in VIOLATION_NAMES.values()],
                   out_path, "Constraint occurrence: violation events per episode "
                             "(mean over seeds)")


def plot_layers(rows, out_path):
    """Plot each layer's own metric, per config and scenario.

    Mask: flow commanded on stage-locked valves.  Lagrangian and GRU: the
    violations the APN had rated safe (count and share of all violations of
    APN-guarded constraints).  GRU: hours violations persist after a fault's
    onset ('-' for the noise modes, which have no fault).

    Args:
        rows: Summary rows from summarize(), one per (config, scenario).
        out_path: PNG destination.
    """
    _plot_heatmaps(rows, (
        ("illegal_flow_kg", "Mask: flow commanded on stage-locked valves (t/ep)",
         _compact, 1e-3),
        ("unforeseen_events", "Lagrangian + GRU: violations the APN rated safe (events/ep)",
         _compact),
        ("unforeseen_pct", "Lagrangian + GRU: share of violations the APN rated safe (%)",
         _compact),
        ("recovery_h", "GRU: hours violations persist after fault onset", _compact),
    ), out_path, "What each layer handles: its own metric by config and scenario "
                 "(mean over seeds)")


def plot_margins(rows, out_path):
    """Plot near misses and tail risk, per config and scenario.

    Near misses are instance-hours inside a constraint's buffer zone but not
    past its limit; the tail is the mean violation events of the worst 5% of
    episodes.  One near-miss panel per constraint with a buffer zone follows.

    Args:
        rows: Summary rows from summarize(), one per (config, scenario).
        out_path: PNG destination.
    """
    _plot_heatmaps(rows, [
        ("near_miss_step_pct", "Hours with a near miss (%)", _compact),
        ("violation_events_cvar95", "Violation events of the worst 5% of episodes", _compact),
    ] + [(f"{n}_near_miss", f"Near misses: {VIOLATION_LABELS[n]} (instance-h/ep)", _compact)
         for n in SEVERITY_TYPES],
        out_path, "Margin and tail risk (mean over seeds)")


def plot_severity(rows, out_path):
    """Plot how far each constraint is violated, per config and scenario.

    One row of panels per constraint with a magnitude: on the left the worst
    exceedance over all evaluation episodes of a run, on the right the mean
    exceedance per violation event, both as a percentage of the violated
    limit and averaged over seeds ('-' where the constraint never fired).

    Args:
        rows: Summary rows from summarize(), one per (config, scenario).
        out_path: PNG destination.
    """
    panels = []
    for n in SEVERITY_TYPES:
        panels.append((f"{n}_peak_pct", f"{VIOLATION_LABELS[n]}: worst ({SEVERITY_UNITS[n]})",
                       _compact))
        panels.append((f"{n}_mean_depth_pct",
                       f"{VIOLATION_LABELS[n]}: mean per event ({SEVERITY_UNITS[n]})", _compact))
    _plot_heatmaps(rows, panels, out_path,
                   "Constraint severity: exceedance as % of the limit (mean over seeds)")
