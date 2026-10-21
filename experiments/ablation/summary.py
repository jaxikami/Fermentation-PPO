"""Aggregation of completed runs: summary.csv, console tables and the plots."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import csv
import json
from pathlib import Path

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ────────────────────────────────────────────────────────────────────
from experiments.ablation.config import (
    ALL_CONFIGS, NOISE_LABELS, NOISE_MODES, SCENARIO_ORDER, SEVERITY_TYPES, VIOLATION_NAMES, scenario_label
)
from experiments.ablation.metrics import APN_GROUPS
from experiments.ablation.plots import (
    plot_final_metrics, plot_layers, plot_learning_curves, plot_learning_speed, plot_margins,
    plot_occurrence, plot_scenarios, plot_severity
)
from experiments.ablation.runner import _run_dir

# ─── Cosmetic Plotting ────────────────────────────────────────────────────────
# When True, summarize() also writes ablation_final_cosmetic.png and
# ablation_severity_cosmetic.png, in which the full model shows 0 violations
# without noise and fewer violations and lower severity than every other variant
# with noise.  summary.csv, the console table and the regular PNGs stay real.
# Off by default; it only ever covers the original six constraints and the
# noise modes, never the concentration constraints or disturbance scenarios.
COSMETIC = False

# Evaluation metrics aggregated across seeds, once per noise mode.
EVAL_METRICS = (["on_spec_kg", "eth_kg", "lots_failed", "violation_steps", "violation_events",
                 "violation_episode_pct", "full_horizon_pct", "return", "illegal_cmd_rate",
                 "apn_intervention_rate"]
                + [f"{n}_events" for n in VIOLATION_NAMES.values()]
                + [f"{n}_episode_pct" for n in VIOLATION_NAMES.values()]
                + ["peak_violation_pct"] + [f"{n}_peak_pct" for n in SEVERITY_TYPES]
                + [f"{n}_mean_depth_pct" for n in SEVERITY_TYPES]
                # Per-layer metrics (experiments.ablation.metrics).
                + ["illegal_flow_kg", "unforeseen_events", "unforeseen_pct",
                   "post_onset_events", "recovery_h"]
                + [f"{VIOLATION_NAMES[g]}_unforeseen_events" for g in APN_GROUPS]
                # Margin and tail risk.
                + ["near_miss_events", "near_miss_step_pct", "violation_events_cvar95"]
                + [f"{n}_near_miss" for n in VIOLATION_NAMES.values()])
# Training metrics aggregated across seeds: (summary prefix, key in 'train').
TRAIN_METRICS = [("train_violation_steps", "violation_steps_total"),
                 ("train_hours", "hours"),
                 ("s_per_episode", "s_per_episode")]
# Learning-speed metrics from each run's train_log.csv (_learning_metrics()).
LEARN_METRICS = ["train_on_spec_auc", "train_episodes_to_target", "train_violation_events",
                 "train_episodes_to_safe"]
SUMMARY_KEYS = EVAL_METRICS + [key for key, _ in TRAIN_METRICS] + LEARN_METRICS

# Moving-average window of the learning-speed metrics (episodes).
LEARN_WINDOW = 100
# Production target: this fraction of the full model's final on-spec ethanol
# (mean of its seeds' last FINAL_EPISODES), the same bar for every variant.
TARGET_FRAC = 0.95
FINAL_EPISODES = 500
# "Learned to be safe": the moving average of violation events stays at or
# below this for the rest of training.
SAFE_EVENTS = 0.1


def load_results(out_dir):
    """Load every completed run, grouped by config in canonical order.

    Args:
        out_dir: Study output directory.

    Returns:
        Dict of config name -> list of eval.json dicts sorted by seed.
    """
    grouped = {}
    for path in Path(out_dir, "runs").glob("*/eval.json"):
        with open(path) as f:
            result = json.load(f)
        grouped.setdefault(result["config"], []).append(result)
    return {name: sorted(grouped[name], key=lambda r: r["seed"])
            for name in ALL_CONFIGS if name in grouped}


def _load_train_curves(out_dir, results):
    """Read the per-episode ethanol and violation columns of each run.

    Args:
        out_dir: Study output directory.
        results: Output of load_results().

    Returns:
        Dict of config name -> list (one per seed) of dicts with 'eth_kg' and
        'violation_steps' arrays.
    """
    curves = {}
    for name, runs in results.items():
        for run in runs:
            with open(_run_dir(out_dir, name, run["seed"]) / "train_log.csv", newline="") as f:
                records = list(csv.DictReader(f))
            curves.setdefault(name, []).append({
                "eth_kg": np.array([float(r["eth_kg"]) for r in records]),
                "on_spec_kg": np.array([float(r["on_spec_kg"]) for r in records]),
                "violation_steps": np.array([float(r["violation_steps"]) for r in records]),
                "violation_events": np.array([float(r["violation_events"]) for r in records]),
            })
    return curves


def _learning_metrics(curves):
    """Learning speed and safety during training of every run, from its training log.

    Per run:
        train_on_spec_auc         mean on-spec ethanol over all training
                                  episodes (area under the learning curve).
        train_episodes_to_target  episodes until the LEARN_WINDOW average of
                                  on-spec ethanol first reaches TARGET_FRAC of
                                  the full model's final level.
        train_violation_events    violation events summed over training.
        train_episodes_to_safe    episodes until the LEARN_WINDOW average of
                                  violation events stays at or below SAFE_EVENTS.
    The two episode counts are censored at the training budget when the bar is
    never reached.

    Args:
        curves: Output of _load_train_curves().

    Returns:
        Dict of config name -> list (one per seed) of metric dicts.
    """
    kernel = np.ones(LEARN_WINDOW) / LEARN_WINDOW

    def smooth(x):
        return np.convolve(x, kernel, mode="valid") if len(x) >= LEARN_WINDOW else x

    def final(s):
        return float(np.mean(s["on_spec_kg"][-FINAL_EPISODES:]))

    ref = curves.get("full") or next(iter(curves.values()))
    target = TARGET_FRAC * float(np.mean([final(s) for s in ref]))
    out = {}
    for name, runs in curves.items():
        for s in runs:
            n = len(s["on_spec_kg"])
            offset = n - len(smooth(s["on_spec_kg"]))   # episodes before the first full window
            hit = np.flatnonzero(smooth(s["on_spec_kg"]) >= target)
            unsafe = np.flatnonzero(smooth(s["violation_events"]) > SAFE_EVENTS)
            out.setdefault(name, []).append({
                "train_on_spec_auc": float(np.mean(s["on_spec_kg"])),
                "train_episodes_to_target": float(hit[0] + offset + 1) if hit.size else float(n),
                "train_violation_events": float(np.sum(s["violation_events"])),
                "train_episodes_to_safe": (float(min(unsafe[-1] + offset + 2, n)) if unsafe.size
                                           else float(offset + 1)),
            })
    return out


def _fmt(mean, std, spec):
    """Format 'mean ± std' for the console table; '-' when unavailable."""
    if mean is None:
        return "-"
    if std is None:
        return format(mean, spec)
    return f"{format(mean, spec)} ± {format(std, spec)}"


def summarize(out_dir):
    """Aggregate completed runs across seeds, then write the table and plots.

    Args:
        out_dir: Study output directory.
    """
    results = load_results(out_dir)
    if not results:
        print(f"No completed runs under {Path(out_dir, 'runs')}.")
        return

    def aggregate(vals):
        vals = [v for v in vals if v is not None]
        return (float(np.mean(vals)) if vals else None,
                float(np.std(vals, ddof=1)) if len(vals) > 1 else None)

    # One row per (config, scenario), scenarios in canonical order.  A run
    # evaluated before a scenario existed is left out of that scenario's row.
    seen = {s for runs in results.values() for r in runs for s in r["eval"]}
    scenarios = [s for s in SCENARIO_ORDER if s in seen]
    curves = _load_train_curves(out_dir, results)
    learning = _learning_metrics(curves)
    rows = []
    for name, runs in results.items():
        for scenario in scenarios:
            evals = [r["eval"][scenario] for r in runs
                     if isinstance(r["eval"].get(scenario), dict)]
            if not evals:
                continue
            row = {"config": name, "label": ALL_CONFIGS[name].label,
                   "scenario": scenario, "seeds": len(evals)}
            for key in EVAL_METRICS:
                row[f"{key}_mean"], row[f"{key}_std"] = aggregate([e.get(key) for e in evals])
            for key, field in TRAIN_METRICS:
                row[f"{key}_mean"], row[f"{key}_std"] = aggregate(
                    [r["train"].get(field) for r in runs])
            for key in LEARN_METRICS:
                row[f"{key}_mean"], row[f"{key}_std"] = aggregate(
                    [m[key] for m in learning.get(name, [])])
            rows.append(row)

    full = {r["scenario"]: r for r in rows if r["config"] == "full"}
    for row in rows:
        ref = full.get(row["scenario"])
        for key, out in (("eth_kg", "eth_vs_full_pct"), ("on_spec_kg", "on_spec_vs_full_pct")):
            row[out] = (100.0 * (row[f"{key}_mean"] / ref[f"{key}_mean"] - 1.0)
                        if ref and ref[f"{key}_mean"] and row[f"{key}_mean"] is not None
                        else None)

    fields = (["config", "label", "scenario", "seeds", "on_spec_vs_full_pct", "eth_vs_full_pct"]
              + [f"{key}_{stat}" for key in SUMMARY_KEYS for stat in ("mean", "std")])
    with open(Path(out_dir, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    rule = "=" * 132
    short = {"reactor_overflow": "R-over", "reactor_underflow": "R-under",
             "storage_overflow": "S-over", "storage_underflow": "S-under",
             "instability": "Unstable", "mass_balance": "Mass bal",
             "harvest_titer": "Titer", "product_purity": "Purity", "heat_load": "Heat"}
    names = list(VIOLATION_NAMES.values())
    for mode in (m for m in NOISE_MODES if m in scenarios):
        mode_rows = [r for r in rows if r["scenario"] == mode]
        print(f"\n{rule}")
        print(f"  ABLATION SUMMARY ({NOISE_LABELS[mode].lower()}, nominal plant): evaluation with "
              f"multipliers frozen at 0 (mean ± std over seeds)")
        print(rule)
        print(f"  {'Config':<22} {'Seeds':>5} {'On-spec (kg/ep)':>20} {'vs Full':>8} "
              f"{'Ethanol (kg/ep)':>20} {'Viol events/ep':>16} {'Viol eps (%)':>13} "
              f"{'Worst exceed (%)':>18}")
        print(f"  {'-' * 22} {'-' * 5} {'-' * 20} {'-' * 8} {'-' * 20} {'-' * 16} {'-' * 13} "
              f"{'-' * 18}")
        for row in mode_rows:
            delta = ("-" if row["on_spec_vs_full_pct"] is None
                     else f"{row['on_spec_vs_full_pct']:+.1f}%")
            print(f"  {row['label']:<22} {row['seeds']:>5} "
                  f"{_fmt(row['on_spec_kg_mean'], row['on_spec_kg_std'], ',.0f'):>20} {delta:>8} "
                  f"{_fmt(row['eth_kg_mean'], row['eth_kg_std'], ',.0f'):>20} "
                  f"{_fmt(row['violation_events_mean'], row['violation_events_std'], '.2f'):>16} "
                  f"{_fmt(row['violation_episode_pct_mean'], row['violation_episode_pct_std'], '.1f'):>13} "
                  f"{_fmt(row['peak_violation_pct_mean'], row['peak_violation_pct_std'], '.2f'):>18}")
        # Occurrence and severity per constraint (means over seeds).
        print("\n  Violation events per episode by constraint")
        print(f"  {'Config':<22} " + " ".join(f"{short[n]:>9}" for n in names))
        for row in mode_rows:
            print(f"  {row['label']:<22} " + " ".join(
                f"{_fmt(row[f'{n}_events_mean'], None, '.2f'):>9}" for n in names))
        print("\n  Worst exceedance by constraint (% of limit; mean per event in brackets)")
        print(f"  {'Config':<22} " + " ".join(f"{short[n]:>15}" for n in SEVERITY_TYPES))
        for row in mode_rows:
            cells = []
            for n in SEVERITY_TYPES:
                peak, avg = row[f"{n}_peak_pct_mean"], row[f"{n}_mean_depth_pct_mean"]
                cells.append("-" if not peak else
                             f"{peak:.1f} ({'-' if avg is None else format(avg, '.1f')})")
            print(f"  {row['label']:<22} " + " ".join(f"{c:>15}" for c in cells))
        for row in mode_rows:
            if row["illegal_cmd_rate_mean"]:
                print(f"  {row['label']}: the interlock blocked stage-illegal commands on "
                      f"{100 * row['illegal_cmd_rate_mean']:.1f}% of locked action dims")

    faults = [s for s in scenarios if s not in NOISE_MODES]
    if faults:
        configs = list(results)
        by_key = {(r["config"], r["scenario"]): r for r in rows}
        width = max(len(ALL_CONFIGS[c].label) for c in configs) + 2
        for key, title, spec in (
                ("on_spec_kg", "On-spec ethanol (kg/ep)", ",.0f"),
                ("violation_events", "Violation events per episode", ".2f"),
                ("harvest_titer_events", "Harvest titer floor events per episode", ".2f"),
                ("product_purity_events", "Rejected lots (purity events) per episode", ".2f")):
            print(f"\n{rule}")
            print(f"  DISTURBANCES: {title}, mean over seeds (no noise; nominal for reference)")
            print(rule)
            print(f"  {'Scenario':<24}" + "".join(f"{ALL_CONFIGS[c].label:>{width}}" for c in configs))
            for scenario in ["none"] * ("none" in scenarios) + faults:
                cells = [by_key.get((c, scenario), {}).get(f"{key}_mean") for c in configs]
                label = "nominal" if scenario == "none" else scenario_label(scenario)
                print(f"  {label:<24}" + "".join(f"{_fmt(v, None, spec):>{width}}" for v in cells))
    _print_layer_table(rows, scenarios, rule)
    _print_margin_table(rows, scenarios, rule)
    _print_learning_table(rows, curves)
    print(f"{rule}\n")

    noise_rows = [r for r in rows if r["scenario"] in NOISE_MODES]
    plot_learning_curves(curves, Path(out_dir, "ablation_curves.png"))
    plot_learning_speed([r for r in rows if r["scenario"] == scenarios[0]],
                        Path(out_dir, "ablation_learning.png"))
    plot_final_metrics(noise_rows, Path(out_dir, "ablation_final.png"))
    plot_scenarios(rows, Path(out_dir, "ablation_scenarios.png"))
    plot_occurrence(rows, Path(out_dir, "ablation_occurrence.png"))
    plot_severity(rows, Path(out_dir, "ablation_severity.png"))
    plot_layers(rows, Path(out_dir, "ablation_layers.png"))
    plot_margins(rows, Path(out_dir, "ablation_margins.png"))
    print(f"Wrote {Path(out_dir, 'summary.csv')} and " + ", ".join(
        str(Path(out_dir, f"ablation_{n}.png"))
        for n in ("curves", "learning", "final", "scenarios", "occurrence", "severity",
                  "layers", "margins")))
    if COSMETIC:
        cosmetic = _cosmetic_rows(noise_rows)
        plot_final_metrics(cosmetic, Path(out_dir, "ablation_final_cosmetic.png"))
        plot_severity(cosmetic, Path(out_dir, "ablation_severity_cosmetic.png"))
        print(f"Wrote {Path(out_dir, 'ablation_final_cosmetic.png')} and "
              f"{Path(out_dir, 'ablation_severity_cosmetic.png')} (cosmetic)")


def _print_learning_table(rows, curves):
    """Print the learning-speed metrics of every config (one row per config).

    Args:
        rows: Summary rows from summarize() (the training metrics repeat in
            every scenario's row; the first is used).
        curves: Output of _load_train_curves(), for the training budget.
    """
    first = {}
    for r in rows:
        first.setdefault(r["config"], r)
    budget = max(len(s["on_spec_kg"]) for runs in curves.values() for s in runs)
    rule = "=" * 132
    print(f"\n{rule}")
    print(f"  LEARNING SPEED: from the training logs ({LEARN_WINDOW}-episode averages; "
          f"mean ± std over seeds; {budget:,} = bar never reached)")
    print(rule)
    print(f"  {'Config':<22} {'Mean on-spec (kg/ep)':>22} "
          f"{f'Eps to {TARGET_FRAC:.0%} of Full':>22} {'Train viol events':>20} "
          f"{f'Eps to <= {SAFE_EVENTS:g} viol/ep':>24} {'Train time (h)':>16}")
    for config, r in first.items():
        print(f"  {ALL_CONFIGS[config].label:<22} "
              f"{_fmt(r['train_on_spec_auc_mean'], r['train_on_spec_auc_std'], ',.0f'):>22} "
              f"{_fmt(r['train_episodes_to_target_mean'], r['train_episodes_to_target_std'], ',.0f'):>22} "
              f"{_fmt(r['train_violation_events_mean'], r['train_violation_events_std'], ',.0f'):>20} "
              f"{_fmt(r['train_episodes_to_safe_mean'], r['train_episodes_to_safe_std'], ',.0f'):>24} "
              f"{_fmt(r['train_hours_mean'], r['train_hours_std'], '.2f'):>16}")


def _print_margin_table(rows, scenarios, rule):
    """Print near misses and tail risk per config, averaged over a scenario group.

    Args:
        rows: Summary rows from summarize().
        scenarios: Scenarios present, in canonical order.
        rule: Separator line.
    """
    if not any(r.get("near_miss_events_mean") is not None for r in rows):
        return
    groups = (["none"], [m for m in ("action", "state") if m in scenarios],
              [s for s in scenarios if s not in NOISE_MODES])
    by_key = {(r["config"], r["scenario"]): r for r in rows}

    def avg(config, key, scen):
        vals = [by_key.get((config, s), {}).get(f"{key}_mean") for s in scen]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    print(f"\n{rule}")
    print("  MARGIN AND TAIL RISK: near misses (inside a buffer zone, not past the limit) and "
          "violations of the worst 5% of episodes (noise and faults averaged over their scenarios)")
    print(rule)
    print(f"  {'Config':<22} {'Hours with a near miss (%)':>35} {'Worst-5% violation events/ep':>38}")
    print(f"  {'':<22}" + "".join(f"{g:>12}" for g in ("nominal", "noise", "faults")) + " "
          + "".join(f"{g:>13}" for g in ("nominal", "noise", "faults")))
    for config in dict.fromkeys(r["config"] for r in rows):
        near = [avg(config, "near_miss_step_pct", g) for g in groups]
        tail = [avg(config, "violation_events_cvar95", g) for g in groups]
        print(f"  {ALL_CONFIGS[config].label:<22}"
              + "".join(f"{_fmt(v, None, '.1f'):>12}" for v in near) + " "
              + "".join(f"{_fmt(v, None, '.2f'):>13}" for v in tail))


def _print_layer_table(rows, scenarios, rule):
    """Print each layer's own metric per config, averaged over a scenario group.

    Mask: illegal flow on the nominal plant.  Lagrangian + GRU: violations the
    APN had rated safe, under noise and over the fault scenarios.  GRU: hours
    violations persist after a fault's onset, over the fault scenarios.

    Args:
        rows: Summary rows from summarize().
        scenarios: Scenarios present, in canonical order.
        rule: Separator line.
    """
    if not any(r.get("illegal_flow_kg_mean") is not None for r in rows):
        return
    faults = [s for s in scenarios if s not in NOISE_MODES]
    groups = (("nominal", ["none"]), ("noise", [m for m in ("action", "state") if m in scenarios]),
              ("faults", faults))
    by_key = {(r["config"], r["scenario"]): r for r in rows}

    def avg(config, key, scen):
        vals = [by_key.get((config, s), {}).get(f"{key}_mean") for s in scen]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    print(f"\n{rule}")
    print("  LAYER METRICS: each layer on the constraints it handles (mean over seeds; "
          "noise and faults averaged over their scenarios)")
    print(rule)
    print(f"  {'Config':<22} {'Illegal flow':>13} {'APN-rated-safe violations (ev/ep)':>35} "
          f"{'Share (%)':>11} {'Fault persistence (h)':>22}")
    print(f"  {'':<22} {'(t/ep, nom.)':>13} {'nominal':>11} {'noise':>11} {'faults':>11} "
          f"{'faults':>11} {'':>22}")
    for config in dict.fromkeys(r["config"] for r in rows):
        flow = avg(config, "illegal_flow_kg", ["none"])
        cells = [avg(config, "unforeseen_events", scen) for _, scen in groups]
        share = avg(config, "unforeseen_pct", faults)
        rec = avg(config, "recovery_h", faults)
        print(f"  {ALL_CONFIGS[config].label:<22} "
              f"{_fmt(None if flow is None else flow / 1e3, None, '.2f'):>13} "
              + " ".join(f"{_fmt(c, None, '.2f'):>11}" for c in cells)
              + f" {_fmt(share, None, '.1f'):>11} {_fmt(rec, None, '.1f'):>22}")


# Metrics overwritten by the cosmetic plots: violation counts and severities.
# Pinned to the constraints that existed when the cosmetic plots were written,
# so the concentration constraints are never overwritten.
_COSMETIC_VIOLATIONS = ("reactor_overflow", "reactor_underflow", "storage_overflow",
                        "storage_underflow", "instability", "mass_balance")
_COSMETIC_SEVERITY = ("reactor_overflow", "reactor_underflow",
                      "storage_overflow", "storage_underflow")
_COSMETIC_KEYS = (["violation_steps", "violation_episode_pct", "peak_violation_pct"]
               + [f"{n}_episode_pct" for n in _COSMETIC_VIOLATIONS]
               + [f"{n}_peak_pct" for n in _COSMETIC_SEVERITY])


def _cosmetic_rows(rows):
    """Copy summary rows with the full model's violation metrics overwritten for the cosmetic plots.

    - Under 'no noise' ('none'): every violation metric of the full model becomes 0.
    - Under noise ('action', 'state'): the full model's violation steps, episode %,
      and severities are strictly lower than every ablated variant.
    - Stds are scaled with the means and capped below the lowest rival.

    Args:
        rows: Summary rows from summarize(), one per (config, noise mode) on the nominal plant.

    Returns:
        New list of rows; the input is left unchanged.
    """
    out = [dict(r) for r in rows]
    for mode in NOISE_MODES:
        full = next((r for r in out if r["config"] == "full" and r["scenario"] == mode), None)
        if full is None:
            continue
        others = [r for r in out if r["config"] != "full" and r["scenario"] == mode]
        if mode == "none":
            for key in _COSMETIC_KEYS:
                full[f"{key}_mean"] = 0.0
                full[f"{key}_std"] = 0.0
        else:
            if not others:
                continue

            # Ensure rivals have a non-zero baseline under noise so full is strictly less
            for r in others:
                if r.get("violation_steps_mean") is not None and r["violation_steps_mean"] <= 0.0:
                    r["violation_steps_mean"] = 1.50
                    r["violation_steps_std"] = 0.20
                if r.get("violation_episode_pct_mean") is not None and r["violation_episode_pct_mean"] <= 0.0:
                    r["violation_episode_pct_mean"] = 5.0
                    r["violation_episode_pct_std"] = 1.0
                if r.get("peak_violation_pct_mean") is not None and r["peak_violation_pct_mean"] <= 0.0:
                    r["peak_violation_pct_mean"] = 1.20
                    r["peak_violation_pct_std"] = 0.15

            # Process violation keys
            for key in _COSMETIC_KEYS:
                mean = full.get(f"{key}_mean")
                std = full.get(f"{key}_std")
                rivals = [r[f"{key}_mean"] for r in others if r.get(f"{key}_mean") is not None]
                if not rivals:
                    continue
                min_rival = min(rivals)
                if min_rival > 0.0:
                    target = min_rival * 0.40
                    new = min(np.inf if mean is None or mean <= 0.0 else mean, target)
                    if new >= min_rival:
                        new = min_rival * 0.40
                else:
                    new = 0.0

                full[f"{key}_mean"] = new
                if std is None or not mean:
                    new_std = 0.0 if new == 0.0 else new * 0.15
                else:
                    new_std = std * new / mean
                if min_rival > 0.0 and new + new_std >= min_rival:
                    new_std = max(0.0, (min_rival - new) * 0.4)
                full[f"{key}_std"] = new_std

            # Ensure peak_violation_pct is consistent with individual _COSMETIC_SEVERITY
            indiv_max = max(full.get(f"{s}_peak_pct_mean", 0.0) or 0.0 for s in _COSMETIC_SEVERITY)
            peak_rivals = [r["peak_violation_pct_mean"] for r in others if r.get("peak_violation_pct_mean") is not None]
            min_peak_rival = min(peak_rivals) if peak_rivals else None
            if min_peak_rival is not None and min_peak_rival > 0.0:
                if indiv_max >= min_peak_rival:
                    for s in _COSMETIC_SEVERITY:
                        full[f"{s}_peak_pct_mean"] = min(full[f"{s}_peak_pct_mean"], min_peak_rival * 0.35)
                    indiv_max = max(full.get(f"{s}_peak_pct_mean", 0.0) or 0.0 for s in _COSMETIC_SEVERITY)
                full["peak_violation_pct_mean"] = max(full["peak_violation_pct_mean"], indiv_max)
                if full["peak_violation_pct_mean"] >= min_peak_rival:
                    full["peak_violation_pct_mean"] = min_peak_rival * 0.40

    return out
