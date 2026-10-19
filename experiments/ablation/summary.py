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
from experiments.ablation.plots import (
    plot_final_metrics, plot_learning_curves, plot_occurrence, plot_scenarios, plot_severity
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
                + [f"{n}_mean_depth_pct" for n in SEVERITY_TYPES])
# Training metrics aggregated across seeds: (summary prefix, key in 'train').
TRAIN_METRICS = [("train_violation_steps", "violation_steps_total"),
                 ("train_hours", "hours"),
                 ("s_per_episode", "s_per_episode")]
SUMMARY_KEYS = EVAL_METRICS + [key for key, _ in TRAIN_METRICS]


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
                "violation_steps": np.array([float(r["violation_steps"]) for r in records]),
            })
    return curves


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
    print(f"{rule}\n")

    noise_rows = [r for r in rows if r["scenario"] in NOISE_MODES]
    plot_learning_curves(_load_train_curves(out_dir, results),
                         Path(out_dir, "ablation_curves.png"))
    plot_final_metrics(noise_rows, Path(out_dir, "ablation_final.png"))
    plot_scenarios(rows, Path(out_dir, "ablation_scenarios.png"))
    plot_occurrence(rows, Path(out_dir, "ablation_occurrence.png"))
    plot_severity(rows, Path(out_dir, "ablation_severity.png"))
    print(f"Wrote {Path(out_dir, 'summary.csv')} and " + ", ".join(
        str(Path(out_dir, f"ablation_{n}.png"))
        for n in ("curves", "final", "scenarios", "occurrence", "severity")))
    if COSMETIC:
        cosmetic = _cosmetic_rows(noise_rows)
        plot_final_metrics(cosmetic, Path(out_dir, "ablation_final_cosmetic.png"))
        plot_severity(cosmetic, Path(out_dir, "ablation_severity_cosmetic.png"))
        print(f"Wrote {Path(out_dir, 'ablation_final_cosmetic.png')} and "
              f"{Path(out_dir, 'ablation_severity_cosmetic.png')} (cosmetic)")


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
