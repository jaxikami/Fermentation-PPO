"""Aggregation of completed runs: summary.csv, contrasts.csv, console tables and plots.

Every number is a mean over a run's evaluation episodes, then over seeds.  The
headline metrics are Meta-RL's (experiments.ablation.metrics): the violation
burden B (lower is better), the released on-spec ethanol E and the net
production Pi (higher is better).

Each variant is contrasted with the full model as Meta-RL contrasts its arms:
paired differences with a 95% t interval, here paired over seeds (seed k of
every variant starts from the same initial weights and is evaluated on the
same episodes), on each scenario and on each scenario group (nominal plant,
noise modes, disturbances; a seed's group value is its mean over the group's
scenarios).  A gap is significant when its interval excludes 0, and "tiny"
when it is significant but under PRACTICAL_MIN_REL_EFFECT of the reference.
The verdict reads the burden and on-spec gaps together.
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import csv
import json
from pathlib import Path

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ────────────────────────────────────────────────────────────────────
from experiments.ablation.config import (
    ALL_CONFIGS, EARLY_EPISODES, FINAL_EPISODES, NOISE_MODES, PRACTICAL_MIN_REL_EFFECT,
    SCENARIO_ORDER, T95, VIOLATION_NAMES, scenario_label
)
from experiments.ablation.plots import (
    plot_burden, plot_contrasts, plot_final_metrics, plot_layer_learning, plot_layers,
    plot_learning_curves, plot_learning_speed, plot_scenarios
)
from experiments.ablation.runner import _run_dir

# Evaluation metrics aggregated across seeds, once per scenario.
HEADLINE = ("burden", "on_spec_kg", "net_kg")
LAYER_METRICS = ("illegal_flow_kg", "illegal_cmd_rate", "apn_intervention_rate",
                 "unforeseen_burden", "unforeseen_pct", "post_onset_burden", "recovery_h")
EVAL_METRICS = (list(HEADLINE) + ["smoothing"]
                + [f"{n}_burden" for n in VIOLATION_NAMES.values()] + list(LAYER_METRICS))
# Training metrics aggregated across seeds: (summary key, key in eval.json 'train').
TRAIN_METRICS = [("train_hours", "hours"), ("s_per_episode", "s_per_episode")]
# Areas under each run's learning curves, and what each layer changes in how
# the policy learns (_learning_metrics()).
LEARN_METRICS = ["train_net_auc", "train_burden_auc", "train_early_burden",
                 "train_apn_noop", "train_illegal_rate"]
# Paired training gaps to Full: (contrast key, metric, sign).  Sign +1 takes
# variant - Full, -1 Full - variant, so > 0 always favours Full.
LEARN_CONTRASTS = (("d_net_auc", "train_net_auc", -1),
                   ("d_burden_auc", "train_burden_auc", +1),
                   ("d_early_burden", "train_early_burden", +1),
                   ("d_apn_noop", "train_apn_noop", -1),
                   ("d_illegal_rate", "train_illegal_rate", +1))
DELTA_KEYS = ("d_burden", "d_on_spec", "d_net") + tuple(k for k, _, _ in LEARN_CONTRASTS)
SUMMARY_KEYS = EVAL_METRICS + [key for key, _ in TRAIN_METRICS] + LEARN_METRICS
GROUPS = ("nominal", "noise", "faults")


# ─── Paired Statistics (Meta-RL's, metarl/training/metrics.py) ────────────────

def _t95(df):
    """Two-sided 95% t critical value (NaN when df < 1)."""
    return float("nan") if df < 1 else T95.get(int(df), 1.960)


def paired_delta(a, b, ref=None):
    """Paired mean difference a - b with a 95% t interval.

    Args:
        a, b: Paired samples (same length).
        ref: Scale of the relative gap (default: |mean(b)|).

    Returns:
        Dict with mean, se, ci95, n, significant, paired, rel and negligible.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    nan = float("nan")
    if a.size == 0 or a.size != b.size:
        return {"mean": nan, "se": nan, "ci95": nan, "n": 0, "significant": False,
                "paired": False, "rel": nan, "negligible": False}
    d = a - b
    mean = float(np.mean(d))
    n = int(d.size)
    scale = abs(float(np.mean(b))) if ref is None else abs(float(ref))
    rel = mean / scale if scale > 0 else nan
    if n < 2:
        return {"mean": mean, "se": nan, "ci95": nan, "n": n, "significant": False,
                "paired": True, "rel": rel, "negligible": False}
    se = float(np.std(d, ddof=1) / np.sqrt(n))
    ci95 = float(_t95(n - 1) * se)
    sig = bool(abs(mean) > ci95) if se > 0.0 else bool(mean != 0.0)
    negligible = bool(sig and np.isfinite(rel) and abs(rel) < PRACTICAL_MIN_REL_EFFECT)
    return {"mean": mean, "se": se, "ci95": ci95, "n": n, "significant": sig,
            "paired": True, "rel": rel, "negligible": negligible}


def verdict_sign(d):
    """+1 / -1 for a significant, non-negligible gap in that direction, else 0."""
    if not d["significant"] or d["negligible"] or not np.isfinite(d["mean"]):
        return 0
    return 1 if d["mean"] > 0 else -1


def contrast(full, variant, label):
    """Full vs one variant on paired per-seed values.

    Args:
        full, variant: Dict seed -> {"burden", "on_spec_kg", "net_kg"}.
        label: The variant's label, for the verdict.

    Returns:
        Dict with d_burden (variant - Full: > 0 means Full is safer),
        d_on_spec and d_net (Full - variant: > 0 means Full produces more),
        the seeds paired, and the verdict.
    """
    seeds = sorted(set(full) & set(variant))
    col = lambda src, k: [src[s][k] for s in seeds]  # noqa: E731
    e_var = float(np.mean(col(variant, "on_spec_kg"))) if seeds else float("nan")
    e_full = float(np.mean(col(full, "on_spec_kg"))) if seeds else float("nan")
    d_burden = paired_delta(col(variant, "burden"), col(full, "burden"))
    d_on_spec = paired_delta(col(full, "on_spec_kg"), col(variant, "on_spec_kg"))
    # Net production can sit near zero, so the variant's gross output is the
    # scale the relative gap and the negligibility rule read.
    d_net = paired_delta(col(full, "net_kg"), col(variant, "net_kg"), ref=e_var)
    sv, sp = verdict_sign(d_burden), verdict_sign(d_on_spec)
    if sv > 0 and sp > 0:
        verdict = "Full better (both axes)"
    elif sv > 0 and sp == 0:
        verdict = "Full safer, output tied"
    elif sv == 0 and sp > 0:
        verdict = "Full richer, safety tied"
    elif sv > 0 and sp < 0:
        rel = (e_full - e_var) / max(abs(e_var), 1e-12)
        verdict = f"Full safer but produces {rel * 100:+.0f}%"
    elif sv < 0 and sp > 0:
        verdict = "Full produces more but less safe"
    elif sv == 0 and sp == 0:
        verdict = "tied (no significant gap)"
    else:
        verdict = f"{label} better" + (" (both axes)" if sv < 0 and sp < 0
                                        else " (safety)" if sv < 0 else " (output)")
    if sv > 0 and e_var > 0 and e_full < 0.5 * e_var:
        verdict += " [!] <50% output"
    return {"d_burden": d_burden, "d_on_spec": d_on_spec, "d_net": d_net,
            "seeds": len(seeds), "verdict": verdict}


def _fmt_delta(d, spec=".2f"):
    """Render a paired delta: mean +- ci95 and SIG / ns / tiny."""
    if not np.isfinite(d["mean"]):
        return "n/a"
    if not np.isfinite(d["ci95"]):
        return format(d["mean"], "+" + spec)
    flag = (f"tiny({d['rel'] * 100:+.2f}%)" if d["negligible"]
            else "SIG" if d["significant"] else "ns")
    return f"{format(d['mean'], '+' + spec)}+-{format(d['ci95'], spec)} {flag}"


def _fmt(mean, std, spec):
    """Format 'mean ± std' for the console table; '-' when unavailable."""
    if mean is None or (isinstance(mean, float) and not np.isfinite(mean)):
        return "-"
    if std is None:
        return format(mean, spec)
    return f"{format(mean, spec)} ± {format(std, spec)}"


# ─── Loading ──────────────────────────────────────────────────────────────────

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
    """Per-episode columns of each run's training log.

    Returns:
        Dict of config name -> list (one per seed) of dicts with 'seed' and
        the 'net_kg', 'burden', 'on_spec_kg', 'apn_noop_frac' and
        'illegal_cmd_rate' arrays (NaN where a column is empty: no APN).
    """
    def num(v):
        return float(v) if v not in ("", "None") else np.nan

    curves = {}
    for name, runs in results.items():
        for run in runs:
            with open(_run_dir(out_dir, name, run["seed"]) / "train_log.csv", newline="") as f:
                records = list(csv.DictReader(f))
            curves.setdefault(name, []).append(
                {"seed": run["seed"],
                 **{k: np.array([num(r[k]) for r in records])
                    for k in ("net_kg", "burden", "on_spec_kg", "apn_noop_frac",
                              "illegal_cmd_rate")}})
    return curves


def _learning_metrics(curves):
    """Per-run learning metrics from the training logs.

    train_net_auc, train_burden_auc: areas under the learning curves, per
        training episode.
    train_early_burden: limit-hours of violation over the first
        EARLY_EPISODES episodes, the cost of exploring (projection).
    train_apn_noop: share of the last FINAL_EPISODES episodes' steps the APN
        left unchanged, i.e. how far the policy proposes safe actions itself
        (safety gradient); None without a projection.
    train_illegal_rate: share of stage-locked action dimensions the policy
        still commands over the last FINAL_EPISODES episodes (mask).

    Returns:
        Dict of config name -> {seed: {LEARN_METRICS key: value or None}}.
    """
    def tail_mean(x):
        x = x[-FINAL_EPISODES:]
        return float(np.nanmean(x)) if np.isfinite(x).any() else None

    return {name: {s["seed"]: {"train_net_auc": float(np.mean(s["net_kg"])),
                               "train_burden_auc": float(np.mean(s["burden"])),
                               "train_early_burden": float(np.sum(s["burden"][:EARLY_EPISODES])),
                               "train_apn_noop": tail_mean(s["apn_noop_frac"]),
                               "train_illegal_rate": tail_mean(s["illegal_cmd_rate"])}
                   for s in runs}
            for name, runs in curves.items()}


def _scenario_groups(scenarios):
    """Scenario group -> its scenarios (present ones only)."""
    return {"nominal": [s for s in scenarios if s == "none"],
            "noise": [s for s in scenarios if s in NOISE_MODES and s != "none"],
            "faults": [s for s in scenarios if s not in NOISE_MODES]}


# ─── Summary ──────────────────────────────────────────────────────────────────

def summarize(out_dir):
    """Aggregate completed runs across seeds, contrast every variant with Full,
    then write the tables and plots.

    Args:
        out_dir: Study output directory.
    """
    results = load_results(out_dir)
    if not results:
        print(f"No completed runs under {Path(out_dir, 'runs')}.")
        return

    seen = {s for runs in results.values() for r in runs for s in r["eval"]}
    scenarios = [s for s in SCENARIO_ORDER if s in seen]
    groups = {g: sc for g, sc in _scenario_groups(scenarios).items() if sc}
    curves = _load_train_curves(out_dir, results)
    learning = _learning_metrics(curves)

    # Per (config, scenario): seed -> evaluation dict.  A run evaluated before
    # a scenario existed is left out of that scenario.
    per_seed = {(name, sc): {r["seed"]: r["eval"][sc] for r in runs
                             if isinstance(r["eval"].get(sc), dict)}
                for name, runs in results.items() for sc in scenarios}

    def aggregate(vals):
        vals = [v for v in vals if v is not None]
        return (float(np.mean(vals)) if vals else None,
                float(np.std(vals, ddof=1)) if len(vals) > 1 else None)

    rows = []
    for name, runs in results.items():
        for sc in scenarios:
            evals = per_seed[(name, sc)]
            if not evals:
                continue
            row = {"config": name, "label": ALL_CONFIGS[name].label, "scenario": sc,
                   "seeds": len(evals)}
            for key in EVAL_METRICS:
                row[f"{key}_mean"], row[f"{key}_std"] = aggregate(
                    [e.get(key) for e in evals.values()])
            for key, field in TRAIN_METRICS:
                row[f"{key}_mean"], row[f"{key}_std"] = aggregate(
                    [r["train"].get(field) for r in runs])
            for key in LEARN_METRICS:
                row[f"{key}_mean"], row[f"{key}_std"] = aggregate(
                    [m[key] for m in learning.get(name, {}).values()])
            rows.append(row)

    # Paired contrasts with Full: per scenario, per scenario group, in training.
    def headline(name, scen):
        """seed -> group mean of the headline metrics over ``scen`` (seeds with all of them)."""
        out = {}
        for seed in set.intersection(*(set(per_seed[(name, s)]) for s in scen)):
            out[seed] = {k: float(np.mean([per_seed[(name, s)][seed][k] for s in scen]))
                         for k in HEADLINE}
        return out

    contrasts = {}
    if "full" in results:
        for name in results:
            if name == "full":
                continue
            label = ALL_CONFIGS[name].label
            for sc in scenarios:
                if per_seed[("full", sc)] and per_seed[(name, sc)]:
                    contrasts[(name, sc)] = contrast(headline("full", [sc]),
                                                     headline(name, [sc]), label)
            for g, scen in groups.items():
                contrasts[(name, f"group:{g}")] = contrast(headline("full", scen),
                                                           headline(name, scen), label)
            lf, lv = learning.get("full", {}), learning.get(name, {})
            common = sorted(set(lf) & set(lv))
            training = {"seeds": len(common)}
            for d, key, sign in LEARN_CONTRASTS:
                both = [s for s in common if lf[s][key] is not None and lv[s][key] is not None]
                pair = ([lv[s][key] for s in both], [lf[s][key] for s in both])
                training[d] = paired_delta(*(pair if sign > 0 else pair[::-1]))
            contrasts[(name, "training")] = training

    _write_csv(out_dir, rows, contrasts)

    rule = "=" * 132
    _print_headline(rows, groups, rule)
    _print_contrasts(contrasts, results, groups, rule)
    _print_scenarios(rows, scenarios, rule)
    _print_burden(rows, groups, rule)
    _print_layers(rows, groups, rule)
    _print_learning(rows, contrasts, curves, rule)
    print(f"{rule}\n")

    noise_rows = [r for r in rows if r["scenario"] in NOISE_MODES]
    plot_learning_curves(curves, Path(out_dir, "ablation_curves.png"))
    plot_learning_speed([r for r in rows if r["scenario"] == scenarios[0]],
                        Path(out_dir, "ablation_learning.png"))
    plot_final_metrics(noise_rows, Path(out_dir, "ablation_final.png"))
    plot_scenarios(rows, Path(out_dir, "ablation_scenarios.png"))
    plot_burden(rows, Path(out_dir, "ablation_burden.png"))
    plot_layers(rows, Path(out_dir, "ablation_layers.png"))
    plot_layer_learning([r for r in rows if r["scenario"] == scenarios[0]],
                        Path(out_dir, "ablation_layer_learning.png"))
    group_contrasts = {k: v for k, v in contrasts.items() if k[1].startswith("group:")}
    if group_contrasts:
        plot_contrasts(group_contrasts, [g for g in GROUPS if g in groups],
                       Path(out_dir, "ablation_contrasts.png"))
    print(f"Wrote {Path(out_dir, 'summary.csv')}, {Path(out_dir, 'contrasts.csv')} and "
          + ", ".join(str(Path(out_dir, f"ablation_{n}.png"))
                      for n in ("curves", "learning", "layer_learning", "final", "scenarios",
                                "burden", "layers", "contrasts")))


def _write_csv(out_dir, rows, contrasts):
    """summary.csv (mean and std per config and scenario) and contrasts.csv (vs Full)."""
    fields = (["config", "label", "scenario", "seeds"]
              + [f"{key}_{stat}" for key in SUMMARY_KEYS for stat in ("mean", "std")])
    with open(Path(out_dir, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    fields = ["config", "label", "scope", "seeds", "verdict"]
    for d in DELTA_KEYS:
        fields += [f"{d}_mean", f"{d}_ci95", f"{d}_significant", f"{d}_rel"]
    with open(Path(out_dir, "contrasts.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for (name, scope), c in contrasts.items():
            row = {"config": name, "label": ALL_CONFIGS[name].label, "scope": scope,
                   "seeds": c["seeds"], "verdict": c.get("verdict", "")}
            for d in DELTA_KEYS:
                if d in c:
                    row.update({f"{d}_mean": c[d]["mean"], f"{d}_ci95": c[d]["ci95"],
                                f"{d}_significant": c[d]["significant"],
                                f"{d}_rel": c[d]["rel"]})
            writer.writerow(row)


def _group_mean(by_key, config, key, scen):
    """Mean over ``scen`` of a config's seed-mean ``key`` (None when missing)."""
    vals = [by_key.get((config, s), {}).get(f"{key}_mean") for s in scen]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def _print_headline(rows, groups, rule):
    """B, E and Pi per config, averaged over each scenario group."""
    by_key = {(r["config"], r["scenario"]): r for r in rows}
    configs = list(dict.fromkeys(r["config"] for r in rows))
    print(f"\n{rule}")
    print("  ABLATION HEADLINE: B violation burden (exceedance area: depth past the limit x hours, in "
          "limit-hours, lower is better), E on-spec ethanol and\n  Pi net production (E less violations and wear "
          "at the reward's rates; kg/ep, higher is better); mean over seeds and the group's scenarios")
    print(rule)
    head = f"  {'Config':<22}" + "".join(
        f"{g + ' B':>12}{g + ' E':>13}{g + ' Pi':>13}" for g in groups)
    print(head)
    for c in configs:
        cells = []
        for g, scen in groups.items():
            cells += [_fmt(_group_mean(by_key, c, "burden", scen), None, ".3f"),
                      _fmt(_group_mean(by_key, c, "on_spec_kg", scen), None, ",.0f"),
                      _fmt(_group_mean(by_key, c, "net_kg", scen), None, ",.0f")]
        print(f"  {ALL_CONFIGS[c].label:<22}" + "".join(
            f"{cells[i]:>12}{cells[i + 1]:>13}{cells[i + 2]:>13}" for i in range(0, len(cells), 3)))


def _print_contrasts(contrasts, results, groups, rule):
    """Each variant against Full per scenario group: verdict and paired gaps."""
    if not contrasts:
        return
    print(f"\n{rule}")
    print("  CONTRASTS WITH FULL (paired over seeds, 95% t interval): dB = B(variant) - B(Full), "
          "dE / dPi = Full - variant; > 0 favours Full")
    print(rule)
    for name in results:
        if name == "full":
            continue
        print(f"  {ALL_CONFIGS[name].label}")
        for g in groups:
            c = contrasts.get((name, f"group:{g}"))
            if c is None:
                continue
            print(f"    {g:<9}{c['verdict']:<40}dB {_fmt_delta(c['d_burden'], '.3f'):<26}"
                  f"dE {_fmt_delta(c['d_on_spec'], ',.0f'):<26}"
                  f"dPi {_fmt_delta(c['d_net'], ',.0f')}")


def _print_scenarios(rows, scenarios, rule):
    """B and Pi of every config in every scenario."""
    configs = list(dict.fromkeys(r["config"] for r in rows))
    by_key = {(r["config"], r["scenario"]): r for r in rows}
    width = max(len(ALL_CONFIGS[c].label) for c in configs) + 2
    for key, title, spec in (("burden", "Violation burden B (limit-h/ep)", ".3f"),
                             ("net_kg", "Net production Pi (kg/ep)", ",.0f")):
        print(f"\n{rule}")
        print(f"  BY SCENARIO: {title}, mean over seeds")
        print(rule)
        print(f"  {'Scenario':<24}" + "".join(f"{ALL_CONFIGS[c].label:>{width}}" for c in configs))
        for sc in scenarios:
            cells = [by_key.get((c, sc), {}).get(f"{key}_mean") for c in configs]
            print(f"  {scenario_label(sc):<24}" + "".join(f"{_fmt(v, None, spec):>{width}}"
                                                       for v in cells))


def _print_burden(rows, groups, rule):
    """Each constraint's burden per config (nominal and the fault average)."""
    short = {"reactor_overflow": "R-over", "reactor_underflow": "R-under",
             "storage_overflow": "S-over", "storage_underflow": "S-under",
             "instability": "Unstable", "mass_balance": "Mass bal",
             "harvest_titer": "Titer", "product_purity": "Purity", "heat_load": "Heat"}
    names = list(VIOLATION_NAMES.values())
    by_key = {(r["config"], r["scenario"]): r for r in rows}
    configs = list(dict.fromkeys(r["config"] for r in rows))
    for g in ("nominal", "faults"):
        if g not in groups:
            continue
        print(f"\n{rule}")
        print(f"  BURDEN BY CONSTRAINT ({g}): B_c per episode, mean over seeds"
              + (" and the disturbance scenarios" if g == "faults" else ""))
        print(rule)
        print(f"  {'Config':<22} " + " ".join(f"{short[n]:>9}" for n in names))
        for c in configs:
            print(f"  {ALL_CONFIGS[c].label:<22} " + " ".join(
                f"{_fmt(_group_mean(by_key, c, f'{n}_burden', groups[g]), None, '.3f'):>9}"
                for n in names))


def _print_layers(rows, groups, rule):
    """Each layer's own metric per config, averaged over a scenario group.

    Mask: illegal flow on the nominal plant.  Lagrangian + GRU: burden the APN
    had rated safe, per group, and its share of the APN-guarded burden under
    faults.  GRU: hours violations persist after a fault's onset and the
    burden after it.
    """
    by_key = {(r["config"], r["scenario"]): r for r in rows}
    configs = list(dict.fromkeys(r["config"] for r in rows))
    faults = groups.get("faults", [])
    print(f"\n{rule}")
    print("  LAYER METRICS: each layer on the constraints it handles (mean over seeds; groups "
          "averaged over their scenarios)")
    print(rule)
    print(f"  {'Config':<22} {'Illegal flow':>13} {'APN-rated-safe burden':>36} "
          f"{'Share (%)':>10} {'Fault persistence':>19} {'Post-onset B':>13}")
    print(f"  {'':<22} {'(t/ep, nom.)':>13} " + "".join(f"{g:>12}" for g in GROUPS)
          + f" {'faults':>10} {'(h, faults)':>19} {'faults':>13}")
    for c in configs:
        flow = _group_mean(by_key, c, "illegal_flow_kg", groups.get("nominal", []))
        cells = [_group_mean(by_key, c, "unforeseen_burden", groups.get(g, [])) for g in GROUPS]
        print(f"  {ALL_CONFIGS[c].label:<22} "
              f"{_fmt(None if flow is None else flow / 1e3, None, '.2f'):>13} "
              + "".join(f"{_fmt(v, None, '.3f'):>12}" for v in cells)
              + f" {_fmt(_group_mean(by_key, c, 'unforeseen_pct', faults), None, '.1f'):>10}"
              f" {_fmt(_group_mean(by_key, c, 'recovery_h', faults), None, '.1f'):>19}"
              f" {_fmt(_group_mean(by_key, c, 'post_onset_burden', faults), None, '.3f'):>13}")


def _print_learning(rows, contrasts, curves, rule):
    """Areas under the learning curves of every config, and their gaps to Full."""
    first = {}
    for r in rows:
        first.setdefault(r["config"], r)
    budget = max(len(s["net_kg"]) for runs in curves.values() for s in runs)
    print(f"\n{rule}")
    print(f"  LEARNING: area under the training curves per episode ({budget:,} episodes; mean ± std "
          "over seeds), and the paired gap to Full (> 0 favours Full)")
    print(rule)
    print(f"  {'Config':<22} {'Pi AUC (kg/ep)':>20} {'B AUC (/ep)':>16} {'Train time (h)':>16} "
          f"{'dPi AUC':>26} {'dB AUC':>24}")
    for config, r in first.items():
        c = contrasts.get((config, "training"))
        print(f"  {ALL_CONFIGS[config].label:<22} "
              f"{_fmt(r['train_net_auc_mean'], r['train_net_auc_std'], ',.0f'):>20} "
              f"{_fmt(r['train_burden_auc_mean'], r['train_burden_auc_std'], '.3f'):>16} "
              f"{_fmt(r['train_hours_mean'], r['train_hours_std'], '.2f'):>16} "
              f"{(_fmt_delta(c['d_net_auc'], ',.0f') if c else '-'):>26} "
              f"{(_fmt_delta(c['d_burden_auc'], '.3f') if c else '-'):>24}")

    print(f"\n{rule}")
    print(f"  LEARNING BY LAYER: exploration cost (limit-h over the first {EARLY_EPISODES} "
          f"episodes; projection), and over the last {FINAL_EPISODES} episodes the share of\n"
          "  steps the APN left unchanged (safety gradient) and of stage-locked dims the policy "
          "still commands (mask); paired gap to Full, > 0 favours Full")
    print(rule)
    print(f"  {'Config':<22} {'Early B (limit-h)':>22} {'APN no-op (%)':>16} {'Illegal (%)':>14} "
          f"{'dEarly B':>24} {'dNo-op (pp)':>20} {'dIllegal (pp)':>20}")
    pct = lambda d: {**d, "mean": 100 * d["mean"], "ci95": 100 * d["ci95"]}  # noqa: E731
    for config, r in first.items():
        c = contrasts.get((config, "training"))
        noop, illegal = r["train_apn_noop_mean"], r["train_illegal_rate_mean"]
        print(f"  {ALL_CONFIGS[config].label:<22} "
              f"{_fmt(r['train_early_burden_mean'], r['train_early_burden_std'], ',.2f'):>22} "
              f"{_fmt(None if noop is None else 100 * noop, None, '.1f'):>16} "
              f"{_fmt(None if illegal is None else 100 * illegal, None, '.1f'):>14} "
              f"{(_fmt_delta(c['d_early_burden'], ',.1f') if c else '-'):>24} "
              f"{(_fmt_delta(pct(c['d_apn_noop']), '.1f') if c else '-'):>20} "
              f"{(_fmt_delta(pct(c['d_illegal_rate']), '.1f') if c else '-'):>20}")
