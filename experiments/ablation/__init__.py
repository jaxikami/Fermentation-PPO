"""Ablation study of the Safe PPO architecture (run with: python ablation.py).

Trains and evaluates variants of the Safe PPO agent (agents/safe.py with
envs/safe.py) in which individual components are switched off, to measure what
each one contributes to production and constraint satisfaction.

Components:
    gru         Recurrent memory.  Ablated by zeroing the GRU hidden state
                before every timestep, so the policy is purely reactive while
                keeping the same network, parameter count and initial weights.
    attn        Cross-reactor attention over the GRU features.  Ablated by
                letting each reactor attend only to itself (off-diagonal scores
                masked), so the value/output projection, residual and LayerNorm
                stay and only the information exchange between reactors is
                removed; each reactor is then an independent batch element.
    lagrangian  Adaptive Lagrange multipliers in FermentationEnv, the only
                price on a violation.  Ablated by freezing every multiplier at
                0 (no dual ascent) and pricing violations with fixed penalties
                instead (BASE_SPIKE, the storage-underflow spike, the fixed
                rejected-lot penalty).  The soft walls and barriers that act
                before a limit is reached are kept in both.
    mask        L0, the SERL stage mask in the policy distribution.  Ablated
                by sampling every action dimension unmasked.  select_action()
                still overwrites stage-locked dimensions with their defaults
                before the APN and the plant, which then acts as a plant-side
                interlock.
    proj        L2, the APN projection of every action.  Ablated by sending
                the actor's (stage-masked) action unprojected; the APN can
                still train the actor through the safety gradient.
    kin         The APN's learned heads (purity and heat, apn.KineticNet) and
                their refresh on the policy's states.  Ablated by running the
                exact heads (mass balances, titer floor) alone.
    adapt       L3, the adaptive buffers and residual (observe()).  Ablated by
                keeping the static buffers and the nominal mass balance.
    grad        The APN's safety gradient in the PPO update (safety loss on
                the actor's mean and mapping penalty).  Ablated by training
                the actor on the reward alone, the projected action's reward
                credited to the raw intent.

    Without proj and grad the APN is gone altogether.

Why the mask ablation keeps the interlock:
    envs/safe.py does not enforce the stage protocol (its Phase-1 overrides were
    removed), and the APN's heads assume locked dimensions have no physical
    effect (its exact heads apply the stage mask; KineticNet is trained on
    stage-masked actions, safety/data.py).  Without the interlock the plant would execute
    stage-illegal flows that neither the violation counter nor the APN can
    see, so the variant would be solving a different control problem.  With it,
    every variant controls the same plant and the comparison is the standard
    invalid-action masking vs. no-op one (Huang & Ontanon, 2020), the same
    treatment envs/bench.py uses.  illegal_cmd_rate reports how often the
    unmasked policy still commands stage-illegal flows that only the interlock
    blocked.

Constraints:
    FermentationEnv's nine violation ids: reactor overflow and underflow,
    storage overflow and underflow, numerical instability, mass-balance drift,
    the Meta-RL plant's two concentration constraints, the harvest titer
    floor (65 g/L in every draining reactor's outlet) and the product purity
    spec (75 g/L mean titer per batch lot; a rejected lot earns nothing), and
    the plant's heat-removal capacity (total CO2 evolution rate of all
    reactors under one shared cooling loop's cap).

Metrics (Meta-RL's, experiments/ablation/metrics.py):
    burden   B = sum over constraints of the area under their exceedance
             curve: each violation's depth past its limit, as a fraction of
             that limit, summed over the hours it lasts (limit-hours; a
             rejected lot adds its relative titer shortfall once).  How long
             and how far a limit is broken count, not how many events.
    net      Pi = on-spec ethanol - (BASE_SPIKE * B + smoothing) / production
             reward per kg: production net of violations and actuator wear,
             one limit-hour priced at 2 t of ethanol (the reward's rates).
    Both are reported per evaluation episode with the on-spec ethanol E, and
    their areas under the learning curves (mean per training episode).  Every
    variant is contrasted with Full by paired differences over seeds with a
    95% t interval and a verdict on burden and output (experiments/ablation/
    summary.py), per scenario and per scenario group.  Each layer is also
    scored on its own constraint class (illegal flow for the mask, the burden
    the APN rated safe for the Lagrangian + GRU, post-fault persistence for
    the GRU), and on what it changes in learning, from the training logs:
    the burden of the first 300 episodes (exploration cost, projection), and
    over the last 100 the share of steps the APN left unchanged (safety
    gradient) and of stage-locked dims the policy still commands (mask).

Disturbances:
    Training runs on the nominal plant, as Meta-RL trains its saferl arm.
    Each trained policy is then evaluated under the Meta-RL plant's
    mid-episode faults (envs/disturbances.py): one scenario per kind in
    --disturbances and temporal pattern in --fault-patterns (default: every
    kind as a step fault at mid-episode), named <kind>_<pattern>.  A
    per-reactor fault rotates over the reactors with the episode index, and
    every scenario reseeds identically, so the comparison is paired.  The
    plant is observed exactly: unlike Meta-RL there is no instrument model,
    so a fault shows only through the state it changes.

Protocol:
    Runs use experiments.train's hyperparameters and LR/entropy schedules with a
    fixed episode budget instead of early stopping, so variants are compared at
    equal sample counts.  For a given seed every variant starts from identical
    initial weights.  Trained policies are evaluated on a fresh FermentationEnv
    with all multipliers frozen at 0, so shaped returns are comparable with and
    without the Lagrangian; the burden, on-spec ethanol and net production
    are the primary metrics.  Each policy is evaluated in every
    scenario: on the nominal plant three times, as in experiments.evaluate.run_evaluation()
    (without noise, with multiplicative Gaussian actuator noise on the feed
    and product flows, and with additive Gaussian sensor noise on the
    measured observations, --noise-std, default 5%), then once per
    disturbance scenario without noise.

Cost:
    Per-episode time is dominated by the agent, not the simulator.  Ablating
    the mask, the Lagrangian, the cross-reactor attention or the GRU memory
    leaves it about unchanged; ablating the projection removes the per-step
    correction (a few ms per step on the CPU), and with the learned heads the
    APN also relabels a sample of the policy's states every few updates.
    Rollouts are latency-bound (batches of 3 reactors), so several --workers
    processes can share one GPU for a multiple of the single-process
    throughput; each worker gets cpu_count // workers torch threads.
    Evaluation runs --eval-episodes per scenario: with the default 3 noise
    modes and 11 step faults that is 14 x --eval-episodes episodes per run,
    and each extra --fault-patterns entry adds 11 x --eval-episodes.

Outputs (under --out, default ablation/):
    runs/<config>__seed<k>/train_log.csv   per-episode training metrics
    runs/<config>__seed<k>/eval.json       evaluation metrics and run metadata
    runs/<config>__seed<k>/policy.pth      final policy weights and refined KineticNet
    summary.csv                            mean and std across seeds per
                                           (config, scenario)
    contrasts.csv                          paired gaps to Full and verdicts per
                                           scenario, scenario group and in training
    ablation_curves.png                    net production and burden learning curves
                                           against the full model
    ablation_learning.png                  areas under the learning curves
    ablation_layer_learning.png            exploration cost, APN no-op rate and illegal
                                           command rate over training
    ablation_final.png                     B, E and Pi per noise mode
    ablation_scenarios.png                 B, E and Pi, config x scenario
    ablation_burden.png                    burden by constraint, config x scenario
    ablation_layers.png                    each layer's own metric, config x scenario
    ablation_contrasts.png                 gaps to Full per scenario group (forest plot)

Runs with an eval.json are skipped, so re-running the same command resumes an
interrupted study; a run that was interrupted part-way restarts from scratch.
A completed run whose eval.json lacks a scenario (or was evaluated with a
different --noise-std or --eval-episodes, or before the current metrics) is
re-evaluated from its saved policy.pth without retraining.

Usage:
    python ablation.py                                # leave-one-out, seeds 0-4
    python ablation.py --configs full no_mask --seeds 0 1 2 3 4
    python ablation.py --design factorial --episodes 5000
    python ablation.py --fault-patterns step spike gradual recurrent
    python ablation.py --disturbances contamination dilution
    python ablation.py --workers 10                   # 10 processes sharing the GPU
    python ablation.py --summarize-only               # re-aggregate and re-plot
"""
