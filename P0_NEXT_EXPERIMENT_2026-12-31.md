# P0 next experiment handoff

Status: BLOCKED/PARTIAL. This is a frozen execution plan and does not report a completed participant-level experiment.

## Primary question

Can a value-aware dynamic memory policy learn when to read, freeze, quarantine, restore, or delete memory while reducing false-forgetting and false-restore damage under the same information and computation budget as strong baselines?

A positive result requires a net utility gain after read, verification, write, restore, token, wall-time, and memory costs. A point estimate without individual and service gates is insufficient.

## Frozen strategy arms

1. full_read
2. dynamic_q
3. action_window
4. context_window
5. target_policy

The target policy has three memory layers inspired by test-time memory-update work. Recent evidence is short-lived, long-term context is updateable, and task parameters remain persistent. Compare a fixed update-rate arm, a surprise-driven update-rate arm, and a value-driven update-rate arm inside the target-policy family. Each update records eta, surprise, state-before and state-after hashes, selected-event hash, and cost.

The forgetting extension compares keep, soft_freeze, soft_tombstone, hard_delete, and quarantine-with-short-probe-restore. Stopping retrieval and stopping write-back are separate actions.

## Frozen data and time design

- Split by person, event root, source cluster, paraphrase cluster, and cross-media event closure.
- Use four rolling-origin layers: pre-change, stable, post-habit-reversal or environment-transition, and future extrapolation.
- Include stable environment, habit reversal, environment transition, transient noise, delayed feedback, and external-source transfer.
- Add time-reversal and no-change placebo negative controls.
- Freeze horizon, thresholds, budgets, unit prices, code, runtime, seed ledger, and split manifest before holdout access.
- Keep execute, skip, keep, omit, and restore future branches at person level.

## Value and harm labels

For each decision and fixed future window H:

- delta_v = U_execute - U_skip
- damage_omit = max(U_keep - U_omit, 0)
- damage_restore = max(U_skip - U_restore, 0)
- new_learning_loss compares new-information utility against the registered reference policy
- service_ok means service completed and usable within H

The estimator must expose incremental value, omission damage, restore damage, and service probability. Calibrate probability heads on a person-disjoint calibration set. Report Brier, ECE, calibration slope and intercept, MAE for continuous heads, and per-person clustered intervals.

## Matched comparison and safety gates

Every arm shares the same person/event candidates, exogenous random stream, allocation vector, runtime lock, seed ledger, budget ledger, and command. Arm-specific streams are namespaced. Hyperparameters are chosen only on train and calibration data.

Report person-equal-weight paired deltas, mean, median, Q25, worst person, CVaR95, service lower bound, false-forgetting rate, false-restore rate, new-learning loss, residual contamination at rounds 0, 1, 3 and 10, and cost components.

Use max-t or step-down family-wise correction across arms, time layers, conditions and safety metrics. A target policy passes only when the primary interval, worst-person gate, CVaR gate, service gate, new-learning gate, and residual-contamination gate all pass. Missing raw vectors, seed records, runtime lock, budget ledger, replay hash, or coverage matrix keeps the result BLOCKED or PARTIAL.

## Multi-agent extension

For six agents, freeze independent pre-share judgments first. Compare independent judgment, source-free summary, source-versioned evidence, evidence with withdrawal propagation, and sequential consensus. Use same-case at-least-4-of-6 joint error as the primary collaboration failure metric. Keep agent-level hashes, independent seeds, evidence versions, disagreement entropy, and costs. Do not substitute marginal accuracy for joint-error evidence.

## Personal data boundary

Private books, diaries, audio, and video require explicit consent, retention and withdrawal terms. The repository stores only de-identified manifests, irreversible hashes, processing versions, license or consent identifiers, and synthetic substitutes. Cross-media event closure applies to transcription, embeddings, caches, indexes and evaluation sets.

## Required release evidence

- complete person-level counterfactual ledger
- locked runtime and dependency snapshot
- ordered seed ledger with exogenous stream
- per-replicate allocation and actual budget ledger
- exact same-implementation replay
- full independent implementation comparison with pre-registered tolerances
- 16-condition by four-time-layer raw vectors
- simultaneous uncertainty and worst-person/service coverage files
- command, code SHA, input SHA and result SHA

Current repository modules validate these structures. They do not create the missing participant-level evidence.
