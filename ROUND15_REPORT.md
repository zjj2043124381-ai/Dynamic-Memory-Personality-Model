# Round 15 evidence package

**Overall status: `PARTIAL`; release gate: `BLOCKED`.** This package records fifteen sequential research rounds. It is not fifteen independent replications. The round set was organised as five content audits, five literature reviews, and ten experiment tracks per round. A primary set of twenty agents was created for the run. Nested helper threads were stopped when they would have exceeded the requested cap. The package contains no raw personal data, chat logs, browser state, or temporary ZIP.

## Reproducibility and scope

- Rounds R1-R15 each have five review notes and five literature notes under `reviews/` and `literature/`.
- Experiment tracks cover change-point detection, counterfactual ledgers, equal-budget replay, hysteresis, value calibration, non-stationary Q baselines, selective forgetting, personalization gates, recovery probes, and strong baseline replay. Each round bundle in `artifacts/` contains its runnable scripts, tests, and compact result files. `exp03_equal_budget.zip` is the separate 47-test fixed-budget suite.
- Round suites passed **775** standard-library tests. The separate equal-budget experiment 03 suite passed **47** tests.
- Results remain synthetic or observational where stated. No result supports a general claim about human personality, consciousness, or deployment safety.
- Every release artifact must be read as `PARTIAL` evidence with a `BLOCKED` release gate.

## First-round question

The first round tested whether dynamic memory can reduce loss after a context reversal while using the same interaction budget as full-read, no-read, action-window, context-window, reward-Q, and change-point-Q baselines. The answer is not established. The dynamic gate often lagged the true-reward and change-point baselines, and some comparisons do not have equal memory-payload cost.

## Evidence that remains unresolved

1. **Cost equality.** Experiment 03 equalises read opportunities but not archive-payload scan cost. Its contract explicitly records `memory_item_cost_equal=false` and `cost_comparable=false`. A dynamic policy cannot be declared better until read, write, tuning, and payload costs are measured in the same units.
2. **Reversal observability.** Hysteresis results include false stops and recovery delays. Some earlier negative recovery-delay fields were definition anomalies. A future test must freeze the observation filtration, report detection delay and false-positive rate, and prohibit access to the latent reversal time.
3. **Strong non-stationary baseline.** In one 16-seed synthetic setting, dynamic-memory regret was about 19.866 compared with reward-Q 12.262, change-point reset 11.761, and local-step Q 13.297. The BOCPD sidecar was corrected to maintain per-arm posteriors and equal detector-update accounting, but this remains synthetic.
4. **Personalization calibration.** Strict unseen-person holdout made raw and shrinkage predictions identical in the available calibration experiment. Personalized calibration gain is therefore not demonstrated.
5. **Forgetting trade-off.** Across fifteen synthetic rounds, mean new-information loss / long-term pollution was approximately freeze 0.1514/0.1476, discount 0.1444/0.0753, source-only 0.1541/0.1478, permanent-delete 0.1751/0.1790, uncertainty-gate 0.0590/0.0000. Permanent deletion is not uniformly best, and uncertainty-gate results need external validation.
6. **Recovery errors.** The recovery probe separates false recovery and missed recovery, but does not yet prove a policy that learns the correct recovery duration. Continuous suspension can look safe by avoiding reads, so coverage and time-to-first-correct-recovery are required.
7. **Human data boundary.** CaSiNo is an observational negotiation corpus. Speaker and dialogue graph splits help prevent leakage, but cannot establish intervention effects or persistent personality traits.
8. **Multi-agent memory.** Shared evidence needs provenance, versions, withdrawal records, and independent judgments. Agreement alone is not a reliable error estimate.

## Literature used to design the rounds

The literature notes link primary sources. Key anchors are [Titans](https://arxiv.org/abs/2501.00663), [LongMemEval](https://arxiv.org/abs/2410.10813), [LongMemEval-V2](https://arxiv.org/abs/2605.12493), [CaSiNo](https://aclanthology.org/2021.naacl-main.254/), [contextual inference](https://pubmed.ncbi.nlm.nih.gov/34819674/), [value-of-information and computational-model validation](https://elifesciences.org/articles/49547), and [BenchPreS](https://arxiv.org/abs/2603.16557). They motivate separating contact, read, trust, write, forgetting, and recovery decisions, and require model recovery before interpreting a mechanism.

## Next falsifiable experiment

Freeze one new person-level future ledger before fitting any gate. Compare full-read, no-read, random same-budget, reward-Q, change-point-Q, and the three-head read/trust/write gate. Use equal measured payload cost, a held-out reversal, transient-noise and stable condition, and a prespecified loss that includes false recovery, missed recovery, delayed recovery, write pollution, and service coverage. Report paired per-person effects, worst-person and CVaR metrics, simultaneous confidence bounds, and an independent replay hash. Any missing external person-level ledger, real storage erasure, Rust parity, or cost measurement stays `BLOCKED`/`PARTIAL`.

## Cleanup policy

Only this curated package is intended for GitHub. Raw data, episode-level dumps, `main.zip`, Python caches, browser logs, and duplicate wrappers are excluded. The source staging directory will be removed after remote tree and blob hashes are verified. Existing user HTML and unrelated project files are not touched.
