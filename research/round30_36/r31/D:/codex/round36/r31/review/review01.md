# R31 review01 - strict total cost and information isolation

**Status: `PARTIAL`. Release gate: `BLOCKED`.**

This review first read `r30/review/review01.md`, `r30/review/review05.md`, and R30 experiment outputs. It then checked the R31 exp01, exp02, exp03, exp04, exp06, and available exp07 outputs. R31-R36 reuse one class of synthetic ledgers and Python proxy costs. They vary a seed or stress parameter and are consecutive variants, not independent replication.

## Evidence

### Strict total cost and budget vector

The exp01 result reports `raw_cost_comparable=False`, `charged_cost_comparable=True`, and `future_features_used=False`. It uses 32 people and horizon 96. The declared read budget is 10 and the person raw budget is 6.0. Its weights cover decisions, payload, writes, tuning, detectors, recovery, serialization, queue, CPU, memory, persistence, fsync, and residual bytes.

Every policy is assigned charged cost 11.724826 by padding to the largest policy mean raw cost. This accounting padding does not equalize reads, writes, queue wait, CPU, memory, persistence, or wall time. The contract records `hardware_equal=false`, `wall_clock_equal=false`, `real_hardware_latency=false`, and `rust_parity=false`, so strict total-cost acceptance is BLOCKED.

| Policy | Mean loss | Mean raw cost | Budget violations | Worst-person loss |
|---|---:|---:|---:|---:|
| full_read | 0.25 | 1.379422 | 0/32 | 0.25 |
| no_read | 0.25 | 0.967296 | 0/32 | 0.25 |
| reward_q | 0.246902 | 11.087922 | 32/32 | 0.266385 |
| change_point_q | 0.246902 | 11.724826 | 32/32 | 0.266385 |
| action_window | 0.318992 | 1.662096 | 0/32 | 0.348958 |
| context_window | 0.288122 | 1.662096 | 0/32 | 0.330223 |
| dynamic_gate | 0.249304 | 10.450944 | 32/32 | 0.257879 |

reward_q, change_point_q, and dynamic_gate exceed raw budget 6.0 for all 32 people. The other listed policies have zero violations. The vector has a read-slot cap, one scalar person threshold, and accounting weights. It has no executable per-field limits or service-failure price, so it does not establish a same-budget comparison.

### Recovery cost and strong baseline

exp06 uses read=1.0, payload=0.25, detector=0.08, recovery=0.5, serialization=0.1, write=0.2, and queue=0.05. It declares `future_features_used=false`, but remains synthetic Bernoulli data and scores latent regimes. always_read is the full-coverage strong baseline.

| Scenario | always_read loss/cost/coverage | dynamic_gate loss/cost/coverage | dynamic false/missed steps |
|---|---|---|---:|
| stable | 0.218559/161.28/1 | 0.249232/122.773056/0.692274 | 0/0 |
| reversal | 0.22513/161.28/1 | 0.311297/112.285556/0.608218 | 0/41 |
| transient_noise | 0.215286/161.28/1 | 0.247396/122.928611/0.693432 | 68/0 |

In reversal, dynamic_gate has higher loss and missed recovery than always_read. The exp06 vector is not field-aligned with exp01 and no common total-cost ceiling is enforced across exp06 policies. It cannot support a same-budget win.

### Future-information isolation and external boundary

exp01 sets `future_features_used=false` and stores future hashes. Its policy function still receives a Future object containing full rows, with no independent scorer process, field allowlist, or fail-closed read denial. exp06 uses a prefix-only path and a flag test, but latent regime values remain in the scoring process. Future-information evidence is PARTIAL.

- exp02 audits 846 persons and 1030 records with status PARTIAL.
- exp07 reports stats_match_documentation=True, source_version_identified=False, status=PARTIAL.

### Persistence and implementation boundary

exp03 reports persistent_python=true, rust_parity=BLOCKED, and durable_external_erasure=BLOCKED. exp04 reports all_checks=True, physical_erasure=False, and rust_parity=False. These are synthetic SQLite or Python fixtures. Production filesystem guarantees, crash injection, and durable database recovery are absent.

Visible round test scripts were run individually and returned OK. This checks local assertions only and does not change the PARTIAL or BLOCKED gates.

## Acceptance matrix

| Acceptance item | Evidence | Decision |
|---|---|---|
| Strict total cost | Raw costs differ, charged cost uses padding, hardware and wall time are not measured. | BLOCKED |
| Budget vector | Read budget 10, person budget 6.0, and weights are recorded. Dynamic gate violates the cap for 32/32 people. | PARTIAL, not same-budget |
| Future-information isolation | Flags and hashes exist. Scorer isolation, field allowlist, and read-denial tests are absent. | PARTIAL |
| Same-budget strong baseline | full_read, no_read, and always_read exist. No common total-cost constraint is enforced. | BLOCKED |
| External person-level holdout | Only a fixed archive audit or synthetic data is present. No new participant cohort is provided. | BLOCKED |
| Rust parity and durable erasure | Rust parity, physical erasure, and durable recovery evidence are absent. | BLOCKED |

## Next-round gap

R32 needs a separate replay implementation, stable serialization, cross-seed audit linkage, and the same input ledger.

## Boundary of conclusion

This round can deliver traceable synthetic ledgers, budget violation counts, prefix-path checks, and explicit failure items. It cannot establish equal strict total cost, complete future-information isolation, or a dynamic_gate advantage under the same budget. R31-R36 cannot be described as independent replication, and these outputs do not support a personality-mechanism or deployment-safety causal claim.

