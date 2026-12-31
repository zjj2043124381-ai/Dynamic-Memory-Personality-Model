# Next protocol implementation handoff

Status: design and validation contract only. This document does not claim a model-performance result.

## Scope

The next reproducible phase separates seven decisions: contact, read, source comparison, trust, write, forget, and restore. The primary factorial is a strict `2^3` over read access, trust weighting, and write-back. Existing `simulation.py` `FACTORIAL` semantics remain unchanged.

## Frozen comparison

Use the same person/event split, seed ledger, input hash, read/verification/write/recovery/tuning budget, and runtime record for `full_read`, `dynamic_q`, `action_window`, and `context_window`. Legacy labels such as `always`, `stop50`, `fixed`, `permanent`, and `myopic` remain sensitivity labels and require explicit mappings. Feature-count equality does not prove equal compute or memory cost.

## Required evidence

Every result must include code SHA, runtime and dependency lock, input and split-manifest hashes, seed ledger, command, budget ledger, result hash, and person/event/source lineage. Holdout data may not share a person, event root, source cluster, or paraphrase cluster with training or calibration. Future fields and future labels are hard failures.

## Value and harm labels

Estimate incremental read value, false-forgetting damage, false-restore damage, and service probability using the same future window. Calibration is separate from model selection. Report mean, Q25, worst individual, CVaR, service coverage, and simultaneous intervals by condition and time layer.

## Retraction and multi-agent checks

Event records carry version, validity interval, parent and derivation hashes, feedback delay, withdrawal and supersession flags. Withdrawal must invalidate summaries, caches, indexes, and derived state across rounds 0, 1, 3, and 10. Multi-agent evaluation uses same-case joint error, including at least 4/6 agents wrong, with independent judgments before evidence sharing.

## Personality boundary

Behavior prediction and persistent-personality identification are separate endpoints. Personality claims require independent time, context, media, and paraphrase anchors, short-term-state controls, and measurement-invariance checks. Synthetic or preset-choice experiments do not support consciousness, diagnosis, or general multimodal-personality claims.

## Release gate

Missing ledger, runtime, hash, seed, license, holdout, or coverage evidence remains BLOCKED or PARTIAL. Protocol tests may pass without implying that the experiment passed. The current environment has five full-suite NumPy import errors, so only self-contained protocol tests may be reported as executed until dependencies are locked.

## Literature anchors

Titans (arXiv:2501.00663) motivates test-time memory updates but does not establish personality or consciousness. Mattar and Daw motivate prioritizing memories by expected future action gain. Cavagnaro, Pitt, and Myung motivate adaptive design conditional on the candidate model set. Wilson and Collins distinguish model recovery from post-hoc winner inference.
