# R30-R36 Continuous Research Report

Status: PARTIAL
Release gate: BLOCKED

## Execution
R30 started with 20 primary agents in a 5 review, 5 literature, 10 experiment layout. R31-R36 used rolling continuation and added available review and literature lines. These are continuous pressure variants, not seven independent replications and not proof of 20 simultaneous independent agents in every round.

## Four blockers
1. Strict total cost. The ledgers include reads, payload, bytes, writes, tuning, detector, recovery, serialization, queue, withdrawal and persistence fields. exp01 reports raw_cost_comparable=false and charged_cost_comparable=true. Padding aligns accounting means only. Hardware, wall-clock, memory and durable-storage costs remain unequal or unmeasured.
2. External person holdout. CaSiNo import has 1,030 dialogues, 846 speakers and 14,297 utterances. Correction in [R37](../round37/README.md). The R30 exp02 split by speaker-connected component (942/88 dialogues, 678/168 speakers) has zero overlapping speaker keys. A different 813/203 dialogue split of 1,016 analyzable dialogues leaks 179 speaker IDs, 55 exact and 63 normalized text keys. Timestamps and paired future outcomes are missing. Longitudinal and causal external validation remain BLOCKED.
3. Rust and durable erasure. Python canonical events and SHA-256 digests replay. rustc and cargo are unavailable and no compilable Rust/Cargo implementation exists in these rounds. SQLite, JSON journal, WAL sidecar, atomic-file and savepoint tests are synthetic fixtures. Cache, index, snapshot, fsync, crash/restart and physical residue removal are not proven.
4. Worst-person and recovery risk. In R31-R36 exp06, dynamic_gate has higher mean, worst-person and CVaR95 loss than always_read. It uses lower proxy cost but has false and missed recovery. This does not establish net benefit. Existing coverage is an empirical proportion rather than a statistical coverage probability. Some tail metrics are person-by-scenario rows and still need person-cluster bootstrap.

## Tests
I ran each visible test file from its own experiment directory with climate Python and unittest. Total 46 test files, 0 failures. Agent reports add exp02 18 tests, exp04 R31-R36 30 tests, exp06 R30-R36 21 tests and exp07 R30-R36 20 tests. Passing local assertions only shows that the fixtures run. It does not remove the external-data, Rust, durable-erasure, hardware-cost or causal-validation blockers.

## Release and cleanup
R37 restores the missing exp04 common module beside this report. See [rerun instructions](../round37/README.md). The release package contains seven-round code, tests, reports, manifests and ZIP archives. It excludes the raw CaSiNo archive, raw text, private logs, browser records and __pycache__. The original E:\memory-model project and the old HTML are untouched. Temporary round36 files will be removed only after remote hash verification.

## Next gate
Freeze a person-level future ledger and restricted Observation API. Repeat speaker, time, source and near-duplicate leakage audits. Put measured hardware and durable-storage costs into one B_total. Implement a compilable Rust counterpart, dual replay hashes, crash/restart residue probes and person-cluster bootstrap with max-T simultaneous intervals. Release remains blocked until dynamic is simultaneously no worse than no-read, full-read, random, reward-Q, change-point-Q, action-window and context-window and passes worst-person, CVaR, coverage, false/missed recovery and real external holdout gates.
