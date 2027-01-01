# R31 review05 — continuous acceptance audit

**Status** `PARTIAL`  
**Release gate** `BLOCKED`

## Scope

R31 is reviewed as one member of the R31–R36 continuous synthetic stress series. The round does not count as an independent human replication. This audit checks the recorded run, seed and budget ledger, runtime accounting, replay evidence, cleanup state, and the release gate.

## Recorded run and rerun evidence

- `exp01` result records `seed=20300031`, `people=32`, `horizon=96`, `read_budget=10`, and `individual_raw_budget=6.0`. `future_features_used=false`.
- The policy ledger has 8 policies and includes reads, payload bytes, persistent writes, fsync, recovery, queue wait, CPU cycles, modeled wall time, raw cost, charged cost, padding, worst-person loss, CVaR field, and budget violations.
- `python -m unittest -q test_exp01_strict_total_cost_r31.py` reran **4/4** tests. `python -m unittest -q test_exp03_persistence_r31.py` reran **3/3** tests. `python -m unittest -q test_exp04_persistent_erasure_r31.py` reran **5/5** tests.
- A fresh import and `run()` replay of the exp01 source matched the saved JSON for this round. A fresh exp04 `run_round()` replay matched the saved result JSON.
- exp03 result reports `tests=3`, `tests_passed=True`, `runtime=Python stdlib`, with `rust_toolchain=BLOCKED` and `rust_parity=BLOCKED`.
- exp04 reports `all_checks=True`, `concurrent_rows=true`, `rust_parity=False`, and `physical_erasure=False`. Its state hash is `cb9717c011a5e5967cd28f666ed73ee719ba164981b342c7645d15d1a930d8d3`.

## Ledger interpretation and missing runtime evidence

- `charged_cost_comparable=true` is an accounting result. `raw_cost_comparable=False` remains false. Padding raises each policy to the maximum mean raw cost, so it does not establish equal hardware or wall-clock cost.
- `wall_clock_equal=false` and `hardware_equal=false` are explicit in the cost contract. `mean_wall_time_us` is calculated from deterministic ledger counters, not measured process time. Queue, persistence, recovery, and hardware quantities are software proxies.
- Budget violations are reported rather than hidden. In this round `reward_q=32`, `change_point_q=32`, and `dynamic_gate=32` people exceed the raw budget. This prevents a deployment-budget claim from being inferred from charged-cost padding.
- The external-person split is synthetic. The JSON sets `external_human_data=false`, so the person holdout cannot support a real external-human generalization claim.

## Replay, erasure, and cleanup boundary

- The six exp03 ledgers are copies of the same Python canonicalizer. R34 also uses a Python child process, but no Rust binary, Cargo project, or second-language replay is present in these round directories. This is a repeatability check, not independent implementation parity.
- The exp04 checks are SQLite or file fixtures. They verify logical scoping and deterministic state hashes. They do not verify physical disk erasure, secure deletion, cache or snapshot removal, fsync durability, or a real kill-and-restart recovery path.
- Test fixtures remove their temporary database, binary, and sidecar paths. Python test execution can recreate `__pycache__`, which must be excluded from a release package. No temporary test database or WAL artifact is treated as proof of cleanup.

## Round decision

The round is useful as a software-level synthetic pressure check. It does not establish equal real cost, external human validity, Rust/Python parity, production durable erasure, or crash-restart recovery. Keep this round `PARTIAL` with a `BLOCKED` release gate.

## R31–R36 cross-round acceptance

- All six rounds retain `status=PARTIAL` and `release_gate=BLOCKED` in their exp01, exp03, and exp04 records.
- All six rounds have passing local Python tests and deterministic replay of the same implementation. That common pass condition does not turn the sequence into six independent replications.
- The shared blockers remain synthetic fixed-future data, modeled runtime and cost, absent executable Rust parity, absent physical erasure evidence, and absent real crash/restart durability evidence.
- Release requires an independently implemented Rust replay with event-level hashes, measured end-to-end cost, person-level external holdout with licensing and frozen ledgers, kill/restart and residual-storage probes, and a final clean-package scan.

