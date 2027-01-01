# R31–R36 exp04 persistent erasure stress fixtures

Status: `PARTIAL`  
Release gate: `BLOCKED`

These six rounds exercise a synthetic SQLite event ledger. The fixture separates `source_id` and `root_id`, rebuilds derived summaries after withdrawal, and emits deterministic state hashes. It is a software-level test of event-level and source/root-scoped deletion. It is not evidence of physical disk erasure or Rust implementation parity.

| Round | Scenario | Result |
|---|---|---|
| R31 | Eight concurrent processes write independent events | `all_checks=true`, 5 tests passed |
| R32 | Transaction rollback models a crash before commit | `all_checks=true`, 5 tests passed |
| R33 | WAL checkpoint with truncate and sidecar check | `all_checks=true`, 5 tests passed |
| R34 | Database file deletion and recreation | `all_checks=true`, 5 tests passed |
| R35 | Withdraw one source/root while preserving the same source under another root | `all_checks=true`, 5 tests passed |
| R36 | Atomic source-wide withdrawal with savepoint recovery | `all_checks=true`, 5 tests passed |

Every result retains `rust_parity=false` and `physical_erasure=false`. The fixture does not provide a Rust implementation, forensic storage verification, secure deletion guarantees, or a real process-kill/restart durability test. These remain explicit `BLOCKED` items. The R32 rollback is a controlled transaction simulation, and R33 checks SQLite sidecar visibility after checkpoint inside a temporary directory.

Run from each `rN/experiments/exp04` directory:

```powershell
python -m unittest -q test_exp04_persistent_erasure_rN.py
python exp04_persistent_erasure_rN.py > exp04_persistent_erasure_rN_results.json
```

The scripts use only temporary SQLite fixtures and do not touch the user research data. Before release, pair each round with a separately compiled Rust implementation, a kill-and-restart harness, and platform-specific storage/forensic tests. Keep the release gate blocked until those evidence sources are available.
