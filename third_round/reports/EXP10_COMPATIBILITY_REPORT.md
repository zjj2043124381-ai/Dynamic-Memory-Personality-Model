# Exp10 compatibility and replay report

- Source: `dmpm-main-src/dmpm/compatibility.py`
- Test: `tests/test_compatibility.py`
- Command: `PYTHONPATH=dmpm-main-src python -m unittest tests.test_compatibility -v`
- Result: 11 tests passed under Python 3.14.9.

## Stable fixture

- Schema: `dmpm.compat.v1`
- Log hash: `143efa5962e76517e893514c8c453c6ca9c1ef6d4477394c30ff6a4e5b344def`
- Pure, mutable, and JSON state hash: `7eac10b121b3bb33f17854b59ca0772ab078b2ecd92c65d901601ef0b4069453`
- JSON round-trip maximum unquantized strength error: `4.820033261410117e-13`
- All 24 event-arrival permutations produced the same canonical log and state hash.

## Rust-like wire check

The checked-in no-dependency Rust snapshot is 730 UTF-8 bytes and matches Python `state_to_json` byte-for-byte. Its SHA-256 is the state hash above. `rustc` was not available, so this is a reference-byte check and does not claim compiled Rust execution.

## Numeric validation

- Numeric wire values use scale `10^12` and `ROUND_HALF_EVEN`.
- `0.3` and `0.30000000000000004` both map to `300000000000`.
- Half ties map to even integers. `+0.5e-12 -> 0`, `+1.5e-12 -> 2`, `-0.5e-12 -> 0`, `-1.5e-12 -> -2`.
- NaN, positive infinity, negative infinity, booleans, and non-integer quantized fields are rejected.
- Generic floating-point JSON remains implementation-sensitive. Python emits `1e-06`, `1e+20`, and `-0.0`. The wire contract avoids this by hashing integer `*_q` fields.

## Replay boundary policy

An event at raw availability `4e-13` and an event at `0` both quantize to `available_q=0`. Their canonical logs and log hashes are equal. Raw Python replay treats the events as separate batches and gives the anchor strengths `0.9` and `0.94675` in the simultaneous and sequential cases. The resulting state hashes are `43a44871fd8250335f64ad7e75c5f62ee246dea409fdb7817e7bb6222368a34f` and `4c3f28e472f267b1a966e1d1ada7f04d70387465d38fbedf45636a8c413c5de3`.

The wire boundary now rejects this ambiguous pair with `ValueError` instead of emitting a misleading hash. `canonical_replay` reconstructs integer-quantized events before replay, so pure Python and other runtimes use the same timestamp batches. Raw `replay` remains available for exploratory sub-unit ordering and is not a `dmpm.compat.v1` cross-implementation result. A future schema may carry a higher-resolution ordering field.

## Evidence status

- Stable fixture and JSON round trip: `PASS`.
- Near-collision rejection and quantized replay: `PASS` under the Python contract.
- Compiled Rust execution: `BLOCKED` because `rustc` is unavailable and the checked-in Rust file is a reference snapshot.
- Runtime and dependency lock: `BLOCKED` because no lock file is attached to this source snapshot.
- Raw sub-unit replay compatibility: `PARTIAL` because it requires a higher-resolution ordering field outside `dmpm.compat.v1`.

