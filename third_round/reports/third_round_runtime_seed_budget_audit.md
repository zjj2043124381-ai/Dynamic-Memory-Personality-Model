# Third-round runtime, seed, budget and replay audit

Audit date: 2026-12-31. This is an audit artifact, not an experiment result.

## Evidence found

- `dmpm-r2-src/dmpm/observed_ledger.py` records event roots, availability, split hashes and canonical event hashes.
- `dmpm-r2-src/dmpm/retrieval_baseline.py` records query IDs, candidate IDs and chosen paths. It excludes records after the query step.
- `dmpm-main-src/dmpm/retraction_closure.py` keeps raw, event, embedding, index, derived, cache, snapshot and training layers. Training remains `BLOCKED` and snapshot remains `PARTIAL` in the fixture.
- `dmpm-main-src/dmpm/compatibility.py` has canonical JSON and quantization tests. Near-collision timestamps can share a wire hash while producing different raw replay states. This remains a release blocker until replay quantization or a precision rejection rule is implemented.
- `exp07_result.json` contains a fixed-seed 96-case synthetic six-agent grid. It is a reproducibility artifact, not an external-agent execution record.

## Missing or incomplete evidence

- No single manifest binds runtime identifier, dependency lock, code hash, input hash, seed ledger, budget ledger, replay command and output hash across all modules.
- The default interpreter has five NumPy import errors and 652 skipped tests. The climate environment reports 1068 passing tests, but the environments are not represented by a lock file.
- `retrieval_baseline.py` has no read-scan, token, latency, write, recovery or maintenance cost ledger. Its `dynamic_q` and `query_value` currently share a frozen scorer.
- Rust compilation was unavailable. The Rust compatibility file is not an independently executed implementation.
- CaSiNo rows remain observational. No valid `paired_future` timeline is present.

## Status decision

- Runtime/dependency reproducibility: `PARTIAL`
- Seed and budget cross-module binding: `BLOCKED`
- Canonical replay under near-collision timestamps: `BLOCKED`
- Retrieval baseline net-cost comparison: `PARTIAL`
- Rust dual implementation: `BLOCKED`
- CaSiNo paired-future causal ledger: `BLOCKED`

No status above may be promoted from `BLOCKED` or `PARTIAL` based on a passing synthetic unit test alone.
