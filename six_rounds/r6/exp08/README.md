# Round 6 evidence manifest and replay gate

This directory contains a deterministic synthetic evidence package. It fixes
the earlier budget-direction bug by accepting `observed_events <= max_events`.
Exactly 32 events are accepted as `PARTIAL`. A 33-event fixture raises
`BLOCKED`. The package records runtime, seed, budget, input/output/code hashes,
and a replay hash in `evidence_manifest_v2.json`.

Run from this directory on Windows:

```text
python run_exp08.py
python run_exp08.py --verify
python -m unittest -v test_exp08.py
```

The result is `PARTIAL/synthetic_only`. There are no live model calls, no human
longitudinal data, no independent Rust implementation, and no production
withdrawal guarantee. `rust_compile`, paired-future and causal personality
claims remain `BLOCKED` or `PARTIAL`.

