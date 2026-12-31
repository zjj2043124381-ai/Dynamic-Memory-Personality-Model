# Third-round research handoff

This directory contains the reproducible code, tests, and compact reports produced in the third research round.

## Scope

- deterministic experiment manifests with runtime, seed, budget, replay, and output digests
- equal-budget retrieval baselines including full-read, sliding-window, and dynamic-Q controls
- multi-layer retraction closure with raw, event, embedding, index, derived, cache, tool-plan, snapshot, and training descendants
- CaSiNo observation-only import and grouped holdout manifest generation
- six-agent private, flat, and governed memory grids
- EVI counterexamples, D0-D7 model recovery stress tests, Titans-style test-time update ablations
- wire-level compatibility and collision rejection checks

## Verification

- manifest unit tests: 7 passed
- retrieval baseline unit tests: 11 passed
- retraction closure unit tests: 15 passed
- multi-agent grid unit tests: 6 passed
- CaSiNo importer unit tests: passed
- compatibility unit tests: 12 passed
- Exp06, Exp07, and Exp08 fixture tests: passed
- full DMPM main suite: 1106 passed
- full DMPM round-2 suite: 463 passed, 253 skipped

## Evidence status

Synthetic fixtures are diagnostic and do not establish human or platform performance. CaSiNo is observational. Paired future outcomes, individual identity stability, withdrawal verification, native Rust parity, dependency locking, external runtime access, and independent human replication remain BLOCKED or PARTIAL where stated in the reports. No status is promoted to PASS merely because a test fixture completed.

## Reproduction

Run from a checkout of the main project with Python 3.11+ and the standard library. The exact local commands and hashes are in `reports/third_round_runtime_seed_budget_audit.md` and `reports/third_round_reproduction_checklist.md`. Do not add the public CaSiNo archive to this commit. Use its recorded SHA-256 and the observation-only importer when a licensed copy is available.

## Review note

This branch is intentionally separate from `main`. The source files are copied into `third_round/` so prior modules remain untouched and the review can compare the new protocol fixtures before merging.

## Self-contained test commands

From the repository root:

```text
cd third_round
PYTHONPATH=. python -B -m unittest discover -s exp06 -p "test_*.py" -q
PYTHONPATH=exp07 python -B -m unittest discover -s exp07 -p "test_*.py" -q
python -B -m unittest test_exp08_titans_ablation.py -q
PYTHONPATH=.. python -B -m unittest discover -s tests -p "test_*.py" -q
```

The first three commands use the package-layout mirrors in this directory. The final command runs the DMPM protocol tests with the parent project on `PYTHONPATH`.
