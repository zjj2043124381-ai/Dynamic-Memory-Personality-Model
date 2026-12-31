# Round 6 audit04: evidence and replay quality gate

Status: PARTIAL

## Scope

Audited the isolated experiment directories under `D:\codex\six_rounds\r1` through `r5`. This audit checks for test files, runtime or replay evidence, manifest files, and generated `__pycache__` directories. It does not treat a result JSON or an agent completion message as independent verification.

## Inventory

The scan found 50 experiment directories. All 50 contain a test file. Only 3 contain a file whose name includes `manifest`, and 12 contain a file named like `runtime`, `replay`, or `trace`. 41 experiment directories contain `__pycache__` artifacts. The inventory therefore fails the repository-wide evidence-manifest requirement.

## Gates

- PASS is disallowed for the round bundle because most experiments lack a complete machine-readable manifest containing run id, runtime, dependency set, seed, budget, input hash, code hash, output hash, log hash, replay command, and replay result hash.
- PARTIAL applies to experiments with local tests and deterministic outputs but incomplete independent replay or external holdout evidence.
- BLOCKED applies to claims requiring real Rust compilation, real model/API receipts, real concurrent storage, longitudinal human identity, causal withdrawal, or production deletion guarantees.
- A test file alone is not evidence of a passing run. The command, working directory, exit code, runtime and result hash must be recorded.

## Known defects to carry forward

1. Several reports only provide a local SHA256 for one result file and do not bind it to code, inputs, runtime, and logs.
2. Some replay checks call the same Python function twice, so they are duplicate-input checks rather than independent implementation validation.
3. The earlier budget gate bug accepted an over-budget event list because it used `len(events) >= budget`. The corrected rule is `len(events) <= max_events`, with explicit 32/33 boundary tests.
4. Cross-drive test invocation can fail because tests rely on the experiment directory as the working directory. Reproduction commands must use `Push-Location` or an absolute module invocation.
5. `__pycache__` directories are generated artifacts and should be excluded from the upload. They may be removed only after confirming that source, input and result files have been uploaded or are otherwise preserved.
6. CaSiNo source holdout is degenerate when the archive has one source. This remains `PARTIAL`, with longitudinal, causal and withdrawal claims `BLOCKED`.
7. Rust-like contracts do not constitute a compiled second implementation while `rustc` is unavailable.

## Required integration checklist

Before GitHub integration, each retained experiment needs a compact manifest with the fields above, a reproducible command run from its own directory, an exit code, hashes for code/input/output/log, and a replay hash. Any missing field keeps the item `PARTIAL`. Do not upload raw private data, transient logs or `__pycache__`.

No production or personality conclusion is supported by this audit.

