# Six-Dot handoff contract

Status: TRANSFERRED_UNVERIFIED. The current tool cannot inspect Edge Dot model selectors or prove that six Dot agents are running at GPT-6.2 Astra Ultra. This document is an execution contract, not a runtime claim.

## Required Max-side verification

The Max page must use its native recipient and model controls. For each Dot, record:

- agent_id and native model field
- batch_id and task title
- seed and input hash
- state-before and state-after hash
- result hash and evidence link
- status PASS, PARTIAL or BLOCKED
- any targeted rework batch and recheck result

Prompt text alone, a model name typed into a message, or a processing spinner is not model verification.

## Six independent roles

1. Public-import auditor. Verify license, terms, file hash, parser and de-identified manifest.
2. Counterfactual auditor. Verify observed_future versus paired_future and reject fabricated branches.
3. Runtime auditor. Verify locked interpreter, dependency hash, command and environment whitelist.
4. Budget and seed auditor. Verify allocation, actual usage, named streams and shared exogenous seed.
5. Replay auditor. Verify exact same-implementation replay and independent implementation tolerance.
6. Statistical auditor. Verify person-cluster intervals, tail gates, service coverage and simultaneous correction.

Each Dot writes only its own section or artifact. Max reads the shared page, checks evidence against the contract, returns failed items to the original Dot, and records recheck IDs. Codex may transfer task text but cannot claim direct control of the Dot or model selection.

## Research boundary

Public CaSiNo, CollegeMsg and ASSISTments imports produce observed_future records unless a separate registered same-person intervention supplies both branches. Synthetic fixtures must be explicit and remain separate from public records.
