# CaSiNo six-role Dot handoff contract

Status: BLOCKED/PARTIAL

This document records a handoff contract. It does not prove that six web Dot agents ran or that any specific model tier was selected.

## Role contract

| Role | Input and output | Hard acceptance gate |
|---|---|---|
| D1 provenance/import | dataset URL, corpus commit, CC BY 4.0 license, utterance/dialogue/speaker hashes, parser hash | no missing license or source hash |
| D2 split/closure | person hash, dialogue event root, source and paraphrase clusters, cross-media closure, split hash | no identity or cluster crosses train/calibration/holdout |
| D3 runtime | RuntimeLock, code SHA, Python/platform, dependency snapshot hash, dirty flag | LOCKED runtime with all hashes |
| D4 seed | ordered SeedRecord rows, shared exogenous stream, arm-specific streams, seed ledger hash | derived seeds reproduce and no stream reuse |
| D5 budget | four-arm allocation and actual vectors for reads, checks, writes, recovery, tokens, wall time and memory | actual is within allocation and cost components are present |
| D6 replay | exact same-implementation replay and independent implementation comparison | exact hash matches, metadata matches and all registered tolerances pass |

Each role must return batch_id, role_id, status, evidence_hash, model_status, and next_action.

## Model and transfer status

The controlling conversation cannot inspect the Edge Dot model selector or its backend execution field. If the native page does not expose a verified model field, write model_status=TRANSFERRED_UNVERIFIED. Do not replace this with a prompt claim such as 6.2 Astra Ultra. The Max page must record native recipient selection and its own independent acceptance. A transferred task is not evidence that a Dot ran.

## CaSiNo import semantics

The public CaSiNo corpus is useful for dialogue behavior and licensed personality measurements. Ordinary observations do not contain randomized memory access or freeze interventions. Therefore imported rows use label_status=observed_future and leave utility_execute, utility_skip, utility_keep, utility_omit, and utility_restore empty. They cannot be promoted to paired counterfactual labels.

A schema fixture may contain five branch utilities for validator tests only. It must set synthetic_fixture=true, use a separate run identifier, and never mix with public observations or private materials.

## Promotion rule

The six-role handoff remains BLOCKED/PARTIAL if any model field is unverified, if a role lacks an evidence hash, if public observations are mislabeled as paired counterfactuals, or if runtime, seed, budget, replay, split, or license evidence is missing.
