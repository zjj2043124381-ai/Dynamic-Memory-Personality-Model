# CaSiNo public observed ledger import

Status: **PARTIAL/BLOCKED**

## What was actually downloaded

- Source repository: https://github.com/kushalchawla/CaSiNo
- Paper: https://aclanthology.org/2021.naacl-main.254/
- License: CC BY 4.0
- Retrieval: 2026-12-31T12:40:49Z UTC
- Raw file: `data/casino.json` from the public repository, 4,300,019 bytes
- Raw SHA-256: `4f2c4560a0070906ed018c3f0766e35f8f8f31b36274ebf35b608621915744ab`

The raw file was downloaded into a temporary controlled staging directory, parsed, validated, and removed after the ledger was generated. Raw dialogue text is not committed here.

## Imported ledger

`dmpm.casino_import.import_casino` creates one `observed_future` row per utterance. It uses HMAC-SHA256 pseudonyms for person, dialogue, turn, and normalized-text clusters. The key is supplied out-of-band and is never written to the repository. Each row contains only hashes, ordinal availability, future-window boundary, and public outcome fields. It does not create `execute`, `skip`, `keep`, `omit`, or `restore` counterfactual utility labels.

`aggregate_person_dialogue` collapses the turn rows to one observed row per pseudonymous person × dialogue. The committed ledger contains:

- 14,297 turn rows processed
- 2,060 person × dialogue ledger rows
- 2,060 pseudonymous person×dialogue keys (not stable participants across dialogues)
- 1,030 dialogue roots
- `label_status=observed_future` for every row
- `synthetic_fixture=false` for every row
- raw dialogue text omitted

The four ledger parts are listed in `data/casino_observed/manifest.json`. Every part has a SHA-256 and the manifest includes the raw input hash, preprocessing hash and split hash.

## Interpretation boundary

CaSiNo is an observational negotiation corpus. It can support temporal prediction, person-cluster holdout and observed-outcome analysis. It does not contain a randomized memory-access, freeze or restore intervention. Therefore it cannot identify a true same-person `U_execute − U_skip`, cannot be labelled `paired_future`, and cannot establish persistent personality or consciousness. Any value-head or memory policy result using these rows must remain `BLOCKED/PARTIAL` until a registered same-person intervention supplies both branches.

The synthetic fixture remains separate in tests and is explicitly marked. It is only for schema and replay validation.

## Tests

- `python -B -m unittest discover -s tests -v` in isolated staging: **4 CaSiNo importer tests passed**, exit code 0.
- The earlier standard-library P0 subset remains **30 tests passed**. This does not imply that the full repository suite or the participant-level experiment passed.


The raw release exposes role-like speaker labels scoped to each dialogue rather than a stable cross-dialogue participant identifier. The importer therefore scopes HMAC person keys to dialogue. It must not be used to claim 846-person longitudinal identity or persistent personality.


