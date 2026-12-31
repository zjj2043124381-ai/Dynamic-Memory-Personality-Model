# Real person-level ledger status

Status: BLOCKED/PARTIAL

## Why no real counterfactual ledger was generated

The repository contains source code, tests, reports, and protocol documents. It does not contain an authorized person-level raw event table, a randomized memory-access or freeze intervention, or a same-person paired future outcome table. Ordinary behavioral logs expose only the action that occurred. They do not identify both U_execute and U_skip for the same decision.

Creating rows with invented utilities or copying aggregate report numbers into person-level records would create false evidence. No such rows were generated.

## Evidence required before export

The controlled data environment must provide:

- consent or license version and withdrawal terms
- one row per person, decision, event root, source cluster, paraphrase cluster, and media closure
- decision, availability, and label-end timestamps
- randomized or otherwise identified same-person intervention branches
- raw execute, skip, keep, omit, and restore outcomes
- service outcome within a frozen horizon H
- input, split, code, runtime, seed, budget, and result hashes
- a locked command and dependency snapshot
- an independent replay output and second implementation output

## Export sequence

1. Freeze the source version, consent scope, withdrawal state, utility and cost units.
2. Build the person/event/source/paraphrase/media split manifest.
3. Create a RuntimeLock and ordered SeedRecord ledger.
4. Generate same-person paired branches using a shared exogenous stream.
5. Write CounterfactualRecord rows without aggregating away person-level vectors.
6. Write four-arm BudgetRecord rows with allocation and actual usage.
7. Run exact replay twice and compare the independent implementation with pre-registered tolerances.
8. Only then compute person-clustered summaries and simultaneous safety gates.

The standard-library modules in dmpm implement schema and failure checks for this sequence. They do not fabricate missing observations.

## Public-data boundary

ASSISTments, CollegeMsg, and CaSiNo can support separate public-data or conversation-behavior analyses under their licenses and terms. They do not automatically supply persistent-personality labels or randomized memory interventions. Raw private books, diaries, audio, and video must remain in a controlled environment. GitHub should receive only a de-identified manifest, irreversible hashes, processing versions, consent or license identifiers, and reproducible code.

## Promotion rule

The status may move from BLOCKED/PARTIAL only after the complete person-level ledger, locked runtime, seed and budget ledgers, exact replay, independent comparison, raw coverage matrix, and worst-person/service uncertainty gates are independently verified.
