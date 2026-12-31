# Legal public-data import handoff

Status: PARTIAL. This document records an import path and source constraints. It does not claim that raw public files were downloaded into this repository.

## CaSiNo

The official Convokit documentation identifies CaSiNo as a CC BY 4.0 corpus with dialogue, speaker and outcome fields. It is suitable for conversation behavior and measurement checks. It has no randomized memory-access intervention, so imported rows are marked observed_future. They cannot be marked paired_future and cannot fill execute/skip utilities.

Official source: https://convokit.cornell.edu/documentation/casino-corpus.html

Recommended manifest fields are dataset URL, paper URL, license, corpus version, pseudonymous speaker hash, dialogue event root, utterance decision ID, reply-to hash, source and paraphrase clusters, ordinal position, preprocessing hash, input hash and split hash.

## CollegeMsg

The SNAP CollegeMsg source is an anonymized timestamped communication network. It is suitable for time-event and interaction checks. It has no text, personality labels or memory intervention. A sender event row may be imported as observed_future with a timestamp and event closure.

Official source: https://snap.stanford.edu/data/CollegeMsg.html

## ASSISTments

ASSISTments public data requires acceptance of the applicable terms of use. Student-level records must remain anonymous, must not be re-identified or redistributed, and potential identifying material must be reported. The importer must record the terms URL, access date, dataset version and file hash.

Official sources:

- https://www.etrialstestbed.org/data-sets/
- https://sites.google.com/site/assistmentsdata/termsofuseforusingdata

## Import rules

- Raw files stay in a controlled environment.
- GitHub receives only a de-identified manifest, irreversible hashes, parser version, license or terms identifier and code.
- Split closure applies to person, event root, source, paraphrase and cross-media event.
- Ordinary public logs are observed_future records.
- Paired_future requires a registered same-person intervention with both branches observed.
- Synthetic fixtures must carry synthetic_fixture=true and never mix with public observations.
- Missing consent, terms, timestamps, hashes, or closure evidence keeps the release BLOCKED/PARTIAL.
