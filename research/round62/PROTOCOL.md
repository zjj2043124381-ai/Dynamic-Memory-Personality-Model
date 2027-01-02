# R62 | Which old answer deserves to change this prediction?

**PARTIAL / BLOCKED.** Self-custody registration. Only file identity, schema,
timestamps, non-outcome support and interleaving inspected in the new sample.
Commit the executable, development fingerprint and scoring rules separately
before reading new held-out answers for scoring. No unblinding of this cohort
for selection. Prior R61 outcomes and synthetic storage failures are known.

## Human test

[CAHLR pyBKT Cognitive Tutor example](https://github.com/CAHLR/pyBKT)
[ct.csv](https://raw.githubusercontent.com/CAHLR/pyBKT-examples/master/data/ct.csv)
SHA256 161e598a609ecdf829938f8453c15da445ca0c65558367e95ac9f412929b9e55.
587 pseudonymous learners, 16,857 rows. Assign by first SHA256 byte of UTF-8
R62| followed by Anon Student Id modulo five. 0,1 fit, 2 independent calibration,
3,4 held out. Split calibration by second byte parity, even for first, odd for
return. No school field, no school, calendar or item generalization claim.
Do not export rows, fitted weights, identifiers or person scores.

Sort by First Transaction Time then integer Row within person. At the first
transaction predict Correct First Attempt for every event after the first
(including ties). Current KC(Default) assumed known. Only earlier events
with Step End Time strictly before query can contribute outcomes. Index by
event time, never treat a late-arriving older fact as the newest event.
No duration, hint, opportunity, future length or problem outcome features.
Drop singletons from scoring. Test banks for simultaneous checks are the two
held-out hash buckets. Resample whole people, not events.

A–B–A requires a matured previous A with a different latest matured key B.
Conflict means the most recent matured A and B disagree. Long means at least
five matured intervening events. Report first conflict per person separately.
Compare one old A, latest B, previous A version where available, a calibrated
permission decision and no additional answer on identical slots. Include a
different-problem subset. Correct addressing and predicting the outcome are
different metrics. Repetition, inconsistency and lag are proxies, not evidence
that a true fact expired. Use exact known states for synthetic validity tests.

## Decision and control arms

Person-weighted regularized logistic base using skill and pooled recent history.
No old-key locator in the base. Compare a dedicated history-and-key logistic,
calibrated two-answer window, calibrated exponential trace, equal mixture of
logistic and window, and online full-feedback Q over these predictors.
Give every arm identical underlying data. Calibrate both directions and
two-label loss separately for first exposure and return on shadow forecasts.
Estimate conditional success using coarse bins shrunk to base and gate the
return on positive fee-inclusive value and estimated harm probability <= .45
with >=5 observations. Force the learned first direction at forecast 1 for
floor(n/4) learners ordered by independent hash of their ID. No other people
can return. First-stop shares this action then uses base. First dose .0012,
return .00045, each costs 30 micro-Brier. Require one intervening inactive
forecast, all previous outcomes settled and an A–B–A to return. Only repair
positive cumulative paid excess over base and reserve both outcomes within
.0015 at return. Enforce .0035 cumulative nonrefundable positive risk against
base and first-stop, and .008 signed prefix limits including logit and window.
Do not alter thresholds to fill slots. Use opposite signs on identical slots
as a diagnostic. No threshold search. No substitute winner.

Equal people after within-person means. Preserve R61 seven-comparison family,
2,000 whole-person draws (62001), simultaneous upper bounds and all raw, paid,
tail, incidence, maximum, parity, deletion, direction, coverage and safety
vetoes. Require fewer harmed and lower paired worst 5% excess versus base
than first-stop, no larger maximum, both full and reached. A tie or no return
does not pass. Require actual R50 service and full cost gates, three runs per
phase and arm, archived score and byte checks. No causal or deployment claim.

## Diagnostics, never substitutes

Reconstruct the 35 previously selected R61 PISA capped repairs. Fix slots,
people, doses and charges when reversing or randomizing direction (seed 62035
and exact per-person sign enumeration). Shuffle available proposal times
within person as a retrospective timing control, report cap violations.
First-stop has fewer actions. No new confirmatory claim from these outcomes.

Measure full scan, exact hierarchical lookup, bounded hash and recent state
on 128 synthetic keys, adding 0, 256 or 4096 unrelated keys, including changes,
expiry, withdrawals and delayed older versions. Separate builds, updates,
lookups, withdrawal, stale replay and rereads from accuracy. Report retained
object bytes separately. No physical deletion assurance or neural benchmarks.
