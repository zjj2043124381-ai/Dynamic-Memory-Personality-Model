# R63 | Can a correction be repaired before the next memory is used?

**PARTIAL / BLOCKED.** Self-custody study. Prior R62 results and R63
synthetic failures are known. Before this registration we checked hashes,
metadata, categorical encodings in the manual, dimensions, ID coverage,
missingness and response availability by wave, not scored outcomes.
R data frames materialize whole columns. Freeze code and a private fit
fingerprint before decoding Swedish answer labels for testing.
No case, item key, questionnaire content or fitted weights to be published.

## New human panel

Use the [TIMSS 2023 Longitudinal public database](https://www.iea.nl/data-tools/repository/timsslongitudinal),
Grades 4–5 R archive, supplied by IEA. Fishbein, Taneva and Kowolik (2026),
*TIMSS 2023 Longitudinal User Guide for the International Database*,
pp. 1, 48–50, 67–68 and 74. Copyright © 2026 IEA. Research analysis only.

| Member | SHA256 |
| --- | --- |
| T23L_ItemInformation_G4-5.xlsx | 568954ab5b9155cbf0ee1f63f6cb934c0cb0905d568a17752489abae13b9b067 |
| asaitam8l.rdata | 0b8cc96021250c3953f3b74a1e3f04bf27a8559f2971e7b61f4783d02457509b |
| asaswem8l.rdata | a9bbf68307552dc615b560ddea9407a8f58f43df850955c3aab9a623e53aa759 |

Italy only for development. Order all 152 Italian schools by SHA256 of
UTF-8 R63|school|ITA| followed by decimal IDSCHOOL. First floor(60%)
for fitting, until floor(80%) for first direction calibration, remainder
for repair calibration. All 160 Swedish schools held out, including both
waves of their pupils. Never train or choose a threshold on Swedish rows.
No national weighting, causal, personality or school-ranking claim.
This is out-of-country and out-of-school transfer between waves, not an
unseen global item bank or a calendar holdout of all 2024 training responses.

Keep the 140 one-point four-option MC math/science items marked Yes for
scaling in workbook order. Map A–D to 1–4, ignore missing, invalid or
nonattempt codes, do not treat as wrong. Predict each valid 2024 attempt
given the pupil's valid 2023 history. Report inclusion and attrition.
Include zero-history cases. Do not use future availability, total target
count, elapsed times, demographics or school as features. Use IDs only for
splitting, matching, clustering and hash seats. Check repeated items.
Both readers must agree exactly, with country-prefixed IDs. Use all 2024
attempts for the frozen-wave track. In the sequential track predict in
workbook order and then reveal the answer. This is a controlled replay,
not actual within-test timing or observed teaching feedback.

## Primary decisions and precommitted failures

Two tracks must both succeed. A locked cross-year comparison of the new
base against a skill-history logistic model, a calibrated two-answer window,
an exponential trace and an equal mixture never reads same-year feedback.
The sequential track adds an online full-information Q mixture, first-stop
and adaptive corrections. The base combines fit-only item difficulty with
a shrunk deviation across personal history, content-specific residuals
and a separate recent state. A logistic comparator has its own fitted
item offsets and pooled, same-skill, count and recent features. No demographic
variables. Use the same allowed history in every arm. Each training pupil
contributes equal total weight to the fitted logistic objectives. The detailed
executable choices, including regularization, are locked on development only.
No neural architecture replication claim.

First forecasts use an independent seat hash SHA256 of R63|SWE| then
decimal IDSTUD. Lowest floor(n/4) keys across the eligible target panel,
identical initial recipients, fees, direction and dose in adaptive and
first-stop. Fee 30 micro-Brier per nonzero correction. Calibrate initial
residuals and error risk separately from returns. Candidate first doses
.0003 and .0006. Estimate future repair probability from shadow paths on
the Italian recovery fold, including those with no later opportunity.
A predeclared low-repairability group gets the smaller dose. Compare with
constant and permuted initial strength as diagnostics. Use no per-person
future lengths. After one mandatory idle forecast, only forecasts 3,5,7
can repair. Each opportunity has dose .00045. Require positive signed
excess over base, expected positive incremental gain and support. Test
incremental harm and severity, calibration on all initially harmed, count
those crossing to nonpositive, contrast a matched sign reversal, and report
unreachable cases. Reserve worst binary losses before use. Retain .0015
signed limit for return, .0035 cumulative positive nonrefundable excess
against both base and first-stop, plus all .008 absolute prefix vetoes.
First-stop returns to base after its first action. No ex-post target filling.

Use equal pupils after averaging their forecasts. Signed gaps are candidate
minus baseline. Preserve R61's seven paired sequential comparisons, complete
school resampling, 2,000 draws, seed 63001 and hash-independent school parity.
Frozen-wave comparisons use R49 on four pairs with seed 63002. Require
all raw and paid gains, simultaneous upper mean <0, upper absolute worst-5%
difference <=.001, upper paired worst-5% <=.01, upper harm fraction <.50,
no larger maximum, both parity banks improving and no school deletion reversal.
The adaptive test additionally requires both directions and exact roster,
nonempty repairs, lower incidence and paired tail vs first-stop (gaps to
common base), no higher maximum for both full panel and recipients, and
no prefix breach even when inherited. No joint claim if either track fails.
Each track uses R50 process pricing with the R54 worker, three rotated fresh
runs per arm in both training plus service and service-only phases, same
packet and no favourable rerun substitution. No strict win from means alone.
Cost of converting raw country files and administrative overhead is out of
scope. Archive aggregate receipts only. Uncontrolled external load and
unmeasured deployment costs remain limitations.

## Secondary checks

Evaluate cold start (0–4 valid prior-year responses), no history, exposure
to prior-year subject/topic, no-access vs same-school history mismatching,
and previously seen vs new items per person. Attribute risk reductions to
dose vs selection with same-mass permutation controls. The workbook supplies
item metadata, so this human panel alone cannot validate unknown semantic
keys. Keep [the separate synthetic index test](INDEX_PROTOCOL.md), any
composite-key follow-up and exact small opportunity trees separate. No
substitution of synthetic evidence for prospective human validation.
