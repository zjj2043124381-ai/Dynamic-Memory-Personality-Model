# R66 | What if the question identity and topic key are both missing?

**PARTIAL / BLOCKED.** This registration covers the human panel. The
[separate synthetic test](KEY_PROTOCOL.md) has already been scored. Its
source-consent and error dependence assumptions do not identify effects on
real people. Neither the control variables nor a successful hash match are
evidence of model generalization.

## Sources and scope

Use [IEA TIMSS 2023 Longitudinal public files](https://www.iea.nl/data-tools/repository/timsslongitudinal),
grades 4–5 (© 2026 IEA). Respect the original terms. Use the R63 Italian
source and workbook with the checksums specified in [R63](../round63/PROTOCOL.md).
R66 is a new split on an already studied item bank. Previous rounds included
other pupils on some of these topics. The new target countries are unused.
Before scoring, check design IDs, dimensions, sources and country codes only.
Whole R frames materialize to inspect the controls. Self-custody, no third party.

| Country | File | Roster | Schools | JK zones | SHA256 |
|---|---|---:|---:|---:|---|
| North Macedonia | asamkdm8l.rdata | 4866 | 150 | 87 | a8f33e0ee65aa99b15cc5af11c954581ca76487c6f2151b3940245669ee5838a |
| Montenegro | asamnem8l.rdata | 4559 | 141 | 125 | b6146478322aa416e0e15cf09e2b1bd4588e0d824b302867ef12c6cb943d8794 |

## Input isolation

R63 catalog positions are used only in trusted input preparation.
Select a family if the first byte of SHA256 on the ASCII token
R66|topic|<subject>|<topic> modulo 4 is zero. This gives 4/19 topic
families, 20/140 questions, five visible keys with multiplicities
12/3/3/1/1. Use exactly this assignment. The filter is global across
countries, people and years. The R63 source packet includes only pupils
with any valid second-wave response. Within that frame, train on Italy's
fit schools only. Drop every held family from both years of training.
Use only allowed 2023 history for held people, no 2024 updates. Forecast
only 2024 answers in the held families, skipping pupils with no such
valid answer. Never fill an omitted or not administered item as wrong.

Every method gets the current subject, domain, a constant unknown topic
and cognitive category. Never supply a question ID, true topic, sequence
position, target length, survey weight, country, school, pupil, current
answer, assigned booklet or any later answers as model features. History
uses the same visible representation. Equal input keys give identical
predictions within a pupil. Exact keys can have multiple meanings. Two
keys are unique among test items by construction. Repeat the analysis
after dropping singleton keys. No claim that all keys are truly novel,
or that this is a text-based retrieval or neural architecture benchmark.

## Test and stop rules

The only primary candidate reads up to five residual aggregates. Compare
an equally informed regularized logistic head, pooled personal memory,
subject-level backoff, exact-alias-only and equal pooling. Keep the
registered shrinkages 8,4,3,3,2. Estimate intercepts on allowed training
keys only. No retuning in either target region. Italian validation of
1,718 pupils and 4,804 targets has already informed the design. Preserve
known failure cases rather than promoting an alternative after scoring.

Average Brier within pupil then give equal weight to each observed pupil.
Use 2,000 whole-school draws, seeds 66001 for MKD and 66002 for MNE,
one R49 simultaneous family for the five contrasts within each country.
Require lower mean and simultaneous upper mean below zero, upper absolute
tail difference at most .001, paired upper 5% at most .01, upper fraction
harmed below .50, no larger maximum, improvement in both school parity
banks and no school deletion reversal. Additionally report the full .008
cumulative prefix veto versus logistic, pooled and subject throughout the
registered workbook order. For zero to four nonheld history answers require
no positive mean difference, paired upper 5% point estimate at most .01
and at most half harmed versus pooled and logistic. A missing short domain
fails. Retain R64 and R65 failures. This panel does not retest secondary
repair. No pooling across countries to rescue a failed comparison.

Use three R50/R54 fresh trials in service and fit plus service on identical
projected inputs. Both phases must pass all paired prices, caps and CPU
medians. Rotation offsets 0,4,2 across the six arms in code order. The
preparation of the input projections is excluded for all arms. The common
read limit is five aggregate cells per forecast. Report actual algorithm
differences. A lookup bound does not equal physical cost.

## Mechanism diagnostics only

Compute the empirical label-informed floor for predicting a single value per
person and visible key. Count distinct keys, repetitions and conflicting
targets. This optimistic floor cannot be used for fitting. Compare channel
masking, removal of personal history, rotating other pupils' histories within
schools, same-length rotation and merging cognitive labels followed by one
refit. Include no-singleton and repeated-key subsets. Preserve survey weights
and JKREP for uncertainty sensitivity on scorable support. These secondary
summaries cannot override the common prediction, safety and spending gates.
No respondent records, survey IDs, fitted vectors or item keys in the archive.
