# R75 | Personal evidence transfer with no matching item numbers

**PARTIAL / BLOCKED** · Prospective evaluation on three unused human samples.
This is masked item prediction on existing student records, not online
feedback or a trial on people. The target year precedes model training data.

## Question and data lineage

Can an individual projection of two subject histories outperform a sensible
default when a fine key was never seen in training? A key is the tuple of
subject, subject-specific content domain and cognitive domain. A topic is
not given. New item identities, new combinations and new pupils are three
distinct holdouts. Motivation includes [text and history as indices](https://arxiv.org/abs/2610.41883),
[matched history comparisons](https://arxiv.org/abs/2611.32489),
[cold-start replication](https://arxiv.org/abs/2606.11004)
and [difficulty-aware knowledge tracing](https://arxiv.org/abs/2007.12324).
We do not train a language model, expose item labels to the predictor or
infer human memory causally.

Use the [R68 training projection](../round68/PROTOCOL.md) of Italian
TIMSS 2023 Longitudinal grades 4–5 only. 2,614 fit pupils. Known diagnostics
used 1,726 Italian calibration pupils and six dependent leave-domain-out
refits. The original logistic default for unfamiliar keys explains much of
the development gap. See [development.json](development.json). All 11
heads and the independent replay are frozen with this file. Canonical
model table (without trailing LF) has SHA256
`85513c4765be7e484eb7f4fee723208043d8a898a33219d9f468e48c03f160d8`.
No fitted values released.

Use [IEA TIMSS 2019 grade 8 public-use data](https://doi.org/10.58150/IEA_TIMSS_2019_G8),
[database and files](https://timss2019.org/international-database/),
[2019 guide, chapter 2](https://timss2019.org/international-database/downloads/TIMSS-2019-User-Guide-for-the-International-Database-2nd-Ed.pdf)
and [TIMSS 2023 item information](https://timss2023.org/data/). Credit IEA
and the participating education systems. Public analysis files only.
Do not redistribute raw records, test materials, answer keys, or identifiers.

Files downloaded and loaded before this registration to verify hashes, layouts,
survey fields and presence by mode. No correctness labels decoded or model
scores run for these countries. The sizes are design support before scoring.
Keep all eligible pupils, even if a proposed method cannot help.

| School system | Mode | ID | Full roster | Schools | JK zones | Raw SAS member SHA256 |
|---|---|---:|---:|---:|---:|---|
| Finland | electronic | 246 | 4874 | 154 | 75 | 558ede16af347e4bb67d4ce3d85c8d6269c4ded6130e35cfeb250dc2eff7afa1 |
| Chile | electronic | 152 | 4115 | 164 | 75 | 5e05782defa35e136cfddf71ff81cd592e3feedaa5ad89b23365a89c2e5e232d |
| Japan | paper | 392 | 4446 | 142 | 72 | c4e686686866bc90cb325b2dda3e79ad49cd95e8899100824d258b80e2d6a6d6 |

Extract the corresponding bsa{fin,chl,jpn}m7.sas7bdat members of
[T19 G8 SAS](https://timss2019.org/international-database/downloads/T19_G8_SAS%20Data.zip).
Save the unchanged public [item zip](https://timss2019.org/international-database/downloads/T19_G8_Item%20Information.zip)
as t19_Item.zip (SHA256 3cb4b133baea9f4bcc40be4e8852485e3988fd8e84547913fe8537da279a4c06),
[code zip](https://timss2019.org/international-database/downloads/T19_G8_Codebooks.zip)
as t19_Code.zip (e0795d73503f0bfb16696caa5b0420ed45a41a45f3eeaf5046c5ba2327fb4a06).
In addition to R68 inputs require both 2023 regular item workbooks
T23_ItemInformation_G4.xlsx and T23_ItemInformation_G8.xlsx.

## Pre-outcome partition

1. Exclude every item whose digit sequence occurs anywhere in the
   regular 2023 grade 4 or 8 item sheets or either ID column in the
   R68 longitudinal workbooks. This conservative screen removes matching
   subparts, mode variants and incidental collisions. It cannot rule out
   similar wording or concepts with a new numeric code. Prior 2023 grade 8
   regular items were not counted as fresh because all 131 eligible IDs
   matched R68. No participant data from those regular 2023 countries used.
2. In MAT then SCI sheet order, require grade 8, math/science, scaling Yes,
   one point, MC with four options, and a unique BSAM7 variable. Read the
   electronic workbook for FIN/CHL and paper for JPN. 91/92 eligible
   variables in 87 numeric families per mode. Assign a whole family by the
   parity of the first byte of SHA256 of ASCII r75| followed by the digits.
   Even is history, odd is target. Both modes have 45 target items (14
   supported, 31 unseen by name). The history has 46/47 items.
3. Use only valid responses 1–4. Match A–D in order. Omitted, unassigned
   and unreached responses are not incorrect. Keep people with at least
   one valid target, including cold and short histories. Do not additionally
   filter by weights, prediction quality, arm, intervention or support.
   No future-length or label feedback. Only the two lists of anonymous
   keys and historical correctness reach the forecasting interface.
   Conceal item IDs, keys to answers, country, mode, school, person,
   booklet, survey weight and test labels. Use R68 strict category naming.
   Independent implementations must agree on the input ordering and
   correctness projection. No behavioral timing inference from sheet order.
4. These are new systems and people for this line of experiments. The two
   modes share many item families. Country and format are confounded. No
   representative population inference. This is a reverse-calendar transfer
   and a within-assessment masking experiment, not prospective improvement.

## One candidate, ten fixed comparisons

Primary **known** from [student.py](student.py). Estimate shrinkage from
fit-only subject means, between-subject covariance, repeated-alias and
distinct-alias moments. Add only a shrunken seen-key correction. No fine
intercept on a new combination. Compare student (no key offsets), own
(no cross-subject borrowing), iid (no repeated-alias discount), flat
(one shared residual), reserve, original memory, logistic regression,
logit_center (same regression with within-subject prior and offset
fallbacks), personal pooled and subject. All receive identical raw packets.
Other than known vs student on unseen cells, differences include separate
training and must not be attributed solely to an isolated memory read.

Same [R68 runtime](../round68/MODEL_LOCK.md) and R66 paired R50 meter.
Three trials per phase and arm with start positions 0/4/8. Include fitting
in full, and charge serving separately. Do not average away a failing trial,
repeat a recorded measurement or omit a comparator. No common import,
research search, hardware transfer or production-equivalence claim.
Freeze executable projection, estimates and gate implementation in another
commit before decoding target correctness.

Equal pupil mean Brier within country. School-level simultaneous bootstrap
with 2,000 draws over all ten comparisons, seeds FIN 75001, CHL 75002,
JPN 75003. Preserve R66 mean and simultaneous upper below zero, paired
worst 5% upper at most .01, marginal tail difference upper at most .001,
harm probability upper below .5, maximum, both school parity splits and
school deletion checks. Preserve R68 conflict condition vs memory and short
gate vs logistic and pooled. Add the short gate against centered logistic.
Require all observed cumulative prefixes within .008 relative to memory,
logistic and pooled, including fallback. Check both resource phases.
No success unless all gates pass in every panel. Require zero changes
known vs student on unseen keys. Averages and implementation wins alone
cannot override a veto.

Record per-mode support, design-weighted diagnostics, real cold (zero)
and short (at most four) history counts, current subject and opposite
subject only, unseen vs seen queries scored within person, identical
prediction and independent numerical replay. Decompose defaulting to the
subject versus actual modeling via same-person contrasts. A post hoc
analysis may explore alternatives without replacing the locked candidate.
Only aggregates, public code and tests. No secure item content or keys.
