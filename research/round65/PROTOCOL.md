# R65 | Separating the value of the base from a repair policy

**PARTIAL / BLOCKED.** [R64](../round64/README.md) found that a secondary memory
intervention can make fewer people worse off while worsening the upper tail.
Here we compare the *unmodified base forecasters*. They predict for everyone.
There is no secondary adjustment, no fixed-seat experiment and no zero-dose
substitution for a pass on the R64 repair gates. Those remain failed.

## Lock and data

Use the [IEA TIMSS 2023 Longitudinal database](https://www.iea.nl/data-tools/repository/timsslongitudinal)
for grades 4–5 under the public research conditions (© 2026 IEA).
Italy as in [R63](../round63/PROTOCOL.md) provides the training and
development panels. R63 Sweden and R64 Jordan/Slovenia are known, excluded
from all R65 independent tests. Before the lock we checked new data file
hashes, structure, identifiers and survey support. R frames are held by
the research team and materialized in full. Do not score before locking code.

| Test | Member | Roster | Schools | Zones | SHA256 |
|---|---|---:|---:|---:|---|
| Georgia | asageom8l.rdata | 4491 | 156 | 79 | 0049d0e3f77c1963a84aa5cc424275a79aaff007d14d7ce5ee5a7dd5ed524ced |
| Republic of Korea | asakorm8l.rdata | 4507 | 156 | 78 | b55c3242aaf6b4a3d4a78a112c8e6db7ee837f909459ab02d66dc1c407c5f5ad |

Apply the R63 two-reader filter on the same 140 comparable four-option
multiple choice questions. Use country-scoped hashes only for alignment.
A pupil enters on any valid 2024 response. Carry 2023 responses including
an empty history. Use workbook order, reveal each answer after the current
forecast, never pass a total future length to a decision. No school ID,
student ID, survey weight, country, future ability estimate or grade outcome
as a predictor. Keep attrition and design-weighted sensitivity separate.
Countries, schools and students are new. The item bank is shared and
the within-wave order and feedback are simulated.

## Candidate and reference models

Freeze the cheap residual model as the only candidate. The 2,614 Italian
fit pupils supply item priors, item intercepts and three linear residual
slopes. Sum previous evidence for person, subject and nested topic with
old to new mass 5:8. Shrink by the equivalent of 8/4/2 new observations,
scale by four times the historical item Bernoulli variance and clip to
[.01,.99]. Cache denominator multipliers only. Dense and sparse scoring
must agree. The two other Italian folds (1,726 pupils) were used during
development. 54 student variants were explored, along with six early
switch comparisons and one distilled projection. No adjustment for this
search is made on development. It cannot count as confirmation.

Compare the unmodified fast predictor against (i) the R63 base,
(ii) matching the teacher via residual projection on the first eight
predictions, (iii) using that teacher for the first eight and then
switching, (iv) item-intercept history logistic regression, (v) calibrated
two-answer window, (vi) EMA, (vii) equal logistic-window mix, (viii) full
feedback dynamic Q. Use R64 accelerated references. Charge teacher fitting
to both teacher-dependent candidates. Separate freeze of fitted hashes
before scoring. The nine clocks and outputs must be reproducible.
No later winner may replace the designated fast candidate.

## Failure criteria

Evaluate separately for each country. Equal pupil mean Brier is primary.
Use the R49 family of eight contrasts with 2,000 complete-school bootstrap
draws and seeds 65001/65002. Require every corresponding R63 mean, maximum,
upper-tail, paired worst 5%, harm fraction, school parity and leave-one-school
gate. The common cumulative .008 absolute veto applies at every prefix
against the R63 base, logistic and window. Keep a separate descriptive
scorecard for prediction plus process gates where absolute safety fails.
For short history (0–4 prior responses) additionally require no positive
mean gap, harm at most .50 and paired worst 5% at most .01 against R63 base
and logistic. Report zero history as a separate panel. No claim in either
country if the corresponding gates do not pass.

Compare paired process charges and median CPU for service and fit-plus-service.
Use R50 rules, R54 workers, three rotations 0/4/8 for each phase in nine-arm
order fast/base/distill/hard/logit/window/ema/equal/dynamic_q. Include
compilation, training where applicable, private packet loading and output.
No replacement of unfavorable trial timings. Exclude raw data conversion,
hyperparameter search and deployment overhead from process decisions.

## Mechanism checks

Mask topic, both subject and topic, then all personal residuals without
retraining. Stratify by prior length and first eight vs later steps. In
particular, compare the full representation with the subject-only prefix
of levels under school, item and cross-classified perturbations of fixed
losses. These are exploratory and not a second independent test. Check
mathematical compatibility of simultaneous per-person limits under both
possible outcomes. Describe uncertainty from unscored pupils and shared
questions, never impute an unobserved answer as a failure. Keep R64
selection diagnostics and synthetic source-lineage experiments separate
from both new countries. No item content, microdata, keys or model weights
may be published.
