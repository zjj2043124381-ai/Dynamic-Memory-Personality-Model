# R56 | When does memory earn a veto?

**PARTIAL / BLOCKED.** Register before extracting held-out correctness. Source
schema, timestamps available, file hashes and support by unlabeled identifiers
were checked. Researcher-controlled isolation, no third-party escrow.

## Data boundary

Acknowledge ASSISTments TestBed and [Feng, Heffernan & Koedinger](https://doi.org/10.1007/s11257-009-9063-7).
Follow the [terms](https://sites.google.com/site/assistmentsdata/termsofuseforusingdata).
No record sharing, participant lookup, answer text or attribution of personality.

* Develop on [2009–10 Skill Builder, collapsed correction](https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010).
  Assign schools with integer ID divisible by three to calibration, others to
  fitting. First 48 qualifying events per pupil. Prior exposure is allowed here.
* Evaluate on the separate [Non Skill-Builder export](https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/non-skill-builder-data-2009-10).
  Exclude any school, student, problem **or template** ID found anywhere in either
  the development export or [R47's 2012–13 export](https://sites.google.com/site/assistmentsdata/datasets/2012-13-school-data-with-affect).
  Keep the exclusion even for context and even if the older row was never scored.
  Four separate integer namespaces. This is an ID holdout within one platform.
  No assumption of independent identities or semantically novel content across releases.
* Use original problems, excluding open_response, positive school, user, problem,
  template and order IDs. Require binary first correctness. Sort numerically by
  school, student, then order. Fail on duplicate orders within a pupil or
  cross-school assignment. Keep all test sequences of length at least two.
  No topic, item or school predictors. Compress retained order to ordinal steps.
  Predict from step two. Long panel begins at step ten without a reset.
  Unlabeled support 170 people in 21 schools, 1,914 forecasts, long panel 78
  people in eight schools. Results conditional on this highly selective filter.

## Decision before feedback

R55 heads and direction-specific calibration, refit on the above development
partition. One common history with dummy subject zero. Fixed equal fusion,
joint logistic, dynamic full-information Q, five-write window and unchanged
minimax center are the five primary references. Report all arms, no retuning.
From calibration estimate positive gain mass minus error probability times
conditional damage for both directions. Require positive value after fees.
Either sign moves .004 at a price of .000025. A paired virtual probe costs
.000005, including abstention. Deny a probe if it cannot fit the account or
no direction is safe against both raw anchors. Never erase an infeasible event.
Require worst charged excess <=.008 over each raw anchor at each action.
Count unavoidable fallback breaches separately and fail the absolute gate.

Reserve each accepted movement's worst possible excess relative to the free
center plus fees until feedback, then replace it with realized signed excess.
Allow gains to replenish the .008 individual cumulative ceiling. Check every
prefix. An unaffordable action leaves only the affordable probe fee. No future
labels or other pupils' gains can fund a decision. Publish unpaid pending counts,
peak reserve, breaches, direction-specific errors and costs.

Start with calibrated actions. Once two paid probes have been written,
veto a direction unless .35 fast + .65 slow virtual gain is positive
(EMA rates .55 and .09). Compare immediate veto, never veto, thresholds 1
and 4, fast only, slow only and no personal cap. No override of a negative
prior. For attribution replay a common probe stream with no personal cap,
report common-recipient harms and isolate fees. Use separate synthetic
matched-action timing tests, including forced actions. No matched human
timing claim from a contrast that changes the number of interventions.

No observed write timestamps. Primary feedback and write at event end, first
usable at the next step. Stress simulated feedback delay [3,0,1,0] and extra
write delay [0,2,0,1] cyclically by zero-based event. Report feedback-only,
write-only and combined. Settle after feedback and update traces after writes,
both strictly before the decision. Ties in event order. Report outstanding
items at the last event end. Evaluate observed outcomes offline even if not
yet readable by the decision maker.

## Evidence gates

R49 joint one-sided 95% bounds on charged differences within each panel over
five contrasts and four endpoints, 2,000 whole-school bootstrap repetitions,
seeds 56001 and 56002. Equal people after averaging within pupil. Require
raw improvement, charged upper mean <0, marginal worst 5% CVaR upper gap <=.001,
paired worst 5% upper <=.01, harmed upper <.50, no higher maximum, favorable
school-equal and every leave-school-out mean. Require both directions in
multiple schools, >=5% recipient coverage, at least one mature veto, no
cumulative or absolute safety breaches. Both panels required. Small-sample
bootstrap limits are descriptive. Never turn an exploratory win into a pass.

R50 meter, three rotations each of service and fit plus service, identical
inputs and no padding. Require cap compliance, every paired bill and median
CPU no higher in either phase vs each reference. Preprocessing, transport and
upstream collection outside worker bills remain unresolved lifecycle costs.
Freeze executable and fitted parameters before test scoring. Publish only
code, aggregates and checksums. No model-release, causal or strict-cost claim.
