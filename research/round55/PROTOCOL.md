# R55 | Test a proposed correction before it can change a forecast

**PARTIAL / BLOCKED.** Registration before deriving performance labels. Files,
column layout, timestamps, de-identified roster and sequence support inspected.
No third-party custody. Freeze code, fitted values and tariffs before opening
the held-out school scores. No claims about causal human interventions.

## Population, observation unit and split

[Smart Learning Partner, Beijing Normal University](https://aic-fe.bnu.edu.cn/en/data/index.html)
([Lu et al., ICCE 2021](https://aic-fe.bnu.edu.cn/fj/2021-ICCE-SLP.pdf)).
Use only student and school keys and seven online unit exports in this order:
bio, chi (chemistry), eng, geo, his, mat, phy. Exclude unlisted schools. Order the
32 schools by decreasing count of students with at least ten distinct access
minutes, breaking ties by ascending hex SHA256 of R55| plus school key.
Zero-based ranks modulo four 1 fit, 2 calibrate, 0 and 3 test. No school or
student overlap. Sampling uses unlabeled duration support. New schools within
one study, no claim of a separate data collection or random schools.

Group by student and system access minute. For each subject, exam and question
key, average valid earned/full ratios (positive denominator, ratio in [0,1]).
Average keys equally. Ignore minutes with no valid ratio. Threshold at >=0.70.
Retain all observed minutes from the second onward, conditional on access.
At prediction time know only previous outcomes, elapsed time, current subject
(mixed if multiple) and previous access metadata. Do not use current question
counts, exam identity, final length, demographics or labels. Read one outcome
after prediction, available at the next event by assumption. Also stress delayed
feedback by forbidding same-day updates. Access order need not be completion
order. Measure recorded performance, without interpreting absence as failure.

## Frozen contrasts

Predict with fast and slow traces. Compare equal fusion, fitted multivariate
logistic regression, a dynamic full-information tabular Q learner, a short
window, and the constrained center alone. Train the logistic head on fit
schools. Derive direction-specific conditional help and harm using calibration
schools only. Score both hypothetical signed corrections after outcomes mature,
even when the policy abstains. The first shadow update cannot affect its own
forecast. Charge 5 micro-Brier for every simulated pair, including the first
and every abstention. Charge an additional 25 per accepted movement of +/-0.004.
Report gross and net effects, break-even prices, fast/slow disagreement,
observed harms and missed opportunities. Include fast only, slow only, and
no shadow confirmation controls. Separate matched dose sign selection from
allocation by testing both signs at identical eligible times.

For fixed and logistic anchors find the smallest possible maximum excess Brier
over both labels and anchors. If the 0.008 cap is impossible, return the
minimax point, flag it and count its excess. No action can relax this cap.
In feasible regions use the minimax center as no-action comparator and
certify both labels for every actual action including all fees. Report
infeasibility, fallback breaches, and failures against either raw anchor.
No deleting infeasible people or silently substituting a nearer anchor.

## Acceptance

Mean within person then equal people. Co-required long-history panel starts
at observation ten, with the same evolving state. For each panel use R49
simultaneous 95% one-sided bounds within that panel across all registered
comparisons and four endpoints, 2,000 whole-school bootstrap draws, seeds
55001 and 55002. Require raw and charged improvement, charged upper bounds
mean <0, marginal worst 5% CVaR gap <=.001, paired worst 5% <=.01, harmed
fraction <.50, no increase in maximum loss, favorable school-equal and every
leave-one-school-out mean. Also require both directions in multiple test
schools, no absolute cap breaches, at least 5% of people reached and at least
one fast/slow conflict at a two-way safe decision. Report long histories
separately even if eligible schools are few. No inference on unobserved visits.

Same packets, no test retuning, no padding. R50 three rotations each for
service and fit plus service. Each paired bill and the median CPU must not
exceed each comparator in either phase. Include all meter limits. Separately
describe preprocessing and non-worker overhead. A missed gate blocks any
strict-budget victory. Publish code and aggregate results only. All new rules
after opening school outcomes are exploratory.
