# R58 | Can a bounded correction recover after an early loss?

**PARTIAL / BLOCKED.** Register before fitting or computing evaluation outcomes.
Only source documentation, hashes, schema, missingness, IDs and sequence support
inspected. Freeze exact executable and learned tables before test scoring. Self
custody. No external escrow. No revision of the primary on the test data.

## Transfer and unit

Use a fresh domain of human decisions and performance, not an academic grade.
Predict whether a player makes at least one three-point field goal in their
next recorded college basketball appearance with >=1 reported minute. This is
conditional on participation, not a pregame prediction of minutes or a causal
intervention. No inference about traits, cognition or real harm to a person.

Source: hoopR.mbb authors, ESPN-derived men's college
[player box scores](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_mens_college_basketball_player_boxscores),
[documentation](https://github.com/sportsdataverse/hoopR-mbb-data/blob/main/docs/datasets/player_box.md),
[CC BY 4.0](https://github.com/sportsdataverse/hoopR-mbb-data/blob/main/LICENSE.md).
Transform to anonymized school-team blocks and binary histories locally. Publish
only code, digests and aggregates. Use seasons by ending year.

| file in release | private name | SHA-256 |
| --- | --- | --- |
| player_box_2018.csv | past.csv | b348aee83a76f9b8d39e7abe00ab16d98dbf518390309107e35dacbaff0f111f |
| player_box_2024.csv | box.csv | bc87b30a6cdca4918892b61cf887381d6a28ac893f7f150ce22f26baf57ea4b9 |

Keep records with decimal athlete, team and game IDs. Exclude multi-team athletes
within season. Require at least 15 distinct listed game dates per team to avoid
labeling a school's one-off coverage as short participation. SHA256 of ASCII
R58| plus numeric team ID as a big-endian integer modulo 5 assigns 2018 buckets
0,1 to fit and 2 to calibration, 2024 buckets 3,4 to test. Exclude any test
athlete ID listed anywhere in 2018. Observations are at the school-team level,
not a verified campus registry. Opponents may interact. Keep did_not_play
false and minutes >=1. Per player and date take the lowest numeric game ID,
first physical occurrence on ties. Require at least two retained dates. Start
prediction after one, no truncation. Only home indicator and past binary outcomes
are visible. No names, current usage statistics, future length or team features.

Co-primary panels: all eligible athletes and those with exactly 2–9 qualifying
dates over the entire observed season. Count exclusions including singletons.
Short trajectories are observed, not truncated long ones. Duration is an
evaluation stratum only and does not establish a career start or dropout.
Also show first eight predictions of all athletes separately.

## Model and safety

Rebuild the base as a finite mixture of stable hit propensities learned on fit
histories. Precompute the posterior predictive probability from the prefix
length and success count. A fast memory of the recent three events proposes
a direction relative to the slow posterior. The personal budget tracks signed
cumulative excess over this new base with settled gains funding recovery.
Bound each prefix under either next outcome at .008 inclusive of fees. No
joint safety guarantee against other anchors. First two forecasts equal the
new base without charges. Fixed three-forecast blocks starting at forecast
three. No future length at entry.

For the same first signed intervention compare exit after one, holding the
direction for up to three, and reselecting direction from each updated prefix.
Only calibration people supply labels. Missing future slots contribute zero.
Estimate positive gain mass, loss probability and conditional severity per
strategy and dose with directional shrinkage. Include 25 micro-Brier per move
and 5 per paid block query. Use the largest affordable dose in .003, .0015,
.00075 on entry, retreat to a smaller affordable dose during continuation or
exit if necessary. The initial direction and dose are common. Recovery cannot
borrow any unsettled gain. Freeze compiled admission and valuation before test.
Test cheap exclusion of weak proposals, the effect of probe charges and
full-dose-only admission. Distinguish a replay of branches at a common account
from independently evolving policies. No observed outcome is changed.

## Competition

Same histories and outcome timing for calibrated five-event window, logistic
regression, slow base, exponential forgetting, fixed equal fusion and dynamic
full-information Q. Logistic regression includes personal history, window,
recency and home context. No forced budget burning. Charge real process units
separately from simulated Brier fees. Use R50 paired process receipts on the
whole deployment cohort in three rotations for both service and fit plus
service. Require every paired unit charge and median CPU no greater, with all
caps respected in both phases. Short-stratum execution cost alone and full
upstream lifecycle remain uncertified.

Weight people equally after averaging within each athlete. R49 simultaneous
one-sided 95% upper bounds over six comparisons and four endpoints per panel,
resampling entire school-team blocks 2,000 times with seeds 58001 and 58002.
Use even/odd ordinal school strata only for stability. Require raw improvement,
charged upper mean gap <0, upper marginal worst 5% difference <=.001, upper
paired worst 5% <=.01, harmed upper fraction <.50, no increase in maximum,
both strata improving and improvement after dropping any one team. Require
both signs, at least 5% recipient coverage per panel, free cold protection,
no risk breaches and both process gates. Any failed requirement blocks a win.
Test all controls as diagnostics only. Keep BLOCKED / PARTIAL.
