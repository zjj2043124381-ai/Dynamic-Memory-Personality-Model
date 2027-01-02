# R63 executable freeze | two clocks, two independent panels

**PARTIAL / BLOCKED** · [human protocol](PROTOCOL.md) at
[bfbe0f3](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/bfbe0f300627a8c31458f27319f76001cf3aa624)
· [retrieval protocol](INDEX_PROTOCOL.md)

This lock precedes Swedish test-label scoring. Public frames were materialized
for schema, IDs and availability. The developer can see the source and controls
this repository. No independent custody, preregistration service or clinical trial.

## Development-only choices

Italy has 4,340 included pupils. The 91/30/31 school split yields 2,614
training, 799 first-calibration and 927 return-calibration pupils. The 31
schools in the last split are reordered by SHA256 of return|63| and decimal
school number. The first 15 (456 pupils) fit the return direction among
people hurt by a hypothetical .0006 first dose, the last 16 (471 pupils)
estimate the prospect of repaying that same dose given the policy. This
conditions on past feedback for training. No future personal outcomes are
available to a prediction. A first decision is compulsory on the designated
roster even for negative estimated value, to expose the cost of fixed coverage.

A pilot using unconditional return calibration had 0/143 complete repayments
in the last partition. We examined conditional calibration and alternatives to
the three bins on development data. This is model selection. The final choice
keeps the three bins (<.4, .4–<.7, >=.7), restricts return calibration to
the harmed and fixes direction at the high reference dose. Re-price that
direction at the actual dose. Do not select a new sign after shrinkage.
Fees may make both outcomes adverse. In each bin add its total binary
residual divided by n+30 to the forecast and truncate to [0,1]. Maximize
estimated gain minus .00005 times harm probability. Return requires positive
net gain, harm probability <=.45, at least 20 calibration observations,
positive debt and the registered two-outcome headroom.

Shadow cells are split by first worst loss above .00065 and history below
10. When n>=20 initially harmed, estimate (repaid+1)/(n+20), otherwise use
a conservative policy default 0. At .08 or above issue .0006, else .0003.
The shadow cells repaid 0/45, 8/82, 0/9 and 1/7. The final policy's own
smaller dose changes the set of harmed people. Compare capacity estimates
primarily against the constant .0006 branch, show the assigned branch as
a transport diagnostic. Historical support 0–4 is separate from the inherited
R61 audit's short tag for 1–2 forecasts.

## Locked estimators

Train separate frozen and sequential penalized logistic heads using
per-person weights. The item intercept penalty is .08 toward the log odds
of fit-school 2023 item accuracy with two virtual successes and two failures.
Slope penalty .20. Max ten IRLS updates. Different state representations
use the same item access. The base has global old and recent deviations,
four metadata residuals and difficulty and magnitude interactions. The
logistic comparator gets skill history, count, recency and item intercepts.
Window uses two responses, EMA rate .28, equal averages logit and window.
The dynamic Q mixture updates each head toward its realized negative
Brier score at rate .25 with inverse temperature 12. It receives full
feedback, and is not a learned teaching intervention. No action alters
recorded future labels or the common base trajectory.

R63 uses the group-first evaluator in evaluate.py and the R61 seven-pair
gate in the sequential track. Pure frozen base has no adaptive fee. Test
school parity and deletions on each track. Persons with a target are
the availability-conditioned roster. Baseline .008 prefix breaches remain
vetoes even when caused by inherited predictions. The .0035 nonrefundable
exposure applies to both incremental anchors. No retrospective erasure of
earlier losses. Reverse-signed returns are fixed-schedule diagnostics and
may be infeasible. Permute the initial dose multiset by mapping sorted
seat keys to order by SHA256 of dose|63| and the seat key. Diagnostic
reruns may change subsequent returns. Swapped histories rotate by
SHA256 of swap|63| and seat key within non-singleton schools. Missing
prior-year evidence is kept. The optimistic bound can choose the correct
sign or skip any of the three slots with perfect hindsight and no safety
screen, making a failure to repay informative.

## Private fingerprints

SHA256 of canonical compact UTF-8 JSON. Fit objects include the final LF.
Models and packets are regenerated privately, not distributed.

| Object | SHA256 |
| --- | --- |
| development blocks | 3d5b8a25962773abe5c142bcc3572c372fb3b787d9421631e73b2bd0ef7e4205 |
| 2023-only wave.json | 093b42a74f41ef1ec12ae18595c2fb6665b70a9217d258930df675f83c5e43fa |
| sequential seq.json | aaa349ab9a0a9ab3c9c9a2744a4ca01abbdff57c2e653bd0cd07e89223301e1a |

All 13 stand-alone fits matched their joint model subsets. Use Windows x64,
Python 3.12.15, NumPy 2.5.4, single BLAS/OpenMP threads, pandas 3.1.1,
rdata 1.1.0 and psutil 7.2.2. No test price or score is used for selection.
Different numerical libraries can change a fit digest. Only aggregate
checks, source references, replay code, and process receipts are released.
