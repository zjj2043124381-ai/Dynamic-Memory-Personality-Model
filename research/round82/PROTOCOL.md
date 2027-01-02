# R82 | Can independent audits repair a selected memory log?

**PARTIAL / BLOCKED.** Prospective synthetic stress test. [R72](../round72/PROTOCOL.md)
studied timing at fixed purchase volume and [R74](../round74/PROTOCOL.md)
allowed refusing to spend. In [R80](../round80/PROTOCOL.md) the same
probe could influence later decisions. Here the active check changes
future state. A separate paid, random audit remains sealed until after
all decisions, including for people absent from the historical log.
This makes design-based evaluation possible for a fixed path without
assuming correct historical exposure probabilities.

## Source and scope

[Policy evaluation in adaptive experiments](https://arxiv.org/abs/1911.02768)
and [adaptive weighting for contextual bandits](https://arxiv.org/abs/2106.02029)
motivate separate reporting of assignment probabilities and variance.
[Doubly robust evaluation](https://arxiv.org/abs/1103.4601) motivates
residual correction, [delayed feedback](https://arxiv.org/abs/1306.0686)
motivates the maturity check and [budgeted bandits](https://arxiv.org/abs/1305.2545)
motivate charging the full chain. No asymptotic coverage, causal or human
claims. Serving cannot affect the synthetic future events. Calibration
cannot repair an unrecorded treatment response that would have changed
the future. Counterfactual replays here model prediction, not treatment.

## Locked design

Use Python 3.12.15, no training. Freeze [engine](engine.py),
[estimators](audit.py), [replay](replay.py) and
[tests](../../tests/test_r82_design.py) alongside this file. Development
82001–82006. Formal 82071–82100 inclusive after registration, sixteen
profiles per seed split evenly between two synthetic strata. Each
profile spans 288 slots. Each of 24 blocks begins with six diagnostic
events and then six scored target decisions. Reuse profiles across
scenarios and policies. Never add their counts as independent people.

The favorable context begins at random. In the strong stratum, switching
away from default is correct with probability .91 on this context and
.24 otherwise, versus .70 and .10 in the weak stratum. The stronger
group also has greater inclusion in the historical log. Use seven
paired mechanisms.

- Stationary keeps the favorable context fixed.
- Switch inverts it for the middle eight blocks before restoring it.
- Late adds 45 slots of feedback latency to switch.
- Missing uses switch with diagnostic nonresponse .06 for successes
  and .88 for failures, versus .08 otherwise.
- Selective changes only the log. A hidden preference for successful
  alternatives multiplies their sampling weight by sixteen.
- Excluded changes only the log by removing all weak-stratum profiles.
- Null gives both contexts probability .5.

The public engine consumes only earlier delivered notices, the six
diagnostic contexts and speed cues accumulated by order time, and
each sequential target context. No evaluation logs, audit labels,
future targets, active results not yet due or latent stratum are used.
The primary adaptive buyer prioritizes expected timeliness times
posterior variance divided by one plus discounted support. Use weights
.85 per 12 slots of age, a Beta(1,1) prior and the earliest target with
estimated probability above .60 and effective mass at least .5.
The other buyers use uniform random orders, a fixed rotating position,
rapid-first, no decay, a strict .74 threshold, or rapid-first plus a
mandatory switch on the first target. The flat and strict buyers reuse
adaptive order logic. Feedback release uses event age and order time.
Unreturned and pending notices remain indistinguishable.

Each block buys one active check (8 micro-Brier) and one independent
sealed audit (5), with at most one move costing another 2. Switching
between .5 ± 1/3200 changes Brier by exactly ±625 micro. Nonrefundable
prefix spending never exceeds 24 × (8 + 5 + 2 + 625) = 15,360 per
profile. The no-move cost is 312. Compare the online policies under
equal acquisitions and the same cap. Counts of actual moves can differ.
As a retrospective diagnostic match each person's realized number of
moves and fees and calculate exact random-slot expectation with and
without holding the active blocks fixed. These comparisons use future
availability and never control the deployed buyer.

## Estimation and selection

The historical log admits a person once with probability p = .8 or .2,
except p = 0 on the excluded stratum. Within an admitted person's
block, make three draws **with replacement** over six targets. The
declared probabilities w are proportional to five on context 1 and one
on context 0. The probability of observing the target at least once
is h = 1 − (1 − w)^3 conditional on admission, and p h in the full
roster. Distinct records use inverse p h. A multiplicity-weighted
Hansen–Hurwitz draw uses count / (3 p w). Do not mix these corrections.
Log-only population estimators return null when support is missing.
Also report the conditional target among actual admissions, misspecified
propensities and the inaccessible true selection weights as a benchmark.

One audit slot is selected uniformly over all six targets independently
of admission, log and forecast. Repeated observations cost money but
supply one factual result. For nominal weights the union inclusion is
p h + (1 − p h)/6. Under hidden selection this expression using declared
weights is generally wrong. The primary estimate leaves observed
records untouched. For any missing record with payoff y and forecast
m frozen before audit, estimate m + 6 I(audited) (y − m). Conditional
on any fixed realized log and trajectory its expectation over the
independent audit is y. This identity also holds on excluded profiles.
Subtract the known fees once at the end. If assignment or completion
depends on the outcome even in this independent channel, or the audit
alters the future policy being evaluated, the argument no longer applies.

The audit arrives 25 slots after block close. Report the first 21 fully
settled blocks separately. The unresolved envelope adds worst-case
payoff ranges for outstanding unlogged moves to an *estimated* earlier
total. It is not a confidence interval. Main evaluation waits for all
24 audits. For complete-path harm, worst loss and fractional top 5%
loss, report the range over completions of missing records separately
under logs only and the union. Use these deterministic ranges even when
the mean estimator appears accurate. The mean correction does not
identify which individual was harmed.

## Outcomes, gates and checks

A positive estimator value means saved micro-Brier per scored target.
Risk tables use the opposite sign. Use person totals divided by 144.
Report each stratum, paired excess versus every comparator, harmed
counts versus free unchanged predictions, the fractional worst 5%,
and errors at the seed level. For each comparison in each scenario
require a lower mean, no greater harmed count or marginal upper tail
and a nonpositive upper paired tail. Do not claim broad success on
failure. The 24-block budget is a synthetic charge. CPU, memory and
external-user superiority remain unverified.

At the first incorrect move leaving positive charged debt, examine all
later blocks including those without recovery opportunities. Count
realized final and transient repayment and three hindsight ceilings.
The first allows any later correct label, the next requires a delivered
positive diagnosis in the same context, and the last additionally
requires the diagnosis to have been bought that block. These are
different constraints. Only the unrestricted ceiling bounds a policy
that does not require a certificate. Always deduct remaining fees.
No eventual outcome or ceiling feeds the buyer.

Independently reconstruct the first two profiles of every seed, all
arms and all conditions, from chronological prefixes. Check purchased
positions, chosen time, confidence, count, ledger and recovery ceilings.
The finite toy design also integrates over every three-draw inclusion
pattern, admission and blind audit. Any mismatch invalidates the run.

```python
from research.round82 import engine, audit

summary = audit.report(engine.DEV)  # replace by engine.FORMAL after registration
```

A log biased toward favorable outcomes can produce an optimistic benefit
even with nominal weighting. Development already showed broad individual
harm ranges, mistimed action after delayed feedback and sign errors of
the random audit near zero. Do not tune against the formal results.
