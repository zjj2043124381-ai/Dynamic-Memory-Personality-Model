# R84 | Is the answer likely to arrive too late to repair a decision?

**PARTIAL / BLOCKED.** Synthetic mechanism study. [R79](../round79/PROTOCOL.md)
separated repayment from incremental value. [R80](../round80/PROTOCOL.md)
measured how earlier selected feedback can mislead. [R82](../round82/PROTOCOL.md)
separated the learning channel from independent evaluation. Here the
question is prospective. Before paying or learning the remaining horizon,
can we predict that a real verification will expire, the loss its use
can avert, new mistakes it will introduce and loss left unchanged?

## Motivation and a limit that comes first

[Online Learning under Delayed Feedback](https://arxiv.org/abs/1306.0686)
motivates an explicit response clock. [Pike-Burke et al.](https://proceedings.mlr.press/v80/pike-burke18a.html)
study delayed anonymous aggregate feedback. Ours is individually linked,
so it omits their credit-assignment difficulty. [Bandits with
Knapsacks](https://arxiv.org/abs/1305.2545) motivates shared allocation.
[Conservative Bandits](https://proceedings.mlr.press/v48/wu16.html)
motivates monitoring prefix loss. No theoretical regret or safety
guarantee from those settings is asserted here.

The [two-world witness](witness.py) fixes the observable prefix and
both positive snapshots. In a stable nine-slot world with delay seven,
early and deferred orders earn 1,875 and zero gross micro-Brier. With
delay one, a reversal on the first three decisions and subsequent return
give −1,875 and +1,875. A policy choosing early with probability p has
worst regret at least max(1875(1−p), 3750p). Deferral dominates
withholding in this pair. The best randomized compromise has p = 1/3
and regret 1,250. Observed speed alone cannot certify relevance.

## Freeze and timing

Freeze [generator and learner](engine.py), [scoring](audit.py),
[second algorithm](replay.py), witness and [tests](../../tests/test_r84_timing.py).
Python 3.12.15. Fit only on seeds 84001–84008 with 192 people each,
one randomized order per stage. Development 84009–84012 is known.
The untouched formal range is 84071–84100 inclusive. Every evaluation
seed represents one group of sixteen. Reuse the same profiles across
the two stages, all eight environments and fourteen strategies. Do
not add staged and repeated profiles as independent observations.

The first-order cohort and the separately conditioned recovery cohort
have a common design. Recovery histories begin with a fixed prior loss
of 627 and a less stable signal. Eligibility is imposed, never selected
by initial policy performance. These comparisons characterize decisions
at each stage. They do not establish that an initial policy leads to a
specific recovery population.

All candidates have a new archival record at time zero. The learner
sees stage, activity, queue, volatility and source-reliability cues.
The duration and number of future matching requests remain hidden.
In particular, people with no future decision remain in the denominator.
The archival service continues after a person stops. Buy a snapshot
taken now or commit now to a snapshot at time three. Both are real
16-byte orders. Latency is added to the snapshot date. The first
matching forecast at or after arrival is eligible. A positive response
changes at most the next three matching forecasts. The target process
does not respond to the forecast. Unless noted otherwise, no future
label, duration, receipt, direction or outcome is given to allocation.

Each paid order costs 20 micro-Brier, including a withheld, late or
unused result. A move from .5 − 1/3200 to .5 + 1/3200 improves or
worsens loss by 625 micro-Brier. The worst charged prefix is 1,895.
The quantitative proxy for burden is the incremental loss relative
to correct direction at that dose. Each relevant positive label
left untreated contributes 625 to unchanged burden. A move on a
negative label adds 625. Avoided plus unchanged equals the full
baseline directional burden. New harm is separate. A positive net
increment of 605 does not repay the prior 627.

## Estimator and controls

Each training observation records exactly one order and complete later
follow-up in simulation. The nonexpiry probability is smoothed with one
pseudo-observation per outcome. Conditional on nonexpiry, the mean
numbers fixed and spoiled each add .5 to their numerator and 2 to
support. Multiply each by predicted nonexpiry. Report both quantities
and estimate unchanged burden by subtracting predicted fixes from
the smoothed initial burden, floored at zero. Charge the fee once.
Predict fee-inclusive harm and successful repayment separately.
Repayment calibration on the first cohort is a hypothetical threshold,
not a claim that these people entered with debt.

The primary score is expected avoided loss minus 1.25 times expected
introduced loss minus price. Choose the higher score for each person,
preferring early on ties, then buy exactly eight orders by rank with
an independent frozen tie break. Public scores round to ten decimals.
The same pre-order assignment is held across stress environments.

- Early, late, random date and withholding use exactly the same eight
  people as the primary. Withholding pays for the same dated order but
  forbids changing forecasts. Frozen-late delivers the initial content
  on the late clock. Its difference from early isolates delay, and
  late minus frozen-late isolates refreshed content at that delay.
- Lottery randomizes recipients and dates. Hand uses only cues,
  prioritizing activity, reliability and a fast queue and deferring
  only active volatile cases. Expiry optimizes nonexpiry alone.
  Ignore-expiry retains the same harm penalty and available dates while
  dropping the delivery multiplier. Pooled ignores stage by fitting one table.
- Decline uses the primary scoring rule but pays only for positive
  scores among the top eight. Free buys nothing. These two can spend
  less. The hindsight ceiling uses full future information and can
  withhold an order but must still pay for eight.

All eleven fixed-volume online arms pay 160 per group. The order budget
and returned bytes match. Usable evidence, changes of prediction,
computation and distribution of fees across people need not match.
Report candidate ranks, learned table accesses, orders, snapshot bytes,
fees, forecasts and actual moves. No parallel timing or strict total
computational cost result is implied.

## Stress, supervision and failure rules

The usual development law has activity-dependent duration, variable
response delays and a possible state change at slot three. Cross the
usual timing with delay one, and usual state evolution with forced
reversal at slot one. Report the joint change and its departure from
additive effects. Other stresses add seven units of delay, invert the
queue cue, shorten some histories to at most two slots or remove all
predictive signal. Report the same people, unchanged public cues and
identical primary offers. No recalibration on a stress environment.

For each condition and stage report unnormalized episode totals first,
then person averages. Positive excess loss is bad. Positive gain is
good. Use fractional mass at the upper 5% boundary. Against each other
fixed-volume policy and free inaction require lower mean, no more
harmed people, no greater upper marginal excess tail, and nonpositive
paired upper tail. Preserve failures including ties. Report Brier scores
for expiry, harm and repayment, expiry calibration by five bins and
prediction-versus-realization by component. Expiry means no relevant
future decision after receipt, split into arrival after stopping and
no later match while still followed. Timely but misleading advice counts
separately. Descriptive comparisons cannot establish population effects.

Recompute first-hit cutoffs by indexing future matches, verify exact
integer Brier differences, rebuild all training cells independently,
compare exact rational offers and use a knapsack recurrence to verify
the eight-order ceiling. A mismatch in reconstructed histories, prices,
rosters or volume invalidates the comparison.

```python
from research.round84 import engine, audit

summary = audit.report(engine.DEV)  # use engine.FORMAL only after registration
```
