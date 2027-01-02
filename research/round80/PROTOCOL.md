# R80 | When is a past success worth acting on?

**PARTIAL / BLOCKED.** Synthetic, following [R77](../round77/PROTOCOL.md).
R77 exposed a reversal when success was genuinely informative. Here the
same sources are always retrieved. Only the authority given to past
outcomes changes. The forecast is evaluated on a fixed replay. Changing a
forecast cannot change the underlying sequence, acquisition or subsequent
feedback. No human or causal treatment claims.

## Motivation and registration

The [outcome-label intervention](https://arxiv.org/abs/2612.44139)
motivates a controlled label exchange. [TCAL](https://arxiv.org/abs/2612.50226)
separates applicability and use. [Titans](https://arxiv.org/abs/2501.00663)
motivates separating short and persistent states. Here both are simple
weighted sufficient statistics with explicit time stamps. No transformer
or neural memory is trained. [Delayed online feedback](https://arxiv.org/abs/1306.0686)
motivates making a result unusable until delivery. [Logged bandit
feedback](https://arxiv.org/abs/1502.02362) and [doubly robust policy
evaluation](https://arxiv.org/abs/1103.4601) motivate explicitly measuring
selection and random audits. Their guarantees cannot be imported when
propensities and outcome predictions are both wrong.

Python 3.12.15, NumPy 2.5.4 and psutil 7.2.2 on Windows, single-threaded
BLAS/OMP. Freeze [model](model.py), [independent replay and outcomes](audit.py),
[meter](meter.py) and [tests](../../tests/test_r80_success.py) together.
Fit on 80001–80008 only, twelve synthetic histories each. Development
80009–80012 is known. Use formal 80071–80100 after lock. Six profiles
per evaluation seed. Cross each with six environments and two annotation
versions. The same underlying draws are reused across conditions. Do not
count those repetitions as more independent people.

## Exposure and observation

All 48 slots for every profile require four authorized 16-byte records.
Two proposals have opposite bits. One extra reference is either an
independent witness or a duplicate. The final record always repeats an
existing root. Independent means a distinct simulated source under this
generator, not a conclusion from arbitrary identifiers. The challenger
has conditional probability q of being correct. In order of an independent
witness for the anchor, a copy, and an independent witness for the
challenger, q is (.17, .32, .59) normally and (.02, .10, .98) in the high
precision stratum. Every slot gets a .25 or .75 forecast. Thus all arms
have identical access, slot, person and dose. Wrong costs 9/16 Brier and
right costs 1/16. Confidence for the challenger is separately evaluated.

Exactly one of the proposals bears a past-success mark. Correctness of
the mark is drawn independently of the target conditional on support and
environment. Mark accuracy with a witness and without is (.88, .73) in
reliable, (.5, .5) in null, (.12, .27) in poison, reliable then poison at
slot 24 (zero-based) in reverse, (.40, .40) in selected, and reliable
with all high precision in saturated. During fitting, policies see a
mixture of personal mark reliabilities. For the perturbed copy, swap
the mark between the proposals with probability .30 per slot. Neither
the answer, availability, audit location, delay nor payload changes.
The formal policies never receive the scenario, swap locations, actual
mark quality, current outcome or hidden probabilities.

The historical logger obtains feedback with probability .78 when an
independent source supports the challenger, .16 otherwise. In selected,
the hidden exposure probability is .92 for a correct original mark and
.04 otherwise. The public propensities are then false. Six uniformly
chosen slots without replacement buy a second route to feedback at a
hypothetical .0125 Brier units per slot purchased, even when redundant
or delivered too late. Results arrive after 1, 2, 4 or 8 slots. An
audited log appears once. The inclusion model is e + (1−e)/8. This is a
marginal probability under the design, not the conditional probability
of the next probe given earlier purchases. The online weighted updates
make no claim of finite-sample unbiasedness. A price sensitivity treats
logs alone as free and repeats the comparison against this cheaper path.

## Locked policies

The primary **dual** learns the mark-blind prior by a six-cell penalized
logistic regression using matured development feedback. It separately
tracks historical mark accuracy with and without corroboration. Require
two distinct completed slots in the current stratum. Estimate accuracy
with inverse-inclusion weights and Kish effective sample size. The slow
state has flat retention and four neutral pseudo-observations. The fast
state uses .8 per elapsed event slot and two pseudo-observations, then
shrinks again toward .5 for missing recent evidence. Combine .45 slow
with .55 fast. Multiply prior odds by r/(1−r) when the mark supports
the challenger and by the reciprocal otherwise. This can reverse the
mark if estimated r falls below .5.

Compare **blind** ignoring marks, **success** following every mark,
**expert** fixed hand estimates, **sparse** an eight-coefficient
penalized logistic model, **fast** and **slow** alone, **unweighted**,
**copies** treating a duplicated outcome as three observations,
**logs** and **probes** using their respective subsets, **veto**
requiring two returned random probes and directional agreement with
their pooled majority, and **bounded** allowing two departures from
blind only with confidence margin at least .12. Each such switch loses
at most .5 Brier versus blind. The pathwise maximum is 1 in total at
equal audit cost, or 1.075 against free blind. This guarantee is
specific to the single comparator, dose and price.

## Outcomes and failure gates

For each profile average wrong counts across the two 48-slot copies
before computing exact Brier differences. Retain each environment.
For each comparator require lower mean loss, no more harmed than helped
profiles and nonpositive upper 5% paired excess with fractional boundary
mass. Report failures, including exact ties on saturated tasks. Count
actual overrides, helpful and harmful changes and compare the same
realized number of changes with the exact uniform expectation within
each profile and copy. This last reference uses the eventual count and
is retrospective. The policy dose is identical, the number of departures
from blind is not fixed in advance.

Report Brier and ten equal-width-bin calibration error for the separate
probability estimate, expected versus actual gain, and conditional regret
versus the generator-aware Bayes action. The swap-adjusted mark accuracy
is .30+.40r in the paired intervention. Saturation can change confidence
without changing a decision. Separate a hypothetical isolated mark swap
on the same prefix from the full edited path. Differences on unedited
slots can only propagate from changed history. On edited slots both a
local change and a history change may contribute.

Estimate the fixed mark follower's gross incremental value over blind
on the first 40 slots only, so that any purchased result could arrive.
Report complete simulated truth, logical bounds from logged outcomes,
naively observed average, sparse prediction, Horvitz–Thompson and
augmented estimates for logs, probes and their union. For a disagreement
the missing reward is bounded by ±.5, otherwise it is zero. The
augmented summand is predicted value plus inclusion times the residual
divided by the stated probability. A random audit of sparse observations
may have high variance. Never condition this calculation on subsequent
adaptive decisions. The log-only and combined estimators can reverse
sign under hidden selection, as seen in development.

## Execution and costs

```python
from research.round80 import model as m, audit, meter

seeds = m.DEV  # m.FORMAL after registration
results = audit.report(seeds)
bill = meter.measure(seeds)
assert meter.verify(bill)
assert meter.check_traces(bill)
summary = meter.summary(bill)
```

Independently reconstruct each prefix for the first profile of every
seed, both versions, all scenes and arms. Require identical decisions,
current opposite-mark decisions and evidence counts plus unrounded
confidence agreement within 2e−12. Check notice times and reproduce
worker model and decision digests. Any budget, ordering or reconstruction
mismatch invalidates the associated run.

Measure that first-profile subset in 39 fresh processes. Each arm trains
only required coefficients or none. Rotate the thirteen arms by five
positions in each of three trials. Report median fit, service, outer wall
and process CPU in ns, peak working set and serialized model bytes.
Service includes actual payload reads, eligibility and state updates.
Outer wall includes interpreter, synthetic fixture creation, serialization
and instrumentation. Meter the same 17,280 slots per formal worker.
Worker efficacy varies by machine and the artificial probe price does
not price hardware. Strict total-cost superiority remains blocked.
