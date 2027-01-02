# R92 | Must a personal correction beat both silence and a matched peer?

**PARTIAL / BLOCKED.** Retrospective development. A double permission
check improved over the masked logistic origin and matched signs on the
same slots. Either single check and ordinary full logistic regression
did better on average. Resource parity, external validity and joint
personal safety remain open.

### What would falsify the proposed mechanism?

A change can beat a worse peer while losing to no change. For two cases
with current probabilities (.9, .5), labels (0, 1), personal signs (+,+)
and donor signs (+,-), equal positive doses improve over the donor on
average but lose to the unaltered probabilities. A useful veto needs
different evidence for each comparison. Testing both against a common
policy is necessary. Whether two separate screens improve the policy is
a third question. For that stronger claim require improvement over
single-screen selection and full logistic regression too.

[Learn then Test](https://arxiv.org/abs/2110.01052) motivates keeping
model fitting distinct from evidence used to authorize an action.
[Conformal Risk Control](https://arxiv.org/abs/2208.02814) motivates
explicit loss functions and assumptions. We do not implement their error
guarantees. These data have clustered items and schools, overlapping
cross-fit models and nonmonotone decision and tail objectives. An empirical
one-standard-error hurdle here is a heuristic.

### Private inputs and prediction boundary

Use [R75](../round75/PROTOCOL.md) public-use inputs from Chile, Finland
and Japan and [R89](../round89/PROTOCOL.md) verified anonymous projection.
Credit IEA and the contributing systems,
[TIMSS 2019 grade eight](https://doi.org/10.58150/IEA_TIMSS_2019_G8).
No new responses, answer keys or pupil records are released. All 7,670
pupils and 84,214 valid targets have been scored in earlier work.
The responses are masked workbook items, without dated feedback.
Do not interpret their ordering as learning time.

For each of five R87 school folds and 43 focal numeric families:

1. Exclude the entire focal family and R89 direct metadata neighbors
   from all fitted and calibration labels, and mask those historical
   families for every pupil. Fully transitive separation remains impossible
   because all 87 families are connected. Omitted, unreached, and missing
   items are absent, never treated as wrong answers.
2. For outer fold g use school folds g+3,g+4 modulo five to fit. Use
   g+1 for calibration A and g+2 for calibration B. Sort surviving target
   families by SHA256 of r92| followed by the decimal R89 family index.
   Residues 2,3 of sorted zero-based position modulo four fit the
   predictions. Residues 0 and 1 supply A and B respectively. Each
   development fit uses 178–187 schools and 12–18 families. Each
   calibration panel uses 88–97 schools and 6–10 families. Training,
   A, B and the focus test have disjoint school and numeric-family sets
   within a cell. Calibration alias overlap with fit can remain. A and
   B share the fitted coefficients. Independence of samples is not proved.
3. A separate availability flag records whether both numeric and
   normalized semantic aliases appear in any other target family of the
   two fitting school folds, looking only at presence. This can include
   purged aliases. No such label reaches the estimators or calibration.
   This is a support ledger, not a claim that all metadata is unavailable.
4. Give each retained training pupil weight one distributed uniformly
   over that pupil's training targets. Historical subparts contribute one
   average per numeric family. Fit R89's linear Own and Amount controls
   and two logistic heads with the same ridge penalty (2, .01 intercept).
   The logistic origin uses own response signal and counts of both
   subjects. It never uses other-subject correctness. Full adds the
   other subject's signal with a subject interaction. Neither fitted
   score sees school, country, person ID, raw item identity, test length
   or test answers. Computing a proposal does access historical content.
   A refused proposal is not a demonstrated read-cost saving.

### The two screens

Use the direction of Full relative to the same head with its other-subject
content zeroed (Neutral). Apply the signed .0019 step from the separately
fitted logistic origin. Every action incurs .00003 Brier. Drop zero
directions. Require a cyclic donor in the same school, family and subject
with the same other-subject family count, matching own support class
(up to four vs longer) and a nonzero proposal. Use a different pupil.
A donor can have the same sign. It is an offline cohort control.
It is not a randomized treatment, and requiring a donor can select pupils.

Eight states cross direction, probability gap magnitude at least .05
between Full and Neutral, and conflict with the sign of centered own
evidence. The empirical mean gain for A is the improvement of the charged
step over no step. For B it is the improvement over the identically charged
donor step. Average within pupil and then equally across represented
schools, separately per state. Require eight schools, two target families
and a positive school mean larger than its descriptive standard error.
The estimators use all supported slots on their respective panels before
the two-action cap. Assessing the first accepted slots can change the
distribution. Neither threshold is a formal statistical test.

Double requires both approvals, known support and donor availability.
Take the first two permitted slots at most. The hard upper bound on
cumulative added loss relative to the logistic origin is
2 times (.0038 + .0019 squared + .00003) = .00766722. Never refund credit.
Matched and Reverse inherit exactly the same slots, pupils, absolute dose
and fee. Matched uses the donor's actual sign. The effect of recomputing
eligibility under a swapped history remains unidentified.

The 18 arms cover the two linear controls, masked and full logistic,
neutral and half readouts, unlimited and first-two corrections, supported
signal, wrong-probability screen, each single check, Double, Matched,
Reverse, ignoring support, vetoing conflicts and quarter-dose on unknown
support. Unknown low-dose actions still consume slots and the entire fee.
Report each arm's actual action totals. Only designated comparisons are
dose and price matched. Within each person, subject and direction use
Double's count to calculate the exact expected cost under uniform slots,
uniform A-approved or B-approved slots, and the earliest available slots.
These offline controls know the final count. Tails of expectations differ
from realized tails under randomization.

### Development results

| Measure | Mean Brier with action fees |
|---|---:|
| No cross-subject content in logistic origin | .252307879 |
| Double | .252273625 |
| Matched on identical slots | .252299385 |
| First two proposals | .252286133 |
| A alone / B alone | .252249897 / .252259074 |
| Half / Full logistic | .247707812 / .244984467 |

Double took 7,395 actions for 4,465 pupils. 3,397 signs differed from
the matched donor. Mean gains in micro-Brier over the origin and Matched
were 34.25 and 25.76. Against the origin, 2,839 gained and 1,626 lost.
The fractional paired upper 5% excess was +438.49 micro. All three
systems had mean gains against each of the two controls, as did all
delete-one-school and delete-one-family diagnostics with fixed predictions.
Observed .008 prefix breaches were zero against the origin, 28 against
Matched and 6,450 against Full. The hard account has only one anchor.

Relative to the within-person uniform quota expectation, Double gained
5.21 micro. It lost 1.26 against uniform A-approved slots and 2.33
against uniform B-approved slots. Complete abstention on 5,577 unsupported
targets was not clearly preferable. On that support the uncensored
two-check policy changed mean loss from .276083 to .276061 and the
quarter dose to .276079. Policies can shift the later use of a slot.
These figures are descriptive. Refuse a general superiority claim.

**Deletion challenge.** Remove the first represented historical numeric
family of every evaluation pupil, including all its subparts. Recompute
historical states, peers and all future slot authorization while leaving
training coefficients and both calibration tables fixed. There were 1,225
removals, 1,022 additions and 7,192 revised actions. On 866 previously
active slots the donor sign or availability changed. Recomputed decisions
lost 3.33 micro on average against applying the stale shifts to the new
origin. This is a consistency and propagation test. It gives no warrant
for retaining withdrawn information and no physical-erasure guarantee.

### Independent checks and proposed next data

Run from the repository root with the same local private R75 inputs.

~~~sh
python -B -m unittest discover -s tests -p 'test_r92*.py' -q
python -B -m research.round92.audit .. ../r75
~~~

The secondary code reconstructs partitions, history summaries, stationarity
conditions for 860 fitted heads, donor choices, approvals and primary
slots. It shares projected data, direct-neighbor graph and fitted parameters.
Largest gradient residual 1.85e-12 and maximum probability discrepancy
2.23e-16 or less. No timing was collected. No records or private predictions
are written. Preserve the aggregate-only restriction.

Before an external test check prior-use registries. Candidates from
[guide exhibit 2.2, pp. 56–58](https://timss2019.org/international-database/downloads/TIMSS-2019-User-Guide-for-the-International-Database-2nd-Ed.pdf)
are Singapore's regular electronic grade 8 sample and Morocco's paper
grade 8 sample. Exclude bridge forms, PSI files and duplicate participation.
No candidate response files were opened or downloaded. Neither country's
unused status is asserted. Mode and system effects cannot be separated
with this pair alone. A different system can still reuse the same bank.

Freeze inputs, projection, support ledger, pupil and coverage thresholds,
both calibration tables, deletion rules, process budget and multiplicity
rules before new outcomes. Keep target systems out of all fitting and
calibration. One possible fixed policy is the five stored per-family
models, assigning each new school one pre-hashed model without refit.
A future implementation must reject uncontrolled vocabulary shifts and
never compute an approval threshold from the test panel. Retain direction
and tail failures, report all non-covered pupils, compare full logistic
and both single screens, and demand external gains over both silence and
matched donors under the original safety and cost gates.
