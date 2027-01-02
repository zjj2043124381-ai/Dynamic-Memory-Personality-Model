# R87 | When an apparently accurate correction loses value

**PARTIAL / BLOCKED. Development only.** This is a retrospective specification
and frozen interface for future work. The development outcomes were already
known. No prospective registration, external validation or strict process
billing is claimed.

### Data and split

Use only the [R75](../round75/PROTOCOL.md) projected development packet
and three previously scored systems from IEA [TIMSS 2019 grade 8](https://doi.org/10.58150/IEA_TIMSS_2019_G8).
Credit IEA, Chile, Finland, Japan, and Italy for the original training sample.
R75 excludes aliases with matching numeric item families in the original
2023 sources, assigns entire 2019 numeric families to history or targets,
and discards non-answers. No item numbers, answer keys, names, schools,
mode, country, future answers or future response counts enter a technique's
forecast. This is masked-item prediction with repeated broad aliases and
nonrandom missingness. Workbook order supplies artificial prefix checks.
There is no measured sequence of learning, expiry, or feedback. Keep raw
records and fitted parameter files private.

1. Refit the [original R78](../round78/PROTOCOL.md) heads on 2,614 Italian
   pupils from 91 schools. Check the R78 digest before use. The same-subject
   and full-fusion heads share a 73-school estimate. Original logit uses 91.
2. Pool R75 CHL/FIN/JPN for *additional* development, 2,348/2,779/2,543
   eligible pupils and 164/152/142 schools. 84,214 queries. Every pupil
   contributes total training weight one to the regression inputs. The
   correction regression omits zero opportunities without renormalizing.
   Assign SHA256 of ASCII r87|system|integer_school, first eight bytes
   big endian modulo five. Hold out each whole school once. Never reuse a
   held pupil's target in a fit or key vocabulary. Within each training
   partition, rotate through the other four folds to create out-of-fold
   estimates of the calibration origin. In the final all-school refit use
   all five internal folds. A column absent from an inner fit has ridge
   coefficient zero. Target labels in an excluded outer fold cannot feed
   the base, direct head, or correction heads. These folds share an item bank.
3. The R78 logistic is a historical comparator. The direct ridge is the
   important comparator with the same transfer schools and inputs as
   the value algorithm. Raw comparisons against Italian-only controls
   cannot establish a memory mechanism. No R81 or later study data used.

### Separating intercept drift and incremental memory

[Knowledge tracing without fixed vocabularies](https://arxiv.org/abs/2612.14457)
motivates defining exactly which key was known at which fit.
[Retrieve, Expand, Decide](https://arxiv.org/abs/2612.51072) separates
finding evidence from the final act of using it.
[Decision calibration](https://arxiv.org/abs/2107.05719) motivates comparing
downstream decisions instead of relying only on error rates.
[Calibration studies](https://proceedings.mlr.press/v70/guo17a.html) motivate
a direct recalibration baseline. We implement no neural or theoretical
guarantees from these works.

Let q and t be the R78 same-subject and full projections. Compare q,
(q+t)/2, t and original logit. Bias estimates a pupil-weighted residual
offset. Calibrate allows an affine residual by subject. Own estimates
a new origin b from the same-subject history only, including q, subject,
interaction, curvature, effective mass, exact-alias history residual and
size, Italian alias support and transfer alias offsets. Direct adds t-q,
logit-q, other-subject effective size and two displacement-by-subject
interactions. Ridge penalties are 2 except .01 for the intercept. Clip
probabilities to [.01,.99]. Cross-country alias effects may act as proxies
for mode or exposure. The masked-fine test zeros only transfer alias
offsets with no retraining. It does not mimic a new bank.

Take d as t-q clipped to [.01-b,.99-b] and magnitude at most .15. On
development records with a non-negligible offer, observe
G = d*(2*(y-b)-d). Use the common direct features, b-.5, d, |d| and all
their interactions with sign(d). Three ridge columns with penalty 4
(.01 intercept) jointly estimate max(G,0)/|d|, max(-G,0)/|d| and
1[G<0]. Lower clip at zero and upper clip the error rate at one. The
first two targets include both occurrence and severity. They use the
realized gross Brier change. They need not capture mathematically
independent information about y.

For a positive move the break-even probability is b+d/2+fee/(2d).
For a negative move the inequality reverses. For instance the same
60% probability of a positive label supports +.1 from .25 and rejects
+.1 from .75. The same directional success rate can thus reverse value.
For another size u in the same direction the predicted gain is
u*(win-loss+|d|-u) before any charge. If the true binary probability
were known the same rule would follow directly by expanding Brier loss.
Predicting a conditional mean well is an essential competing explanation.

* Always takes .002 in the offered direction. Error uses a strict half
  threshold on wrong-way risk. Net uses positive expected .002 gain
  after the hypothetical .00003 action fee. Unprotected uses the
  direct estimate of correctness with that same quadratic decision.
* Joint uses the quadratic optimizer on [0,|d|] and declines net-negative
  or tied offers. Protected takes the Net decision with a nonrefundable
  .008 cumulative risk budget relative to Own. Hybrid starts at Direct
  and values a .002 displacement toward Joint using Joint as a plug-in
  estimate of probability. Hybrid can change Direct even when Joint has
  fallen back to Own. It is an estimator disagreement control.
* Both capped policies debit the larger loss increase over y=0 and y=1,
  plus fee, before committing. A refused action leaves the budget
  unchanged. There is no feedback. This proves a prefix guarantee against
  only that policy's own origin. Test the other references even when
  the policy abstains. Report individual harmed and helped counts and
  fractional upper 5% of paired excess. The difference of two tails is
  a separate statistic.
* For Net, exchange .002 movements only within a pupil, subject, direction,
  Italian support, transfer support and fixed eight-slot expiry block.
  Control action count, absolute dose and price exactly. Compare the
  exact uniform expectation, first slots and lowest estimated error
  slots. These controls know each block's final count and are offline.
  The tail for uniform uses each person's conditional mean. It cannot
  identify the realized tail under a randomized assignment. No such
  equality of actual expenditure is implied for other comparisons.
* Negative checks set the true probability equal to Own or reflect Direct
  around Own and clip to [0,1]. Record expected Brier excess over Own
  and tail of per-person expected excess. Neither stress is new data.
* The charged comparisons assume no other service fees. Feature
  extraction, fitting, lookup and storage costs still require real
  measurement. Original strict cost and multi-anchor gates stay blocked.

### Reproduction and boundaries

Run from the source root with single-threaded BLAS and the earlier R75
packets in the supplied directory. Only aggregate JSON goes to stdout.

~~~sh
python -B -m unittest discover -s tests -p 'test_r87*.py' -q
python -B -m research.round87.validation ../r75
~~~

The second calculation scans individual historical observations and
replays the predictions and actual paid losses independently, sharing
fitted coefficients, packets and older R75/R78 secondary primitives.
It does not independently refit the new ridge solutions. The 2,000
within-system school resamples use NumPy seed 87001 on fixed predictions.
Intervals are descriptive, marginal and conditional on the fitted folds.
They ignore refitting, repeated inspection, shared items and survey weights.

For a future frozen verification, development(path) in validation.py
returns an aggregate report and a private all-school model. Canonical
model digest without LF under the development runtime is
d54fa4c4cf17152b520a4c58b0efcfb64dc5bfbcf8730d579bd9e906d4d6f7ed.
Refit the same R78 heads on development only. Before viewing any new
labels freeze the independent cohort, exact projection, permitted
features, school and alias holdouts, execution environment, costs and
statistical gates. Pass the model as fixed to audit(bank, panels, heads,
fixed=model) after model.prepare(panels, heads). A fixed replay still
emits development status. Registration and external scoring remain
separate release steps.

### Development falsification

Five outer folds contain 88-97 scored schools each. The training offset
ranges from -0.13270 to -0.13041. All 84,214 queries have a transfer
alias in the outer training fold. 57,976 lacked Italian support. Treating
these as wholly novel after transfer calibration would be incorrect.
Fifteen arms, 1,263,210 independently checked predictions, maximum
absolute difference 4.45e-16 or less in the development run.

| Arm | Mean charged Brier |
|---|---:|
| Same / half / full | .251812 / .249354 / .248493 |
| Historical logit / bias / calibrate | .240371 / .234502 / .229295 |
| Own / direct | .218687 / .215535 |
| Error / Net / Protected | .218575 / .218533 / .218621 |
| Joint / Hybrid | .215493 / .215524 |

Full vs Same, unweighted event sums, has 16,997 errors in 39,591 upward
moves and loses 361.55 despite a lower error rate than the 21,665 errors
in 44,315 downward moves that gain 667.07. Recalibration changes the
operating point. Joint gains 42.29 micro-Brier over Direct on average
but harms 3,836 of 7,670. The school interval for loss difference in
micro-Brier is [-198.29,106.27]. Gains in Chile coexist with losses in
Finland and Japan. Removing transfer alias offsets reverses the pooled
comparison to a loss of 1,588.68 micro-Brier.

Net's 62,892 movements cost 1.88676 in the hypothetical units.
Only 10,468 can move across slots under the matching restrictions.
It gains 10.30 micro-Brier against uniform yet loses 1.24 against
lowest estimated error. Hybrid gains 11.46 micro-Brier over Direct
while 2,776 people lose and the paired upper tail is 840.9 micro-Brier.
There are zero .008 prefix violations against Direct and 4,743 against
the historical logistic head. No strict advantage or general personal
safety follows. A fresh alias and cross-system holdout is needed.
