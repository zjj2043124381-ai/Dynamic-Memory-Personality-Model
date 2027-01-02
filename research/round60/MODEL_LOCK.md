# R60 executable lock

[Registration](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/5ec752752f5106e481a12e07d424d359818f5b38).
PARTIAL / BLOCKED. Built and exercised only on development schools. Before
locking, review caught singleton inclusion in scaling. Removed them from
thresholds and SD, retained them in peer totals, refitted before test decoding.

Fit 6,937 eligible pupils in 400 schools, 29,570 forecasts. Ten IRLS steps
with ridge 2 (intercept .001), equal pupil mass. Clip fit-standardized history
to three SD and logits to ±5. Primary teacher adds previous-wave peer level
and three interactions to R59 features. The linear logistic competitor adds
peer level too. The eight-term student uses soft base labels only. Refit
includes teacher training. Distillation diagnoses the base, without a policy.

Within calibration the second school hash byte even selects 93 schools
(1,630 first forecasts). Odd selects 94 (4,141 opportunities at forecast
three or later after shadow one-step exit). Fit separate tables of residual
sums divided by count + 35. Bucket by probability sixth, gap >1 year, and
for later decisions at least five prior measurements. No claim that all
post-pause opportunities represent those subsequently selected.

For each sign use clipped p + shrunk residual as Bernoulli probability.
Evaluate both outcome-specific Brier gains net of fee to compute positive
mass, probability of loss and conditional severity. The two stages learn
separately. Within a stage these quantities share a probability model.
Maximize net, then prefer prior score direction, then negative. At step two
always pause. Subsequently require a nonempty cell, positive net, last
observed prediction error with matching sign, no sign switch while active,
and enough non-refundable risk capacity under either label. A pause never
freezes observed history. Single-return control permits only one recovered
spell. Fixed roster uses first-observed forecast wave batches, not eventual
record length. A subgroup need not have 25% reach. The wrong-school diagnostic
rotates the sorted school list by one. Conditional on an observed next wave.

Executable validation rejects any quota, dose, positive reserve or signed
reserve failure. The three realized absolute checks remain joint vetoes.
Use the unchanged two-phase R50 meter for primary and student runs separately.
Diagnostics never replace the registered candidate. No data-dependent retry.

Private refit SHA-256 (canonical JSON plus LF): `8d4431b61940fb0163b06aaf4907959238a9dcfdac0d0c5f6adb2ec82adef5ce`.
Publish only this commitment, no coefficients or residual table. Before locking,
resolve direction ties within 1e-14 by the sign of the prior score, then negative.
Require subsequent gain above 1e-14 to exclude numerical break-even.
