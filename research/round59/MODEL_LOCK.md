# R59 | Executable freeze

[Protocol](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/f8669db70f91cfe21bfb76fd6104ef2e3314224f)
· PARTIAL / BLOCKED. Held-out outcomes not decoded at freeze. Source lengths
and missingness inspected. Two independent readers on 8,168 fit pupils in
430 schools and 3,238 calibration pupils in 170 different schools agree bytewise.
Use Python 3.12.15, NumPy 2.5.4, psutil 7.2.2, single BLAS thread.

All four heads use ten Newton updates with ridge 2 (.001 intercept) and
weight each training pupil equally. Clip input z=(T-50)/10 at ±3, logits at
±5. The calibrated window and EMA (.6 on latest) each interact with nominal
elapsed years. Logistic includes last, mean, window, EMA, time, lag and inverse
depth. Base expands logistic with nonlinear magnitude and interactions with
time, observation count and gaps. Q starts with equal values, selects the
maximum, updates all four experts with rate .35 and discount .8 after feedback.
Equal fusion uses logit and window. Calibration residuals y-base in 32 possible
cells use first vs later, gap over one year, base quartile and whether last z
differs from prefix mean by more than .2 in either direction. Shrink to zero
with 35 pupil-equivalents and give each calibration pupil total weight one.

At an observed forecast, try the largest permitted dose d whose expected
net gain 2d|residual|-d²-.000030 is positive and meets all three accumulated
limits under either label. Flip of proposed direction, negative value or failed
risk check stops the current run. Re-entry after one or more unmodified
predictions requires last observed T>=50 for up, T<50 for down. One-step
control forces a pause after each move and permits later re-entry. Never-return
disables re-entry. Reselect has no persistence gate. Base-guard retains only
the hard base reserve. Recompute every path and its debts. Cold start is the
first *forecast*, after one prior measurement. The short group has no re-entry
opportunity. Simulated fees are kept separate from tariff measurements.

Calibration feasibility check before test: even knowing every outcome, the
allowed radii give paired worst-5% lower bounds of .024371 against logit and
.049165 against window, already above .01. The experiment proceeds unchanged
to test transfer of this failure as well as benefit, coverage and cost.

A positive estimate must exceed 1e-14. Use 1e-14 rounding tolerance at
the closed .008 admission boundary and 1e-12 for independent reconstruction
of path balances. Record rounding-level differences separately from real risk.
The Q discount multiplies a common term that cancels between experts. This
is equivalent in exact arithmetic to ranking by exponentially weighted loss,
not a test against general control algorithms.
