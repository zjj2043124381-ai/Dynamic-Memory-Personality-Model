# R58 executable lock

[Registration](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/267b82a976a83d18a63463698efaa715ff4ae0e9) · PARTIAL / BLOCKED

No 2024 shooting results have been scored. Metadata checks covered roster overlap,
venue, dates, missingness and playing time. Fit uses 1,857 athletes from 141
college teams and calibration uses 907 from 69 others in 2018. No identity
features. Development stage and test inputs are reconstructed separately.

Slow base: a nine-point empirical Bayes mixture with 18 deterministic EM
steps, one pseudo-count per component and a centered shift for the home vs
away rate difference. Each prior outcome updates the posterior mass via
Bernoulli likelihood. Forecast clipped to [.01,.99]. Cache only deterministic
functions of (past appearances, past hits, venue). EMA rate .25. Window has
three fit-prevalence observations and up to five previous results. Logistic
uses ten Newton steps with L2 2 except .001 on intercept. Q learns five
expert values with complete outcome feedback, step .25, discount .8.

At forecasts 3,6,9,... compute fast three-outcome mean minus slow prediction.
Ignore absolute differences below .10. Check risk for the signed proposal
before probing. Bins use direction, dose, whether history has reached nine,
slow probability quartile, disagreement >=.30 and venue. Use 60 pseudo-blocks
from the corresponding direction and dose. Each strategy label is the sum of
gain vs base on available slots minus one probe and all actual moves within
the simulated block. No reserve inside calibration shadows. No charge for
unobserved slots. Reselect recomputes sign, stopping on a zero sign. Exit
after the first move is the common one-step target. Require positive estimated
exit gain and choose the highest net estimate, ties in exit, hold, reselect
order. A declined probe still pays. Full, half, quarter steps are considered
in descending magnitude. Continued actions never exceed the initial dose and
may shrink or stop. Reconsider at the next scheduled block, even after a
denial. The eager control charges a probe on weak proposals when affordable,
with no move on that block. Full-only refuses a step that needs shrinkage.
All shadow decisions condition on actual recorded answers and do not alter them.

Compare entire branch policies as well as direct replay of entered blocks
at their observed initial balance. Direct comparisons do not carry alternatives'
balances into later blocks. Score raw and charged results, worst 5% tails,
paired incidence, coverage and simultaneous bounds. Process comparisons use
whole-cohort elapsed time, peak memory, writes and CPU. Verify school-cluster
bootstrap and split consistency under the registered scheme. The supplemental
synthetic scenarios use a .5 anchor and previous-result sign for reselect,
not the field data model. No synthetic run substitutes for participant data.
