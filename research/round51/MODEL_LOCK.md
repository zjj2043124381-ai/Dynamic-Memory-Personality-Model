# R51 | Second lock

**PARTIAL / BLOCKED**. [Registration](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/d73d93072521adbb95f1e71c60ba08e3d03dcd20) · [Fitted values and development scores](lock.json).

The 3,329 early accounts supply 2,232 fits and 1,097 calibrations. No late outcomes constructed. The calibration optimum for short weight is 0.4706354395327246. This is a constant mixing coefficient with account-specific predictions. The prior is the constant probability. No adjustment to the registration after seeing pilot scores.

* Long and short use log event volume, log sum of per-bin target counts and occupied bins for the full prefix or the second day. Decay uses a 3-bin half-life. Compact uses day-level volumes, distinct targets, arrival time, span, an activity flag, interaction and diversity. Rich adds all per-bin log counts, log distinct counts and occupancy. Each logistic model uses Newton updates with ridge gradient 4w except the intercept.
* 18 metered methods, first joint. Compare the other 17 even when two policies have identical outputs. Offer +.005 if compact ≥ global, else −.005. The wide control uses rich for valuation and the same compact sign. The optional rule requires joint value strictly above price. In the single fixed uniform realization the first k accounts in the shuffled order are chosen, which is not the same as averaging over all assignments.
* Simulate 1,024 uniform allocations (Python random seed 51002). This randomization conditions on the actual outcomes. Bootstrap the 18 calendar days, not the 36 allocation sets. The two kinds of uncertainty answer different questions.
* Refit and serve from the same prepared streams as the registered baseline. Per-method parameters and model work only. Decisions are driven solely by prefixes. The additional action price applies to explicit residual steps, not to the baseline forecasts. Do not interpret score adjustments as real interventions.
