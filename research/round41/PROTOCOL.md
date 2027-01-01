# R41 | Early warning, continuous shrinkage and next-batch value

**PARTIAL / BLOCKED.** Freeze before scoring either new panel. Development used the 1,600 historical R39 fit accounts only. No held-out coefficient selection or retries for speed. Fixed historical replay, not causal effects or personality identification.

## Population and information

Pinned MovieLens 32M SHA-256 e4a68655d7386b8f95f2f2424b2ff975dfdd15ffd59e0d864a14dca43e99d6ee. Apply R39 filtering and original account hash order in the 2019–20 first-seen cohort only. Fit ranks 1–1600, test 1601–7600, replication 7601–13600. Same-era disjoint account samples, not forward or cross-platform validation. Reserve later unscored ranks. Ten timestamp batches for warm-up, maximum 110 total, no look-ahead. Predict whether a posted rating is at least 4. Both cue probabilities are available before simultaneous labels. Mean event Brier within a batch, then mean across scored batches, then across accounts. No user records released.

## Policies

At timestamp index t, s is the prior Laplace-smoothed positive fraction over events. The recent level f starts at .5 and updates by .13 times the gap to the revealed batch mean. Last batch mean l starts at .5. Let r=f−s. Clip final predictions to [.01,.99]. No access to suffix length, present labels, or future detection.

* anchor = .055 + .91s + .68r. Plain constant-weight calibrated mix.
* continuous = .055 + .91s + (.41 + .47|r| + .0014t)r. Continuously adjusts recency exposure.
* dense = continuous before clipping + .09(l−f), then clip. The final term tests early response to the latest surprise. The three formulas are frozen, rounded from development regressions. They output one probability for both cues.
* value uses dense as the conditional probability estimate q, anchor as p. For d=q−p the plug-in incremental Brier improvement is 2d(q−p)−d². Apply d only above .0004 expected gain. This is a one-step estimate, not a fitted long-horizon value network.
* safe (primary) first restricts d to ±max(0, (.12−D)/2), where D is cumulative realized excess batch Brier against anchor so far, initialized to 0. Recalculate expected gain on this restricted action and require >.0004. Update D only after each batch. The bound uses |change in Brier| ≤ 2|d|, allows spending previous gains and controls cumulative severity, not the number harmed.
* Original R37 uniform, fixed R39 30/30/20/20, dynamic Q, window8, R37 adaptive and R40 calibrated without pulses. Reproduce the same predictions with rolling summaries or reference code. Use the same fitted R40 calibration from the historical fit accounts, no test training. No padding. Report separate fixed, continuous, dense, value and safe costs.

## Gates

On each panel evaluate safe against all ten alternatives. Report paired mean excess, marginal CVaR95 difference and CVaR95 of paired excess, 2,000 paired account resamples (seeds 41001/41002, family alpha .025 per panel), bounded sensitivity and affected counts. Use 1e−14 tolerance for counts. Require simultaneous upper mean below zero versus uniform, fixed, Q, window, adaptive, R40 calibration, anchor. Require upper bounds for marginal tail difference ≤.001 and paired tail ≤.01 versus each of these. Require no breach of the anchor account cap, and fewer harmed versus anchor than dense versus anchor with upper paired Hoeffding bound <0 in both panels (two-sided family .05 across two). Always publish failures, no subgroup override. Report paired forecast changes, signed prediction bias and ten equal-width bin reliability for the new policies, and predicted versus realized one-step gain including nonpositive realized gains. Aggregate by account where feasible, name any other denominator.

Early-warning diagnostic on all at-risk batches at t≥30 strictly before the first R40 confirmation. Signal when the latest term has magnitude ≥.04. Describe whether confirmation arrives in the next four batches, separately flag right censoring. Never use this future label as a feature. Also compare simulated stable, noise, persistent reversal and return (R39 paired paths, 512 each, seed 41003). Report early evidence versus confirmation separately. No real change labels assumed.

Measure warm deployment of frozen policies by three rotated serial fresh-process runs over both panels with the same packed input, score output and durable write. Use R37 charge and limits, replay, complete counters and CPU median. No run exclusions. Require no greater charge in every pair and no greater median CPU than each of uniform, fixed, Q, window, adaptive, R40 calibration and anchor. Report development separately. This cannot establish full lifecycle cost parity when development or fitting is uncharged. Retain BLOCKED for unverified complete costs or any failed gate.
