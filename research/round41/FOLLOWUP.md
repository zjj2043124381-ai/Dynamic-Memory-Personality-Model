# R41b | Can empirical future value avoid lockout?

**Exploratory extension, PARTIAL / BLOCKED.** Registered after the two R41 panels failed and before scoring any of R39-era ranks 13,601–15,192. The 1,592 remaining eligible accounts are a disjoint same-era check. No reuse of the reserved later cohorts. Do not replace R41 results. Use R41 data, outcome and weighting rules.

R41 safe could nearly exhaust its account allowance. Unrestricted plug-in value was just squared forecast disagreement. Try learning the next-step incremental value directly from historical outcomes. Use the original 1,600 fit accounts only. New candidate q uses the same online states as R41 plus the current Comedy cue c and the prior Laplace frequency h for that cue. Use rounded coefficients from the development ridge exercise, calibrated with a cue term. Before observing the batch let

    p = anchor
    q = clip(.0522 + .9239s + (.3963 + .4782|r| + .001512t)r
             + .0889(l−f) − .0146c + .2038(h−s))
    d = q − p

For each historical batch compute A = mean[d(y−p)], B = mean[d²], averaged over ratings, then accumulate with weight 1/(T−10) for history length T. Predict incremental Brier gain 2λ E[A] − λ² E[B]. Pool by eight cells defined by t≥30, |r|≥.15 and |l−f|≥.50. λ is (sum A + .005)/(sum B + .01), clipped to [0,1]. Also fit a single pooled λ with the same penalty. Neither individual suffix length nor current labels enter deployment. Recompute calibration from historical labels only. No post-score tuning.

Primary extension = eight-cell λ. Contrasts: pooled λ, q directly, .75 of d, original safe, dense, anchor, uniform, fixed, adaptive, window8, dynamic Q and R40 calibrated. Report forecast gain vs realized by cell and the mean, harmed proportion and worst 5% of paired differences by account. Recheck the R41 loss and harm gates versus the original challengers plus pooled and q. Use 2,000 paired draws seed 41101 family α=.05. For incidence compare to safe and q separately against anchor with joint two-sided bounds over two. Same deployment cost gate with pooled and q also required, rotated three fresh processes each. Report historical training and whether it is charged separately. Compare only within this extension, never across panel costs. Evaluate all 4 R39 simulated regimes with 512 paths and seed 41102 as negative controls. These design checks have limited power and never establish a broad win.
