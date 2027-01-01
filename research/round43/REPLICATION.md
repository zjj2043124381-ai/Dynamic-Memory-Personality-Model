# R43B | Prospective replication after the R43 finding

**PARTIAL / BLOCKED.** The first panel showed a high fraction of recurrent bundles. Of 2400 accounts, 647 have at least three consecutive scored groups matching the last visit at a common lag in both stimulus and binary answer pattern. This could be data duplication, practice, or the task itself. The data cannot identify the cause. Do not tune on the next panel.

## Second sample

Retain the original training and priors, no refit on R43 test. From rank 21516 (700 probe + 20815 consumed, one-based), take the next 2400 eligible new starters under the same R43 recorded-time and prefix rules. Scan at most 40000 more ranks. Never look at test scores before committing this plan. Keep R43's equal-account metric and blocked status. Report the first panel as discovery, second separately as replication. The second is independent in account membership, not platform, assignments or design motivation.

## A low-cost causal option

Use a dictionary of the first bundle residual for the global estimate, with six pseudo-visits at zero. Never update this global sum on a revisit. On revisit only, blend that global prediction with the previous same-question binary outcome recorded at the most recent visit to this bundle. Missing question in that visit means no blend. A prediction's global probability is clipped first, final blend clipped to [.01,.99]. Keep only the latest response tuple and batch index per bundle.

- **guard** uses local weight .125, increasing to .75 only if both immediately prior groups already matched their respective most recent earlier visits in bundle, ordered question IDs and binary outcomes at the same lag as the current revisit. Each prior match is evaluated at its own issue time then confirmed on receipt of answers. No current answer enters this decision.
- Equal and fixed local controls hold this weight at .5 and .125, respectively. Also test unconditional .75, the same global rule with zero local weight, and R43 source, raw, item, uniform, fixed, adaptive, q, window. Use a single tight Python loop for the new family and specialized equivalent implementations of the old ones. Check the latter against the original reference within 1e−12 per account. No padding of controls.
- Separately report every model on first-seen bundles only, repeat bundles only, a prefix ending before first repeat (including warmup when detecting the first repeat), and on accounts without a run of at least three confirmed matches across scored positions at common lag. The last subgroup uses future information for analysis only. Record guard activation and issued-query losses on the same high-weight occasions under local controls. Do not interpret as causal benefits. Keep visible whether unchanged predictions outside repeated inputs suffice to explain overall effects.

## Gates

As in R43, bootstrap 2000 paired draws seed 43002, α=.025, all contrasts and three statistics. Require the original R43 six comparisons plus source, first-only global, equal and fixed local and unconditional .75. Require lower harm incidence vs R43 uniform, source and fixed local on the same item anchor with three Hoeffding comparisons at α=.025. Repeat serial serving and full prices three times per policy using the same rotations and caps. No passed claim unless all benefit, risk and price checks pass. Check whether the primary gain over local .125 survives exclusion of matched runs. Treat failure there as an additional barrier to generalization.
