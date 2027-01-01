# R40 | Matched movement and exit decisions

PARTIAL / BLOCKED. Freeze before calculating R40 test scores. R39b showed that the reduction in the number harmed came from avoiding starts. Here the schedule cannot alter entry or the people served.

## Streams and endpoint

Use the pinned [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/) release and R39 preprocessing unchanged. Training is ranks 1–1,600 from 2019–20. Use previously unscored ranks 2,401–5,400 separately in 2021 and 2022–23. Rank by the original R39 hash. First timestamp defines the account cohort. Censor at its end and keep at most 110 complete timestamps. Warm up ten timestamps. Predict rating >=4 conditional on posting. Forecast before revealing the simultaneous outcomes, then update. Brier means within batches, within accounts and across accounts, in that order. Release aggregates only. Never inspect the suffix to decide eligibility at entry.

## Shared baseline and forecasts

Learn a single regularized linear calibration on training only, with equal weight per account. Predict the residual from the R37 adaptive prediction using intercept, the four R37 expert probabilities, adaptive, last four and last 16 completed batch means (all available if shorter), absolute window versus full disagreement, signed short versus full difference times capped history length min(t/100,1), and Comedy. Ridge 0.001 on the mean objective except intercept. Clip corrected probabilities to [0.01,0.99], quantize to nearest 1/100000. No hyperparameter search. Compare against calibration alone, unmodified R39 fixed 30/30/20/20, R37 integer uniform, window8, dynamic Q and R37 adaptive. Report base improvements separately.

## Matched design

Use **one** first R39b confirmed onset per account (the same screen and likelihood threshold of 6 nats). Lock direction to the sign of the recent eight-batch mean minus the older mean at onset. Use signed adjustment to the calibrated probability in units of 0.002, the same for either cue and every record of a batch. This is a bounded directional memory correction, not an exact replay of R39 window interpolation. The equivalent mixture coefficient toward 0 or 1 depends on the current baseline. No clipping of the resulting movement. All arms share the first two steps. At the third decision use only the first two completed post-onset batch means. Call this a return if their average is at least as close to the frozen older mean as to the onset recent mean.

| Arm | Return | Otherwise |
|---|---|---|
| exit (primary) | 1 1 3 3 0 | 1 1 1 1 4 |
| short | 1 1 3 3 0 | 1 1 3 3 0 |
| long | 1 1 1 1 4 | 1 1 1 1 4 |
| inverse | 1 1 1 1 4 | 1 1 3 3 0 |
| timing | 1 1 3 3 0 | 1 1 3 0 3 |
| gap | 1 1 3 0 3 | 1 1 3 0 3 |
| reverse (direction check only) | 1 1 −1 −1 −4 | 1 1 1 1 4 |

For every complete episode verify the same integer absolute and squared *realized* differences (8 and 20 in step units), the same start and the same tariff. This implies a conservative cumulative excess bound of 0.032 versus calibration. Short vs long includes a different concentration profile. Timing vs short and gap holds the multiset fixed and allows a pause. Reverse changes the direction and cannot establish an exit benefit. Separately report all starts, incomplete starts and all accounts. Never pad missing labels or assert complete-episode matching on truncated paths. Main timing estimand is conditional on observing five batches starting at the alert. This is a retrospective population, not a guaranteed online horizon.

## Inference and negatives

For complete starts compare exit to short, long, inverse and calibration. Compare timing to short and gap separately. On all accounts compare exit to the six baseline forecasts. Use paired_risk with 2000 paired person bootstrap draws, seeds 40001–40006 in cohort then panel order, alpha .05/6 for each family, retaining its joint upper-tail and mean uncertainty and bounded sensitivity. Count affected accounts vs calibration using tolerance 1e-14. For exit vs short and long use paired differences of harm indicators, simultaneous two-sided Hoeffding bounds over four contrasts. Also report raw paired gains and harm transitions. A broad win requires negative simultaneous upper bounds across all mean, tail difference and paired harm tail comparisons, plus reduced harm rates with negative upper bounds and the strict cost gate. No new significance gate based on subgroups. Distinguish personal prediction harm from causal harm.

Mechanism check with new PCG64 seed 40007 and 512 paths per R39 synthetic regime. Force a synchronized onset at index 51 to test noise versus persistence, and separately index 69 to test return versus persistence. Report realized directions and schedule choices. No supplied regime labels. These decisions can be ambiguous at the time of choice.

## Fees and physical resources

For the synchronized comparison charge exactly one common tariff unit per scored timestamp and one per actual scheduled episode plan lookup, including constant plans. This is a model of billed decisions. No charge for unavailable outcomes. Log the same actual accounts, timestamps, lookup count, realized movement and feedback order. Test physical spending separately, without rounding or padding. Compare all implementations in three rotating serial fresh-process repetitions on identical inputs. Meter required fitting, prediction, serialization and durable output as in R39. Caps 120 s, 512 MiB and 64 MiB writes. No tuned reruns. Require replay and complete counters. For strict dominance the candidate must cost no more than each of short, long, calibration alone, fixed, uniform, adaptive and window8 in every paired R37 charge and median CPU. Equality of tariff or ceilings is not equality of physical costs. Report failures. No invented vendor price or clinical inference.
