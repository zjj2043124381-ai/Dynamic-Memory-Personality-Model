# R38b | Late change check, exploratory

The first study is closed. Its learned activation rule never fires from batch index 30 onward. This follow-up uses that finding and cannot replace or rescue R38. **PARTIAL / BLOCKED**. Freeze before computing these supplemental scores. No retuning. Retain the MovieTweetings-trained default (0.5, 0.1, 0.1, 0.3).

## Alarm and controls

Use the same warm-up, account and simultaneous batch scoring. Starting at zero-based index 30, compare the most recent 8, 16 and 32 complete batch means to the preceding history. Require at least 16 earlier batches. Take the largest two-segment Bernoulli log-likelihood improvement over the pooled fractional mean among splits whose signed change agrees strictly with the eight-batch forecast minus the full forecast. Activate if this score is at least 6 nats. The score is heuristic with fractional, dependent labels. No sequential type-I guarantee.

On alarm move from static toward window8. For both cues and labels solve the Brier quadratic for the largest common fraction in [0,1] spending at most half the remaining 0.04 account allowance. Credit gains as in R38. Compare with no limit and the old discrete cap using identical alarms. Also include locked static, uniform, full, window8, dynamic Q, context, R37 adaptive and Hedge. No refit. No claim of strict matched spend or release. Report point estimates, count harmed, upper 5% paired harm, peak cumulative loss, activation counts and latency. Include non-activators. Do not infer independent significance from this exploratory check.

## Falsification and transfer

Use the five R38 synthetic designs with independent PCG64 seed 38004, 512 streams each. Report first alarm delay conditional on a post-change alarm from index 50 and the number without one. The burst and recurrence include the return. Also count any false alarms before 50. Count stable and null alarms over the full path.

Use only the [MovieLens latest-small](https://grouplens.org/datasets/movielens/latest/) development snapshot SHA-256 696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436. After inspecting timestamp support only, retain all 96 accounts first seen from 2016 UTC (after training) with >10 batches. Binary rating >=4, Comedy cue. No use of tags or links, no data redistribution. This small development sample is for exploratory transfer only. It is not a fixed benchmark and identity overlap with R37 cannot be ruled out. Do not pool its results with MovieTweetings.
