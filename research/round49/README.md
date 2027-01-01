# R49 · Does an account benefit from its own memory strength?

**PARTIAL / BLOCKED** · [Protocol](PROTOCOL.md) · [Pre-test lock](MODEL_LOCK.md) · [Results](results.json) · [Meter](budget.json) · [Exploratory replay](followup.json)

**结论**　原个人系数比同条件错配更差。按预热期是否全对重新校准后，本人类别优于错配，但对开发集最优全局常数的优势尚未确立。单一安全基准可以限制每题损失增量，同时对多个相距很远的基准作同强度保证存在数学障碍。11 项部署对照均未通过全部条件。

## What changed

We transferred the [R48 complete-day guard](../../dmpm/day_guard.py) to new language-learning records. The task is predicting a single-exposure practice outcome. The proposed personal coefficient changes how strongly the predictor uses prior practice. Even the global constant uses each learner's own history. The swap changes only the coefficient, never the context or anchors. A better personal coefficient, a better choice of strength for the whole population and better timing are separate claims.

The release is the [Duolingo HLR study](https://aclanthology.org/P16-1174/) by Settles and Meeder, from [aravinii's v1 mirror](https://www.kaggle.com/datasets/aravinii/duolingo-spaced-repetition-data/versions/1), listed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [source, filtering, attribution and hash](PROTOCOL.md). Only research code and aggregates are distributed. A site account is the sampling unit. Repeated accounts belonging to one person, course dependence and real feedback delays cannot be identified. The record spans only 13 UTC dates. It cannot identify lasting personality, willingness to read, or how people would change under intervention.

The [initial registration](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/99bd4bd4f9e695a836187d4346735fb6e28b09e7) preceded processing correctness for model fitting. The [second lock](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/2704b6356814c37a6fa2a8a06d33edebd1431736) fixed the [development estimates](lock.json) before the final packet was built. Earlier accounts supplied the priors and 4,259 development accounts supplied the controller fit. Only context families update later state. Outcomes of scored families remain withheld, including on repeats. A family is language plus normalized lemma, not a guarantee of semantic independence. These are new entrants in the release, not necessarily novices.

Of 48,364 later entrants, 18,894 reached three distinct context families. All were assigned to 9,324 blocks at qualification, including 328 singletons. Of those eligible, 13,148 had no later qualifying target. The remaining 5,746 accounts in 4,611 observed blocks contributed 8,880 scored account-days and 126,204 responses. Bank A had 2,920 accounts and B had 2,826. Only 11.88% of new entrants and 30.41% of eligible accounts were scored. Inference is conditional on returning and being observed. Both banks share a platform, fitting sample and design.

## Matching and decisions

The [coefficient](../../dmpm/unordered_strength.py) decreases from .85 toward .72 as a randomly chosen triple of distinct warm-up sources becomes more likely to yield three successes. The reference coefficient minimizing development loss over the full unit interval was .500561. Same-day, same-bank and same-course matching uses binned histories. Accounts need not have equal ability. Pairing retained nonreturners as potential donors. Of 5,746 scored accounts, 5,601 changed donor identity, 4,663 changed coefficient and 3,056 changed any prediction. Singletons kept their own coefficient. After attrition the average own minus donor coefficient was +.000274.

* Own minus swap was **+170.74 micro-Brier** overall, +160.30 on A and +181.54 on B. Positive values mean greater loss. In the 932 two-member blocks where both returned, the point difference was +242.69. Pooling the two banks or filtering down to complete pairs does not yield a mean advantage for the original rule. Its marginal worst 5% nevertheless had lower loss than the swapped arm (difference −.003459, joint upper −.002203).
* The [selective policy](../../dmpm/matched_memory.py) proposed changing 85,461 predictions. It acted on 44,298 and passed on 41,163. There were 40,743 unchanged predictions. Projection clipped 56,800 proposals before the decision. Acting helped 40,447 responses and hurt 3,851. Abstaining avoided 30,882 adverse changes but missed 10,281 helpful ones. These are offline prediction differences on observed answers.
* Counting successes alone recommends the wrong policy here. Under equal account weighting, benefits were 278.01 micro-Brier and harms 287.65. Abstention avoided 1,665.31 and missed 1,328.97. The selective rule beat projecting everything by 336.34 micro-Brier, yet lost 9.64 against doing nothing beyond the global coefficient. The hypothetical 25 micro-Brier charge times .32455 action mass widened that shortfall to 17.75. This utility charge is separate from measured process costs. Relative to global, 1,385 accounts improved and 741 lost. The others tied within tolerance.

### Scores and measured deployment costs

Brier and marginal upper-tail CVaR95 use equal weight per account, smaller is better. The third numerical column counts accounts strictly worse than the clipped course prior. Bills are medians in the existing process tariff, shown for service and refitting from prior counts. [Arm definitions](../../dmpm/matched_memory.py) reuse [R48](../../dmpm/safe_strength.py) and [earlier controls](../../dmpm/guarded_exit.py). In particular equal combines source global and local residuals equally, fixed90 uses 90% of that change and step90 uses 90% of the step-weighted change.

| Arm | Mean | CVaR95 | Worse than prior | Serve / fit |
|---|---:|---:|---:|---:|
| adaptive | 0.10444008 | 0.490871 | 3042 | 1.020 / 1.044 |
| equal | 0.10043811 | 0.498756 | 2763 | 0.519 / 0.510 |
| fixed90 | 0.09991013 | 0.500085 | 2725 | 0.530 / 0.526 |
| global | 0.09867919 | 0.503574 | 1714 | 0.367 / 0.365 |
| item | 0.09955843 | 0.526162 | 0 | 0.344 / 0.348 |
| own | 0.09944993 | 0.492542 | 1803 | 0.404 / 0.402 |
| projected | 0.09902516 | 0.497134 | 1777 | 0.407 / 0.408 |
| q | 0.13064818 | 0.575067 | 3378 | 0.389 / 0.387 |
| rate | 0.09942088 | 0.492900 | 1802 | 0.384 / 0.393 |
| selective | 0.09868882 | 0.505139 | 1730 | 0.398 / 0.413 |
| step90 | 0.10023609 | 0.498139 | 2773 | 0.361 / 0.366 |
| swap | 0.09927919 | 0.496002 | 1803 | 0.391 / 0.411 |
| tuned | 0.09990873 | 0.498770 | 2760 | 0.442 / 0.444 |
| window | 0.10687244 | 0.510479 | 3176 | 0.394 / 0.391 |

### Why the gates failed

Differences are candidate minus reference. Only the two mean columns use millionths. The other upper bounds are absolute Brier or percentages. Marginal compares each policy's own worst 5%. Paired takes the worst 5% of individual differences. Incidence measures losses above the named comparator by more than 1e−14, not above the prior. All 14 contrasts and four endpoints share one one-sided 95% max-standardized bootstrap calibration. [Resampling](risk.py) draws complete observed blocks, divides by actual resampled account count and splits the fractional last tail observation. It conditions on the observed match, fitted parameters and independent blocks. Banks are point estimates. An upper bound above zero does not establish harm.

| Contrast | Mean Δ µ | Upper µ | Upper marginal | Upper paired | Upper incidence | Cost pass |
|---|---:|---:|---:|---:|---:|---|
| own-global | 770.74 | 1176.90 | -0.005666 | 0.029020 | 35.98% | — |
| own-rate | 29.05 | 39.50 | -0.000217 | 0.000855 | 27.63% | — |
| own-swap | 170.74 | 278.19 | -0.002203 | 0.007892 | 34.43% | — |
| selective-adaptive | -5751.26 | -4608.11 | 0.026458 | 0.065642 | 46.37% | yes |
| selective-equal | -1749.29 | -1142.48 | 0.014489 | 0.038600 | 51.41% | yes |
| selective-fixed90 | -1221.31 | -718.82 | 0.011892 | 0.032595 | 52.14% | yes |
| selective-global | 9.64 | 45.68 | 0.002121 | 0.003387 | 14.23% | no |
| selective-item | -869.60 | -260.15 | -0.011222 | 0.030875 | 31.87% | no |
| selective-own | -761.10 | -359.66 | 0.017757 | 0.028060 | 34.41% | no |
| selective-projected | -336.34 | -173.77 | 0.010136 | 0.014212 | 12.28% | no |
| selective-q | -31959.36 | -28397.85 | -0.043876 | 0.096904 | 41.82% | no |
| selective-step90 | -1547.26 | -971.83 | 0.015011 | 0.038198 | 50.59% | no |
| selective-tuned | -1219.91 | -707.84 | 0.013641 | 0.034333 | 51.17% | yes |
| selective-window | -8183.62 | -6814.18 | 0.010320 | 0.072417 | 44.80% | no |

The controller cleared the cost comparison only against equal, fixed90, tuned and adaptive. **0 of 11** deployment comparisons cleared both statistical and cost requirements. [Measurement](cost.py) used 14 isolated processes per rotation, three rotations per phase, two phases. Every row was within absolute caps. [Repricing](meter_check.py) verifies all 84 row positions, raw-to-derived charges, model, inputs and replayed output hashes. It cannot authenticate the host counters. R37 bills use elapsed seconds × (1 + peak resident GiB) + writes in GiB, with median CPU as a separate gate. Every worker parses all matched blocks, but scored accounts are selected by future attendance for replay. These bills exclude full online warm-up for nonreturners. The new forecast cache reuses repeated daily topics while some legacy controls recompute each target. The q arm is a scalar residual update, a limited comparator for reinforcement learning. No equal tuning budget, optimal implementations, or lifecycle parity is established. Data preparation, match construction, development calibration and uncertainty analysis were not charged. A live donor service would have additional costs.

## Safety envelope

The new [projection](../../dmpm/dual_envelope.py) bounds the excess Brier against one frozen forecast b for **either** binary label. At tolerance t the feasible interval in [0,1] is bounded below by 1−√((1−b)²+t) and above by √(b²+t). The controller stayed within .01 on all trials and accounts, including worst-label assignments on fixed paths. The observed paired tail relative to global was .002862. Neither this guarantee nor a lower average rules out a larger marginal tail than another baseline.

For two references a and b, let R(p,a) be the worse excess over both labels. For each fixed α, minimize αR(p,a)+(1−α)R(p,b) separately at each target. Average these minima per day and per account, then take CVaR95. Monotonicity and convexity bound this by the larger worst-label paired CVaR versus the two references. The [certificate](certificate.py) takes the maximum across 21 globally fixed values of α only after aggregation. The adversarial labels may differ between references. The result applies to these fixed target schedules, context paths and forecasts independent of target answers.

| Reference pair | Targets with empty .01 intersection | Accounts affected | Lower bound on larger worst-label tail |
|---|---:|---:|---:|
| global and equal | 19,935 | 1,240 | .035372 |
| global and step90 | 15,071 | 905 | .032905 |

Both lower bounds exceed .01. Even an arbitrary common forecast cannot guarantee that worst-label target against both members of either pair on this panel. This makes the choice of safety reference substantive. It says nothing about inevitable failure on the actually observed labels. A next protocol should fix one operational fallback and retain all other baselines as empirical challenges, without relaxing an existing test after scoring.

## Exploratory reanalysis

[Follow-up code](followup.py) and [diagnostics](followup.json) reuse the test outcomes after the primary failure. The decision to stratify is post hoc. Development alone sets the two replacement constants, .447435 for any warm-up miss and .681962 for a perfect warm-up. Original coefficients assigned the weakest weight to perfect warm-ups. The new grouping changes both orientation and overall scale, so their individual contributions remain unresolved.

| Difference in micro-Brier | All | 932 complete pairs |
|---|---:|---:|
| Original own minus swapped | +170.74 | +242.69 |
| Recalibrated own minus swapped | −170.48 | −189.85 |
| Recalibrated own minus global | +3.95 | −27.98 |
| Capped recalibration minus capped swap | −129.82 | −144.14 |
| Capped recalibration minus global | −28.28 | −36.24 |

Capping the recalibrated prediction against global improved 2,330 accounts and harmed 1,534. Mean changes were −12.96 and −44.10 micro-Brier across the two banks. The exploratory simultaneous mean upper bound was **+19.29** micro-Brier. The marginal tail upper bound was .003635 against the .001 limit. The six exploratory contrasts do not account for model selection and have no deployment billing. In the perfect stratum, more accounts improved than lost yet mean loss increased by 23.25 micro-Brier. A fresh test should compare centered positive and negative slopes at the same average coefficient, include a capped swap, and fit the magnitude of rare harms separately before turning the policy on.

## Evidence and replay

* [Yu, Random Splits Overstate Knowledge Tracing](https://arxiv.org/abs/2612.17303) and [Pan et al., Beyond Closed Vocabularies](https://arxiv.org/abs/2612.14457) motivated the global time cutoff and family separation. [Garland](https://arxiv.org/abs/2612.17816) uses fictional biographies. Its swap design inspired a negative control here, without transferring a result about people.
* [Yu and Blanchard](https://arxiv.org/abs/2602.17918) study sequential abstention. Here a declined action still incurs the global fallback's loss. [Cheng](https://arxiv.org/abs/2609.39106) studies uncertain baselines. Our deterministic two-label bound is conditional on fixed paths and uses no bandit regret guarantee. These preprints inform design, not the evidence for the scores above.

From the repository root, use Python 3.12.15, NumPy 2.5.4 and psutil 7.2.2 to match this Windows run. Keep the source ZIP, packet directories and all identifiers outside the checkout. Use new local paths for each build. The frozen lock is already included. Check the regenerated pilot against it before proceeding.

```sh
python -B -m research.round49.source ../hlr.zip ../dev dev
python -B -m research.round49.develop ../dev
python -B -m research.round49.source ../hlr.zip ../final final
python -B -m research.round49.evaluate ../final research/round49/budget.json
python -B -m research.round49.followup ../dev ../final
python -B -m research.round49.cost ../final ../local-cost.json
python -B -m research.round49.evaluate ../final ../local-cost.json
python -B -m unittest discover -s tests -q
python -B -m research.round37.verify --archives
```

The archived meter requires identical score bytes. A local meter must target a new file. Expect time and cost variation. Both packets were rebuilt from the ZIP and their aggregate manifests, development lock, primary results and exploratory report reproduced exactly on this host. This is same-code replay. It does not substitute for an independent implementation or a fresh validation sample.
