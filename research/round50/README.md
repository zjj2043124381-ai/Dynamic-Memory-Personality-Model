# R50 · Which way should memory move a forecast?

**PARTIAL / BLOCKED** · [Registration](PROTOCOL.md) · [Model lock](MODEL_LOCK.md) · [Primary results](results.json) · [Bills](budget.json) · [Exploratory analysis](extension.json)

**主要发现**　以等权为中心，在同一批学生、相同时点和相同幅度下，模型选定方向的平均损失低于反向。以全局最优固定权重为起点时，选择性策略相对同名额反向调整的优势未获确认。把名义调权幅度从 10 提到 25 个百分点，两个留出分组的结果方向相反。选择性干预相对全局最优固定权重的平均 Brier 损失降低 0.000060，但最差 5% 学生的平均损失增加 0.000925。11 项部署对照中，风险和成本同时达标 0 项。

**错误预警**　执行全部调整会有 156 名学生的预测损失增加至少 0.008。选择性策略避开其中 109 人，仍有 47 人达到这个门槛。更便宜的追加方案在数学上限制了单次损害，减轻了极端损失，但以更多小额预测误差为代价。这里的损害指预测误差增加，不能推断学生的成绩或学习行为受到干预。

## Setting and data

We test a transfer hypothesis from [R49](../round49/README.md). Can learner history inform the **direction** of a forecast adjustment at a fixed magnitude? Does acting only on apparently favorable cases protect the people with the largest losses? This is an observational prediction study, with no treatment assignment to students.

Kuzilek, Hlosta and Zdrahal, [Open University Learning Analytics dataset](https://doi.org/10.24432/C5KK69), [UCI archive](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [data descriptor](https://www.nature.com/articles/sdata2017171) distinguishes submission date, banked work and scores. We grouped positive virtual learning environment activity into weekly counts of active days and derived non-banked submission and conditional passing indicators. No records, account identifiers, demographics or fitted per-account outputs are published.

The [initial registration](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/521e48eff77284c4bacf628fdaa83a94eaed397e) fixed the release, clock, targets and tests. The [second commit](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/7419902b27183b3e755bce2239bf05e323501e45) locked [fitted parameters](lock.json) and core policies before extracting the 2014J panel. Source schedules and registration metadata were visible. We exclude all earlier registrants in the release. No assurance of uniqueness beyond the supplied student key is possible.

| Cohort | Registered in six common modules | Active at day 98 | Excluded prior registrants | Already submitted | Scored |
|---|---:|---:|---:|---:|---:|
| 2013J development | 8,830 | 7,177 | 128 | 40 | 7,009 |
| 2014J test | 8,744 | 6,719 | 572 | 64 | 6,083 |

We fit on 4,183 and calibrated on 2,826 earlier students. Test banks A and B had 3,050 and 3,033 students, 3,039 pairs and five singletons in total. Each student had one target, the first tutor-marked assignment due after day 98 in the first alphabetically eligible module. Of these, 4,686 had a new submission through due date plus seven days. Non-submission is zero for this behavioral outcome only. No input uses a grade, assumed marking delay, later click or future withdrawal.

The [time-forward OULAD study by Lin et al.](https://doi.org/10.3390/app162412264) and [Yu's calendar-split preprint](https://arxiv.org/abs/2612.17303) motivate separate course presentations and explicit information clocks. One future presentation is only one temporal replication. Matching accounts and repeating a student bootstrap cannot establish robustness to arbitrary course drift. The task differs from Duolingo recall. It does not identify a mechanism of personality formation.

## Direction at fixed dose

The two experts use the same course, horizon and historical submission features. Activity covers fourteen weeks or the last two. At a center of 50% recent weight, a pair receives opposite weight changes, the same size within a pair. The sign favors the higher predicted residual times expert disagreement. The reversal uses exactly the same people, forecasts, exposure and per-person magnitude, with signs exchanged. Absolute probability displacement can differ between the two people. Their weight changes sum to zero.

For a fixed forecast b, change d and binary observation y, excess Brier is d² + 2d(b−y). A fair coin over opposite signs leaves d² in expectation. Averaging the probabilities instead removes this term and overstates the benefit of random allocation. [Implementation](../../dmpm/dose_policy.py) · [Both-label cap](../../dmpm/direction_limit.py).

| Nominal change in short weight | Mean actual absolute weight change | Mean absolute probability shift | Chosen Brier | Coin expected Brier | Reversed Brier |
|---|---:|---:|---:|---:|---:|
| .10 | .087987 | .003348 | 0.11023337 | .11039740 | 0.11056142 |
| .25 | .132188 | .004186 | .11022244 | .11040386 | 0.11058527 |

The safety cap reduces the nominal dose. Both orientations moved 6,078 forecasts at each width. Compared with reversal, mean loss was lower by 328.05 and 362.83 micro-Brier respectively. Simultaneous upper bounds on the differences were −95.98 and −95.69. Both chosen directions also beat equal on mean alone. The high-minus-low contrast was −10.92 with upper bound +23.62, with −37.54 on A and +15.84 on B. A direction signal need not imply a benefit from stronger adjustments. Tail gates failed even for the direction contrasts.

## The separate deployment decision

The primary optimal global **weight** is 1 on the short expert. This is a constant mixture rule with person-specific features, not a single probability for the population. Global and short have identical score hashes and are separate computational paths, not independent replications. A symmetric change of weight about 1 cannot remain in the convex mixture. The deployed experiment therefore tests a bounded residual in probability space around the global prediction. This allows leaving the experts' convex hull. The two probabilities in a pair change by equal and opposite amounts. Each remains within a worst-label excess .01 versus global, with numerical tolerance 1e−12.

[The controller](../../dmpm/dose_policy.py) uses a richer logistic forecast η to choose direction. At either hypothetical binary label the Brier change is known. Weighting both cases by η estimates expected benefit, adverse probability, conditional severity and the contribution of large errors. A pair abstains when either predicted probability of an increase ≥.008 exceeds .12, or when joint gain fails to cover harm, the extra quarter-weight on large harm and an action charge of .000025 per person. The quarter-weight is a decision penalty. Realized net utility subtracts the action charge only. These risks are forecasts, not upper confidence bounds.

Of 6,076 nonzero offers, 3,710 were taken. Compared with global, 1,984 students had lower loss, 1,726 higher, and 2,373 tied. Average gain and harm contributed 588.02 and 527.68 micro-Brier per test student. The raw difference favored selection by 60.34 and the hypothetical utility after charging favored it by 45.09. Real compute is billed separately. Not acting avoided 411.44 micro-Brier of harm while foregoing 462.40 of improvement. This explains why executing every proposal did better on mean by 50.96.

The primary comparison to global improved on A and B by 29.85 and 91.00 micro-Brier. The simultaneous upper bound was +24.87. Maximum loss was unchanged. Marginal CVaR95 rose from .756250 to .757175. Paired CVaR95 of individual increases was .005564. The first compares each policy's own worst students, the second measures the largest individual deteriorations.

### All primary methods

Lower is better. Changes are counts relative to global with 1e−14 tolerance. Bills are median process units within this panel. Direction probes were evaluated analytically and not separately billed.

| Method | Mean | CVaR95 | Max | Better / worse | Service / fit |
|---|---:|---:|---:|---:|---:|
| all | 0.10996470 | 0.757148 | 0.971637 | 3255 / 2821 | 0.2858 / 0.4967 |
| equal | 0.11038127 | 0.752997 | 0.939967 | 2950 / 3133 | 0.2335 / 0.3984 |
| fixed90 | 0.11000031 | 0.754400 | 0.963482 | 2950 / 3133 | 0.2355 / 0.3992 |
| flipped | 0.11015653 | 0.755434 | 0.978026 | 1726 / 1984 | 0.2817 / 0.5051 |
| global | 0.11007600 | 0.756250 | 0.975864 | 0 / 0 | 0.2307 / 0.4186 |
| high | 0.11022244 | 0.754182 | 0.949967 | 2950 / 3133 | — |
| high_rev | 0.11058527 | 0.752555 | 0.930020 | 2950 / 3133 | — |
| long | 0.11239584 | 0.766776 | 0.917121 | 2950 / 3133 | 0.2223 / 0.3710 |
| low | 0.11023337 | 0.753666 | 0.945819 | 2950 / 3133 | — |
| low_rev | 0.11056142 | 0.752876 | 0.934134 | 2950 / 3133 | — |
| prior | 0.18425751 | 0.590021 | 0.756822 | 1041 / 5042 | 0.2063 / 0.2177 |
| recency | 0.11006535 | 0.756089 | 0.964969 | 3014 / 3068 | 0.2184 / 0.3736 |
| reverse | 0.11022598 | 0.755573 | 0.980100 | 2821 / 3255 | 0.2718 / 0.4893 |
| rich | 0.11298722 | 0.798816 | 0.973064 | 3745 / 2337 | 0.2342 / 0.4029 |
| selective | 0.11001566 | 0.757175 | 0.975864 | 1984 / 1726 | 0.2978 / 0.5048 |
| short | 0.11007600 | 0.756250 | 0.975864 | 0 / 0 | 0.2177 / 0.3710 |

### Confirmatory comparisons

Candidate minus reference. Only the mean columns use micro-Brier. Marginal and paired tail upper bounds are in Brier units. The last risk column is the upper bound on the share with higher loss. [Code](evaluate.py) resamples whole within-module, within-bank pairs and singletons 2,000 times, PCG64 seed 50001. It uses the [R49 simultaneous basic bootstrap](../round49/risk.py) over 16 contrasts and four endpoints. This conditions on the fitted predictors, observed modules, pairing, cohort and independence across blocks. It is not a finite-sample coverage guarantee. [Bai and Jin](https://arxiv.org/abs/2603.24704) and [Huang et al.](https://arxiv.org/abs/2602.13660) motivate selective and tail-sensitive risk analysis, but their preprints' guarantees are not imported into this cross-term experiment.

| Contrast | Mean Δ µ | Upper µ | Upper marginal | Upper paired | Upper incidence | Budget pass |
|---|---:|---:|---:|---:|---:|---|
| high-equal | -158.82 | -25.30 | 0.002601 | 0.009636 | 48.08% | — |
| high-high_rev | -362.83 | -95.69 | 0.004471 | 0.019178 | 48.08% | — |
| high-low | -10.92 | 23.62 | 0.000890 | 0.002831 | 28.55% | — |
| low-equal | -147.90 | -31.92 | 0.001887 | 0.008259 | 48.08% | — |
| low-low_rev | -328.05 | -95.98 | 0.003188 | 0.016441 | 48.08% | — |
| selective-all | 50.96 | 128.85 | 0.000814 | 0.006315 | 22.50% | no |
| selective-equal | -365.60 | 552.45 | 0.013440 | 0.063674 | 50.44% | no |
| selective-fixed90 | 15.35 | 226.58 | 0.005238 | 0.014867 | 48.72% | no |
| selective-flipped | -140.86 | 29.58 | 0.004025 | 0.012193 | 30.17% | no |
| selective-global | -60.34 | 24.87 | 0.001931 | 0.006123 | 30.17% | no |
| selective-long | -2380.18 | -554.42 | 0.006257 | 0.117271 | 50.44% | no |
| selective-prior | -74241.84 | -67736.35 | 0.192500 | 0.347454 | 18.64% | no |
| selective-recency | -49.68 | 601.98 | 0.008651 | 0.049027 | 50.12% | no |
| selective-reverse | -210.32 | -23.83 | 0.004035 | 0.012782 | 47.94% | no |
| selective-rich | -2971.56 | -158.88 | -0.030328 | 0.220596 | 63.35% | no |
| selective-short | -60.34 | 24.87 | 0.001931 | 0.006123 | 30.17% | no |

**0/11 deployment comparisons passed the joint gate.** For each comparator, require the candidate to cost no more on each matched run, with no higher median CPU, in both phases. The [meter](cost.py) starts clean processes for three order rotations of twelve arms per phase. Service loads each arm's parameters. Fresh fit estimates the necessary models from prepared rows. Both include scoring, serialization and a flushed local loss vector. The tariff is elapsed seconds × (1 + peak resident GiB) + written GiB. All 72 rows stayed under the absolute caps. The selective service median was 0.2978 versus 0.2307 for global. Common raw extraction, match construction, development design and resampling are excluded. Host noise, model implementation and process start-up affect these measurements. Repricing checks consistency of recorded counters, not their authenticity or full lifecycle costs.

## Conditional grade check

Among 4,685 timely submissions with a known grade, 4,561 scored at least 40. One submission lacked a grade. The original matching is retained, even when a partner's grade is absent. Pair conservation need not persist in the scored subset. The model was independently trained for this endpoint using earlier students. Mean Brier was .0261315 for selective, .0261405 for global and .0259307 for long. Only six offers would produce a large error, three after selection. The submission findings do not generalize automatically to learning performance. No independent budget or significance claim is made for grades.

## Exploratory diagnostics after scoring

[Additional analysis](extension.py) and [aggregate results](extension.json) use the same 2014J observations. They cannot confirm a new policy.

**What did the alert identify?** Executing all would lead to 156 large increases in loss. Abstention prevented 109 and left 47 among 3,710 active offers. The 2,366 abstentions exceed the 1,379 people for whom **either label could even give a large increase**. Ranking all of these ahead of impossible cases would give perfect recall without distinguishing anyone within the support. The [reachability audit](reachable.py) evaluates only this support. Its budgets count alert slots for individuals, not executable pair decisions. Fractional hits split tied scores.

| Ranking | Expected hits at 137 slots | At 833 slots | AUROC | Probability Brier |
|---|---:|---:|---:|---:|
| Uniform | 15.50 | 94.23 | — | — |
| Maximum possible excess | 11.65 | 87.00 | .4806 | — |
| Global probability of the adverse label | 32.86 | 126.38 | .6746 | .098400 |
| Rich probability of the adverse label | 36.00 | 123.00 | .6690 | .096691 |

Rich probabilities were closer on Brier but did not consistently rank people better. The high-risk set's observed frequency was 11.31%, compared with estimates of 12.65% for rich and 15.45% for global.

**Can a cheap rule protect the tail?** In this panel the locked global optimum is short. An exploratory one-expert rule moves forecasts at or beyond .20/.80 toward .5 by .0039 when recent activity has moved in the same direction as confidence relative to the older twelve weeks. A simpler control applies the same step to every extreme. Either rule bounds single-response adverse change by .0039 × (.4 + .0039) = .00157521. Their zero large-error counts follow by construction. This does not establish learned identification.

| Method | Mean | CVaR95 | Max | Better / worse vs global | Large | Service / fit |
|---|---:|---:|---:|---:|---:|---:|
| brake | 0.11013668 | 0.753415 | 0.968174 | 125 / 1724 | 0 | 0.3768 / 0.4062 |
| fixed90 | 0.11000031 | 0.754400 | 0.963482 | 2950 / 3133 | 309 | 0.4004 / 0.4250 |
| global | 0.11007600 | 0.756250 | 0.975864 | 0 / 0 | 0 | 0.3781 / 0.4327 |
| recency | 0.11006535 | 0.756089 | 0.964969 | 3014 / 3068 | 861 | 0.3823 / 0.4054 |
| selective | 0.11001566 | 0.757175 | 0.975864 | 1984 / 1726 | 47 | 0.4668 / 0.5139 |
| short | 0.11007600 | 0.756250 | 0.975864 | 0 / 0 | 0 | 0.3744 / 0.4031 |
| squeeze | 0.11024306 | 0.749555 | 0.968174 | 301 / 3595 | 0 | 0.3747 / 0.4125 |

The trend rule reduced the worst 5% mean by .002834 and maximum loss by .007690 versus short, at the expense of 60.67 micro-Brier in mean loss. It helped 125 and hurt 1,724. The unconditional rule improved the tail more but had a worse mean. The trend rule passed the separate 42-row cost comparison only versus fixed90 and selective. Compare costs within a panel only. The exploratory worker loads an additional analysis module. Its absolute bills cannot be pooled with the main run. The five exploratory contrasts use a separate bootstrap with seed 50002, which does not correct for deciding to try this rule after seeing primary outcomes.

### Can we screen before evaluating the rich expert?

The 1,379 people above were identified **after** the rich expert had chosen a direction. To screen earlier, the [two-sided calculation](reachable.py) first uses only the long and short forecasts and the locked weight. For baseline b and common absolute proposal d, the maximum excess over both signs and both labels is d(2 max(b, 1−b) + d). At the threshold we conservatively consider both factored and squared-loss arithmetic. A pair is eligible for a large error if either member can reach the cutoff. This includes 2,656 people who can individually reach it, across 1,539 pairs (3,078 people including partners).

We tested two policies on the same 2014J sample. Each applies the original selective rule on one subset and keeps the global prediction elsewhere. **Excluded** evaluates the rich expert only on nonzero pairs where a large error is impossible. **Possible** evaluates it only on pairs where at least one member could suffer such an error. These are separate decisions. All rows use all 6,083 people, including unchanged forecasts.

| Policy | Rich evaluations | Adjusted | Better / worse | Large increases | Mean | Worst 5% loss | Worst 5% increase | Largest increase |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Global | 0 | 0 | 0 / 0 | 0 | .11007600 | .756250 | 0 | 0 |
| Selective | 6,083 | 3,710 | 1,984 / 1,726 | 47 | .11001566 | .757175 | .005564 | .010000 |
| Excluded | 2,998 | 2,212 | 1,196 / 1,016 | 0 | .11006208 | .756651 | .003049 | .007887 |
| Possible | 3,078 | 1,498 | 788 / 710 | 47 | .11002959 | .756774 | .004708 | .010000 |

Excluded avoided all large increases by construction. Versus selective it also reduced the paired worst 5% increase by 45.2%. Compared with global, its mean gain was only 13.93 micro-Brier before the action charge and 4.84 after it. The worst 5% absolute loss rose by .000401 and the maximum absolute loss was unchanged. Neither screened rule beat fixed90 on the mean.

In this [separate 42-run panel](screen.json), seven methods used the same metering rules. Excluded's median service / refit bills were .245768 / .409909, versus .266907 / .414532 for selective and .202269 / .339624 for global. Excluded cost more than selective on the first rotation in each phase and had higher median refit CPU (343.75 vs 296.875 ms). It passed **0/6** strict comparisons. Reducing calls alone does not establish savings. Diagnostics are computed outside the workers. No new confirmatory claim or re-ranking of the primary results follows from this panel.

For a sensitivity check on delayed outcomes, keep the same full denominator. If a fraction at most γ has a late loss increment bounded by H each, the mean can rise by γH and the worst 5% mean by up to min(1, γ/.05)H. With 40 initially equal losses, one late increment of .08 changes the mean by .002 and the worst two by .04. This is a constructed example, not an observed OULAD delay.

## What to test next

Freeze a third-cohort protocol before opening outcomes. Use a common cheap predictor to eliminate impossible severe losses analytically. Spend the same small number of richer evaluations on random feasible cases, risk-ranked feasible cases, or predicted incremental benefit. Measure both mistakes averted and beneficial corrections missed. Keep a no-change choice and an unconditional shrinkage control. Predeclare which absolute tail improvement justifies which average cost, keep the fixed90 and recency controls, and require empirical cost parity. Do not count this cohort again as new evidence.

## Reproduction

Use the unmodified [UCI ZIP](https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip) as `../oulad.zip` outside the repository. This run used Python 3.12.15, NumPy 2.5.4 and psutil 7.2.2 on Windows with one BLAS thread. No raw data are needed for repository tests. Run from the root.

```sh
python -B -m unittest discover -s tests -q
python -B -m research.round37.verify --archives
python -B -m research.round50.verify ../oulad.zip
```

[Verification](verify.py) creates temporary packets next to the ZIP, refits both endpoints and replays the primary analysis and both exploratory panels against the stored bills. On the study host these reproduced exactly. This is same-code reproduction. Other runtimes may differ in floating-point bytes. For new timing runs use unused paths for the two private packet directories and all local output files, with dev and test as sibling directories named as shown.

```sh
python -B -m research.round50.source ../oulad.zip ../dev dev
python -B -m research.round50.train ../dev
python -B -m research.round50.source ../oulad.zip ../test test
python -B -m research.round50.cost ../test ../local-cost.json
python -B -m research.round50.evaluate ../test ../local-cost.json
python -B -m research.round50.extension ../test ../local-extension.json
python -B -m research.round50.reachable ../test ../local-screen.json
```

Verify the regenerated training output against the lock before test evaluation. Fresh timings vary. Keep the three timing panels separate and all per-student packets private. To reproduce the paired tail columns from the prepared packets, run this in Python from the repository root.

```python
import json
from research.round50 import cost, reachable, source
from research.round50.diagnostic import _tail
from statistics import fmean
_, groups = source.read('../test','test')
_, losses = reachable.prescreen(groups, json.loads(cost.PARAMS.read_bytes())['models']['1'])
for arm in ('excluded','possible','selective'):
    delta = [p-b for p,b in zip(losses[arm], losses['global'], strict=True)]
    print(arm, fmean(delta), _tail(delta), max(delta))
```
