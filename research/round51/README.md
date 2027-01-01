# R51 | Who should receive a forecast correction?

**PARTIAL / BLOCKED** · [Registration](PROTOCOL.md) · [Model lock](MODEL_LOCK.md) · [Results](results.json) · [Primary costs](budget.json) · [Exploratory panel](extension.json)

**主要发现**　在 2,754 个后期首次出现的学习账号中，按批次分配 673 个固定幅度的纠错名额。联合排序的平均 Brier 损失比等名额均匀随机分配的精确期望低 0.000110，比全局固定组合低 0.000214。相对全局组合，390 人改善、283 人受损，2,081 人未调整。严格费用与风险同时通过 **0/17**。

**主要限制**　固定名额下，加入严重损害罚项、去掉罚项、允许放弃名额，选中的人完全相同。本轮没有识别出罚项的独立贡献。即使提前知道答案、自由决定方向，并在每批内部重新分配位移，只要保持原始预测、名额上限、位移总量和个人风险上界，最低平均损失仍高于指数衰减基线。这里的损失只指预测误差。

**方向复核（事后）**　在没有拿到名额的账号中，模型对上调和下调的预估净收益几乎一样。按实际标签回算，上调平均会增加损失，下调则有净收益。两组都不能直接替换现有名单。新课期应在分配名额前分别校准两个方向，并在相同名额上限下允许放弃。

## Evidence and clock

[Stanford SNAP](https://snap.stanford.edu/data/act-mooc.html) provides anonymous course activity records. We used only the action table from Kumar, Zhang and Leskovec's [KDD 2019 study](https://arxiv.org/abs/1908.01207). The archive has 411,749 actions and 7,047 user keys. No event-level rows, account IDs or individual predictions are published. We do not use the supplied dropout field or the separate feature table.

We transferred the question from [R50](../round50/README.md), then fit new models. The [registration](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/d73d93072521adbb95f1e71c60ba08e3d03dcd20) followed inspection of schema, duration and first-entry counts. [Parameters and policies](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/c200c49e7ef93c2d2d99578ca7e82333e3eb8383) were committed before constructing the test packet. The [importer](source.py) deduplicates identical account, second and target triples. Each account has one opportunity. Day zero is relative to the dataset start. An account first seen on day d receives a prediction at the start of d+2 based on activity during days d and d+1. The label is any recorded activity during days d+2 and d+3. The first observation day can be partial.

| First observed | Use | Accounts |
|---|---|---:|
| Days 0–4 | Fit / calibrate | 2,232 / 1,097 |
| Days 5–7 | Excluded between cohorts | 744 |
| Days 8–25 | Test A / B | 1,339 / 1,415 |
| Days 26–29 | Excluded for follow-up | 220 |

Of the 2,754 test accounts, 943 returned in the label window. The banks are hash partitions within 18 entry days. This temporal holdout tests a later intake of the same stream. It cannot establish generalization to a second course, causal effects on learning, long-term memory change or personality. Calendar drift and dependence across adjacent days remain plausible.

[Yu's timing study](https://arxiv.org/abs/2612.17303) motivated calendar separation. [Kamran et al.](https://proceedings.mlr.press/v238/kamran24a.html) discuss prioritization with scarce resources. [Alves et al.](https://arxiv.org/abs/2403.06906) motivate contemporaneous capacity constraints. Here the intervention is a numerical forecast change. Both squared losses can be computed from the same recorded label. There is no treatment-effect estimator.

## What the controller can actually know

One cohort and bank at a time, [the controller](../../dmpm/quota_memory.py) offers the same signed 0.005 probability change to a given account across fixed-slot methods. The direction points toward the compact predictor, positive on ties. Each batch selects exactly floor(n/4). The 36 floors give 673 actions, total movement 3.365 and individual worst-label increase bounded by .009825. This fixes a common risk ceiling, not the realized harm, number of predictions computed or runtime.

Let b be the calibration-optimal global blend with 47.0635% last-day weight. A single global weight still gives different predictions to different people. For shift h, excess Brier at outcome y is h² + 2h(b−y). Given a forecast η of label 1, enumerate both outcomes to derive expected favorable improvement G, probability q of adverse change, adverse magnitude H and severe burden S = qH when H ≥ .008, zero otherwise. The score is G − qH − .25 S. The controller derives all terms from one probability and the candidate action. It does not train three independent output heads.

For a signed step h toward η (positive on ties), let d = |h| = .005. Then G − qH equals 2h(η−b) − h² = 2d|η−b| − d². Without the penalty this ranks by expert disagreement. Only **two** of all 2,754 fixed-direction offers could cross .008. One actually would. The penalized, unpenalized and optional methods selected the same 673 accounts, with identical losses. The full 18 arms yield only 16 unique loss vectors. Exact floating-point ties retain the hash order.

| On the 673 selected accounts | Predicted | Observed |
|---|---:|---:|
| Adverse changes | 240.76 | 283 |
| Gross improvement summed over people | 2.10872 | 1.86420 |
| Harm summed over people | 1.09705 | 1.27495 |
| Difference before action fees | 1.01166 | .58925 |

The controller underestimated error frequency among selected people (35.77% versus 42.05%). Its mean loss improved by 213.96 micro-Brier per test account relative to global, or 207.85 after a hypothetical .000025 charge per step. Selection left 4.55991 of favorable changes and 3.97477 of adverse changes unrealized. Applying every proposal improved the mean further but exceeded the quota and raised tail loss.

## All registered comparisons

Lower Brier is better. Tail is each policy's worst 5% average with fractional weight at the cutoff. Better / worse counts compare to global. Bills are within-panel median tariff units. The last column is the simultaneous upper bound on the **joint minus comparator** mean in micro-Brier. An upper bound of 1,000,000 is the conservative fallback for a degenerate contrast.

| Method | Mean | Tail | Maximum | Better / worse | Serve / refit | Upper µ |
|---|---:|---:|---:|---:|---:|---:|
| decay | 0.20259284 | 0.564620 | 0.926990 | 1647 / 1107 | 0.1790 / 0.3150 | 5528.91 |
| compact | 0.20313043 | 0.595680 | 0.796185 | 1599 / 1155 | 0.1766 / 0.3017 | 6685.76 |
| fixed90 | 0.20412174 | 0.517660 | 0.865373 | 1126 / 1628 | 0.1780 / 0.3034 | 1682.18 |
| rich | 0.20423304 | 0.628011 | 0.907617 | 1619 / 1135 | 0.1822 / 0.3274 | 6303.19 |
| short | 0.20427597 | 0.516123 | 0.874379 | 1126 / 1628 | 0.1836 / 0.2973 | 1829.40 |
| all | 0.20435118 | 0.539039 | 0.818164 | 1599 / 1155 | 0.1793 / 0.3159 | 413.84 |
| joint | 0.20456365 | 0.534616 | 0.818164 | 390 / 283 | 0.1853 / 0.3272 | — |
| net | 0.20456365 | 0.534616 | 0.818164 | 390 / 283 | 0.1839 / 0.3149 | 1000000.00 |
| optional | 0.20456365 | 0.534616 | 0.818164 | 390 / 283 | 0.1834 / 0.3296 | 1000000.00 |
| wide | 0.20456388 | 0.535328 | 0.818164 | 418 / 255 | 0.1993 / 0.3610 | 96.28 |
| prob | 0.20457722 | 0.539590 | 0.827234 | 526 / 147 | 0.1907 / 0.3223 | 132.82 |
| gain | 0.20462576 | 0.534590 | 0.818164 | 352 / 321 | 0.1855 / 0.3126 | 13.02 |
| equal | 0.20466464 | 0.533686 | 0.829815 | 1126 / 1628 | 0.1832 / 0.3037 | -0.42 |
| random | 0.20473097 | 0.535991 | 0.818164 | 370 / 303 | 0.1917 / 0.3232 | -33.61 |
| global | 0.20477761 | 0.534927 | 0.827234 | 0 / 0 | 0.1782 / 0.3104 | -99.98 |
| severity | 0.20482517 | 0.533025 | 0.818164 | 191 / 482 | 0.1870 / 0.3186 | -104.06 |
| long | 0.20795288 | 0.561290 | 0.869619 | 1628 / 1126 | 0.1771 / 0.3033 | -1878.23 |
| prior | 0.22581795 | 0.399487 | 0.399487 | 934 / 1820 | 0.1703 / 0.1763 | -12097.38 |

The fixed-seat comparisons include a single random realization, low error probability, low severity, high expected gain, expected net gain, joint and wide. Wide evaluates a larger model for every ranking decision. The optional and all arms have separate coverage rules. The global, prior, equal, fixed90, long, short, decay, compact and rich arms are direct forecasts. Decay weights older bins exponentially with a 12-hour half-life.

**Random allocation.** The [conditional audit](randomization.py) computes mean and variance for sampling without replacement in each batch. The uniform mean is .20467373. Its conditional standard deviation is 36.83 micro-Brier. This describes roster variation on the fixed panel and cannot replace the day-level uncertainty calculation. The gain over that expectation is 110.08 micro-Brier, distinct from the gain of 167.32 over the one registered random roster. Across 1,024 simulated rosters, the average worst 5% individual increase was .005996 versus .005502 for joint. The exact probability that a random allocation encounters no severe increase was **75%**. Zero severe errors here is weak evidence about rare-event prediction.

**Uncertainty.** The [day bootstrap](../round49/risk.py) resamples whole days with both banks together, 2,000 draws and one 95% simultaneous basic upper limit across 17 comparisons and four endpoints. This is approximate with only 18 days. The registered statistical and utility requirements held against global and the frozen random roster. Against equal, the mean upper was −0.42 micro-Brier, but the marginal tail upper was .001679, above .001. Against global the marginal tail fell .000311 in sample, but its upper bound was +.000142. This does not certify an absolute tail improvement. The 5% largest **increases relative to global** averaged .005502, despite the smaller marginal tail. The maximum individual increase was .007381.

**Cost.** The [meter](cost.py) used 108 separate scored runs, three rotations of 18 arms in two phases. Service loads only the needed parameters. Fresh refit starts from prepared histories. Elapsed seconds × (1 + peak resident GiB) + written GiB includes inference, ranking, serialization and flush. Require caps, no greater median CPU and no higher charge on any matched run, in both phases. Service passed only against wide. Refit passed none. Common raw extraction, tuning, bootstrap and external infrastructure are outside the meter. Repricing archived counters does not verify hardware. This distinction is relevant to [query-dependent memory budgeting](https://arxiv.org/abs/2602.06025) and [cost-aware risk routing](https://arxiv.org/abs/2605.12001). We import no distribution-free guarantee.

## Direction errors after selection

This [post hoc audit](direction.py) reuses the locked forecasts and labels. Positive figures are net savings per account **within the row** in micro-Brier, after the 25 micro-Brier action fee. We omit the severe penalty from both savings columns. Withheld rows describe what the same signed step would have done on the recorded label. These hypothetical corrections were never charged to the evaluated roster.

| Offer | Accounts | Expected / actual errors | Expected net | Observed net | Bank A / B net | Leave-one-day range |
|---|---:|---:|---:|---:|---:|---:|
| Selected up | 345 | 128.04 / 162 | 1669.79 | 685.47 | 666.74 / 700.93 | 543.28 to 858.38 |
| Selected down | 328 | 112.72 / 121 | 1276.71 | 1024.21 | 827.08 / 1238.92 | 924.21 to 1142.89 |
| Withheld up | 749 | 445.32 / 491 | 339.52 | −270.31 | −386.37 / −169.05 | −316.50 to −234.33 |
| Withheld down | 1,332 | 409.44 / 381 | 338.76 | 552.24 | 533.23 / 571.08 | 505.00 to 619.34 |

Both banks and all 18 deletions of one day at a time preserve the signs. We omit both banks together without changing any other batch. These ranges measure sensitivity to one day. They provide no simultaneous confidence guarantee. The average withheld downward offer still earned less than the average selected upward offer. This does not establish a profitable quota swap.

For a signed step h, realized savings minus forecast savings equals 2h(y−η). The total overestimate on selected accounts is therefore .01 times the error-count shortfall, or about .42241 Brier in total. The two discrepancies reflect the same error. Upward corrections account for about 80.4% of the discrepancy. Whether selection, calendar shift or predictor misspecification drove it remains open.

A [20-person counterexample](../../tests/test_r51_results.py) holds both models' marginal calibration and mean losses fixed. Only the outcome counts within their joint cells change. Exactly the same five accounts are chosen in both cases, yet net value per selected account switches from +.00195 to −.00205. Following [Zhao et al.](https://arxiv.org/abs/2107.05719) and [Hébert-Johnson et al.](https://proceedings.mlr.press/v80/hebert-johnson18a.html), predefine audits by offer direction, selection and score range on a new course. A rule using both forecasts and the other accounts in the batch cannot rely on marginal calibration alone.

## Why better ranking cannot close this gap

After scoring, we used labels to bound what could be achieved under the original constraints. These procedures are unavailable at prediction time.

| Hindsight relaxation | Best raw mean Brier |
|---|---:|
| Pick the best people at fixed signs and fixed step | .20344896 |
| Also choose either sign | .20317386 |
| Also redistribute displacement within batches | .20301834 |
| Actual exponential decay control | .20259284 |

[Fixed-step optimization](ceiling.py) takes the k lowest realized increments in each batch. The best assignments still fill the quota if vacancies are allowed. Even with perfect labels, matching decay after fees at one common step would require at least .006840. Its worst-label bound over the full prediction domain would be .013453, above the registered .009825.

[Variable movement](movement.py) permits up to k people per batch, the original batch displacement sum and the same personal cap. With realized residual v = |y−b| the favorable shift s gives gain 2vs−s². The adverse loss is s(2(1−v)+s). The feasible radius and gain at a given step both increase with v. Thus the k largest residuals suffice. A common multiplier λ within each batch gives s = min(radius, max(0,v−λ)). This relaxation spent the full displacement on 296 accounts. Even with **zero fees**, the mean is 425.50 micro-Brier worse than decay. Charging that allocation afterward does not establish the optimum under action fees.

## Exploratory change of anchor

The [second panel](extension.py) uses the better observed decay baseline on the same test set. We retained the step and slot counts, but changed both anchor and sign policy. Each adjustment starts toward .5, downward on ties. It may cross the center. The adverse increment is at most .005025 so a zero severe count follows by construction. We used a 20-cell calibration residual table with shrinkage of 40, and tested whether ranking by expected loss reduction plus a quarter of expected excess reduction over a fixed development 95th percentile helped. The excess term is a proxy, not a direct estimate of CVaR.

| Around decay | Mean | Tail | Improved / harmed vs decay |
|---|---:|---:|---:|
| No change | .20259284 | .564620 | 0 / 0 |
| Single hash-uniform roster | .20265953 | .563246 | 205 / 468 |
| Largest distance from .5 | .20263940 | .557988 | 159 / 514 |
| Expected improvement | .20266340 | .562745 | 200 / 473 |
| Tail-aware score | .20266992 | .559892 | 184 / 489 |

Tail-aware ranking reduced the marginal worst 5% by .004728 relative to decay, while mean loss rose .000077. It hurt 489 of 673 selected people. The simple extreme rule had a lower mean and lower marginal tail than the learned ranking. The separate [66 measurements](extension.json) passed 0/10 strict comparisons. No pooling of costs or inference across panels. Neither the choice of anchor nor this scoring rule has independent confirmation.

There is a reason to retain the extreme rule. For this inward step, worst-case Brier increase over both labels is .005025 − .01|b−.5|. Taking the k smallest increases in each batch minimizes every ordered worst-case increase when each outcome can take its adverse value independently. This bounds upper tails of paired increases. It does not guarantee a smaller observed mean, a lower absolute loss tail or fewer people harmed. In this panel the extreme rule hurt 25 more people than the tail-aware rule.

## Reproduce and extend

Use the [official archive](https://snap.stanford.edu/data/act-mooc.tar.gz) outside the checkout. The study ran on Windows with Python 3.12.15, NumPy 2.5.4, psutil 7.2.2 and single-threaded BLAS. The [replay](verify.py) regenerates both private packets in a temporary folder, refits the models, computes scores and rechecks both stored ledgers. It also prints the four directional groups after checking their totals against the original results. Use the recorded environment for byte-level comparisons. The following commands run at repository root.

```sh
python -B -m unittest discover -s tests -q
python -B -m research.round37.verify --archives
python -B -m research.round51.verify ../act-mooc.tar.gz
```

For new measurements use fresh paths. Keep the local packets and individual data private. Compare the regenerated local-lock.json to the committed lock.json before constructing the test packet. The primary meter and evaluator read the committed lock. Fresh timings and therefore cost verdicts may change.

```sh
python -B -m research.round51.source ../act-mooc.tar.gz ../dev dev
python -B -m research.round51.train ../dev ../local-lock.json
python -B -m research.round51.source ../act-mooc.tar.gz ../test test
python -B -m research.round51.cost ../test ../local-budget.json
python -B -m research.round51.evaluate ../test ../local-budget.json ../local-results.json
python -B -m research.round51.extension ../test ../local-extension.json
```

Next, register a competitive anchor using development data only. Test a sign and an abstention rule at the same spending ceiling for all arms. A fixed .005 step with .000025 price needs an expected directional residual greater than .005 for positive net value. Audit this margin out of sample, especially among selected people. Retain an extreme-confidence control and recruit a different course with enough attainable severe errors before claiming tail discrimination.
