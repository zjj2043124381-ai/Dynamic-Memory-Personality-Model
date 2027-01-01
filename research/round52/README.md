# R52 | When to strengthen, weaken or keep older evidence

**PARTIAL / BLOCKED** · [Registration](PROTOCOL.md) · [Model lock](MODEL_LOCK.md) · [Primary results](results.json) · [Resource ledger](budget.json) · [Previous experiment](../round51/README.md)

**结论**　巴西数据上开发的策略在四所大学八门新课中未能稳定迁移。554 个合格账号中，增强旧证据 18 人、削弱 32 人、维持 504 人。相对维持原预测，23 人改善、27 人受损，计入行动费后平均净收益为负。13 项比较无一同时满足费用、收益和风险要求。

**原因**　模型高估了削弱旧证据并下调回访概率的收益。这 23 人中有 17 人预测变差。另有 9 人在削弱旧证据后回访概率上调，平均获益。决策前应先区分旧证据与近期证据的相对方向。即使完全知道答案，受限于原始预测和允许的移动幅度，最小均损仍为 0.290364，追不上七天半衰期的指数衰减模型 0.188050。

**新线索**　在同一批数据上追加实验，个人历史与同伴转移率各占一半，均损降至 0.165378，但最差 5% 的均损上升。以指数衰减为起点，先筛选再估值，把逐人详细预测从 554 次降到 135 次，均损降至 0.187626，未通过严格费用检验。追加分析均需换课复验。

## What was tested

The outcome is a recorded view during the next week, one binary forecast per eligible account. A higher forecast error does not establish educational harm, an effect on learning, forgetting in the brain or a change in personality. Every intervention changes only a number. Both forecast losses are observable on the same label.

The [registration](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/f79ddac0bc94e52dd1568cc367c57daec4f527a3) followed inspection of schemas, archive sizes and checksums, timestamp spans, action vocabulary and key overlap. The [second commit](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/acb39455932e73d70e4e961ab7e0d7e3a1eb221e) pinned the importer, policies, fitted values and two sensitivity controls before building any ILEDA label packet. Test files were available locally, with procedural isolation. No blind third-party custodian. Later analyses below reused the scored courses and have no independent confirmation.

**Development.** Bernardo Pereira Nunes, [Moodle Course Logs of a Brazilian Higher Education Institution, v1](https://doi.org/10.6084/m9.figshare.7335860.v1). The [version record](https://api.datacite.org/dois/10.6084/m9.figshare.7335860.v1) lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The Figshare API license field was empty when checked. Of 21 offerings from seven courses, 17 met the ten-viewer start rule. We excluded 2,397 out-of-semester views and 182 repeat enrollments. There were 874 unique fit accounts in 2017 and 393 calibration accounts in the first half of 2018. The last fit label window ended before the first calibration course clock.

**External test.** Sonsoles López-Pernas and colleagues, [University Learning Management System xAPI data for the ILEDA project](https://zenodo.org/records/10114515), 2023, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Only aggregate analyses of the transformed activity records are published. Apply the source attribution and share-alike terms to any adapted ILEDA data. The [metadata](https://zenodo.org/records/10114515/files/ILEDA_metadata.pdf) describe eight courses. Across 306,741 records and 829 distinct account keys, 11 had no viewed event, 239 first viewed after the prefix and 25 viewed before the course clock but never on days 0–20. The remaining 554 had no duplicate keys across courses. We did not link identities between datasets.

The [importer](source.py) starts each course on the date of its tenth distinct viewer. It compresses repeat views into 21 daily bits, filters to accounts with ≥1 of these bits set and predicts any view on days 21–27. The date is local as supplied in Brazil, UTC in ILEDA. No grades, receipt events or future-day filtering. The most recent view in each test course is at least 66 days beyond day 27, which does not exclude individual censoring. The meaning of viewed differs by site. BMU recorded only quiz views under this verb. UL had no returns among its 27 early eligible accounts, despite views by other accounts during the label windows. One UEF course contributes 251 of 554 accounts. These differences limit behavioral interpretation.

[Schwerter et al.](https://arxiv.org/abs/2604.22812) motivate reporting cross-institution failures. [Time-split evidence](https://arxiv.org/abs/2612.17303) and [cross-cohort updating](https://arxiv.org/abs/2604.19279) motivate separating mature prior labels from new-course history. [MemoryKT](https://arxiv.org/abs/2508.08122) studies personalized forgetting on correctness data. Here we can test how to weight records, without observing latent recall. [Decision calibration](https://arxiv.org/abs/2107.05719) motivates checking selected actions separately. [Budgeted deferral](https://arxiv.org/abs/2510.26706) and [BudgetMem](https://arxiv.org/abs/2602.06025) motivate explicit work counts alongside process bills. Their settings and guarantees do not transfer automatically.

## Locked decision rule

The [model](../../dmpm/signed_memory.py) estimates return rates L from older activity and R from recent activity. A 20-observation prior smooths each count bin. Calendar calibration selects old weight 0.605529. The baseline b is a blend of L and R. A prefix-only course shift can transport both endpoints. Its calibration multiplier was zero, so global and anchor coincide. This is why we locked full-shift controls before generating external outcomes. The estimator adds a shrunk residual indexed by the three weekly activity bins. A course shift or residual is a forecast adjustment, with no label access from that course.

Strengthening increases the coefficient on L. The probability can go down when L < R. With signed change h = ±.005, incremental Brier loss under label y is h² + 2h(b−y). We enumerate both labels to estimate the chance of adverse movement, conditional harm and favorable gain, all derived from one estimated probability. Keeping the forecast costs zero and changes none of those losses. Moving costs .000025 Brier. For a probability uncertainty radius of .02 the worst expected gain uses the lower endpoint for a positive move and the upper endpoint for a negative move. We require strictly positive net at that endpoint. This radius has no coverage guarantee in a new institution.

Of 554 accounts, 229 had a legal proposal. Each move requires an endpoint gap of at least .05, coefficient displacement ≤.1 and worst possible additional Brier loss strictly below .008. Of 135 available seats across eight course quotas, 50 were used. Maximum coefficient change was .08522. The worst realized increase was .006759. The largest 5% of paired increases averaged .005059. Zero threshold breaches follow from the constraints.

| Action | Accounts | Expected / actual adverse fraction | Forecast / realized net per account, micro-Brier |
|---|---:|---:|---:|
| Strengthen | 18 | 60.52% / 38.89% | +517.58 / +2680.46 |
| Weaken | 32 | 43.98% / 62.50% | +333.69 / −1518.73 |
| Keep | 504 | 0 / 0 | 0 / 0 |

The [per-account replay](audit.py) splits the actions by both memory weight and probability direction. Weakening split into nine positive probability moves (six improved, three worsened, net +4515.25 micro-Brier each on average) and 23 negative moves (six improved, 17 worsened, net −3879.85). All 18 strengthening actions moved probability up. No selected case supports an inference about strengthening that moves probability down. Relative to anchor the average improvement was 1.62 micro-Brier before fees and −0.63 after fees. Without the .02 margin, 101 people were changed, 60 for the worse. These counts alone cannot isolate a selection effect.

### Why the selected moves lost money

This is a diagnostic using the locked [action aggregates](results.json) under `exposure.robust.groups`. Direction refers to the forecast, not the memory weight. Let d be the absolute probability change and f the fee. For an upward move use z = b and count a return as correct. For a downward move use z = 1 − b and count no return as correct. With a common d, the selected group's mean net gain is 2d × (accuracy − mean z) − d² − f. The break-even accuracy is mean z + (d² + f)/(2d).

| Forecast move | Selected | Predicted accuracy | Break-even | Observed accuracy | Mean net, micro-Brier |
|---|---:|---:|---:|---:|---:|
| Up | 27 | 35.16% | 30.04% | 62.96% (17/27) | +3292.06 |
| Down | 23 | 67.57% | 64.89% | 26.09% (6/23) | −3879.85 |

For d = .005 and f = .000025 the model expected both groups to clear their respective thresholds. Even a two-point downward adjustment of predicted accuracy left the down group above break-even on paper. Observed accuracy for downward moves was 38.80 percentage points below break-even and 41.48 points below the model’s prediction. The 50 moves together could cover a fee of only 17.98 micro-Brier per move, computed as 554 × (anchor mean − robust mean) / 50 in micro-units. This calculation holds the roster fixed. A new fee can change who qualifies. The 50 actions occurred in only two institutions. Dropping the losing direction after seeing these outcomes would require a new test.

## Primary results

Lower is better. Macro weights each course equally. Tail is the mean of the largest 5% of individual Brier losses, fractionally weighted at the cutoff. Bills are service / fresh fit plus service medians in the same primary panel. Upper is the simultaneous one-sided upper bound on robust minus comparator mean in micro-Brier.

| Method | Mean | Macro | Tail | Moves | Bills | Upper |
|---|---:|---:|---:|---:|---:|---:|
| ridge | 0.17735694 | 0.157264 | 0.820099 | 0 | 0.1702 / 0.2992 | 275556.9 |
| decay7 | 0.18804951 | 0.163066 | 0.700203 | 0 | 0.1754 / 0.2961 | 250670.2 |
| transfer_gate | 0.20757493 | 0.178467 | 0.704516 | 47 | 0.1676 / 0.1759 | 243732.7 |
| transfer | 0.20757925 | 0.178563 | 0.705475 | 0 | 0.1747 / 0.1788 | 243721.6 |
| old | 0.27872101 | 0.223771 | 0.660973 | 0 | 0.1691 / 0.1781 | 43034.5 |
| robust | 0.29166750 | 0.228917 | 0.660516 | 50 | 0.1721 / 0.1835 | — |
| anchor | 0.29166912 | 0.229023 | 0.660516 | 0 | 0.1794 / 0.1760 | 362.1 |
| global | 0.29166912 | 0.229023 | 0.660516 | 0 | 0.1738 / 0.1801 | 362.1 |
| matched | 0.29171418 | 0.228960 | 0.660516 | 50 | 0.1785 / 0.1768 | 40.7 |
| nominal | 0.29186455 | 0.228963 | 0.660516 | 101 | 0.1670 / 0.1781 | 365.4 |
| equal | 0.29565672 | 0.230714 | 0.660394 | 0 | 0.1722 / 0.1787 | 4506.1 |
| decay2 | 0.30071276 | 0.225316 | 0.655242 | 0 | 0.1746 / 0.3024 | 49026.7 |
| fixed90 | 0.31277849 | 0.238220 | 0.659931 | 0 | 0.1720 / 0.1805 | 23863.3 |
| recent | 0.31755521 | 0.240368 | 0.659815 | 0 | 0.1686 / 0.1750 | 28993.8 |

The matched control preserves each course, sign of L−R, feasible action set and numbers strengthened and weakened. Its hash-ordered roster lost to robust by 46.69 micro-Brier. The exact uniform mean over all reassignments within strata was .29161028, **57.21 micro-Brier better** than robust. The [calculation](evaluate.py) averages losses using stratum-specific action counts. Reversing the selected moves where legal gave charged loss .29167751. Both the allocation and baseline matter.

Even knowing all labels, a [hindsight check](audit.py) can only reach .29036392 without fees and .29036906 after fees by taking the best feasible steps per course and allowing seats to expire. Ranking alone cannot bridge the gap to seven-day decay. The full-shift control improved average loss substantially, but its maximum rose to .924617. Adding its own gate improved the mean by only about four micro-Brier.

All 13 contrasts failed the joint gate. The [bootstrap](../round49/risk.py) resamples whole institutions with both of their courses, 2,000 draws with seed 52001. The maximum standardized error spans 13 comparisons and four endpoints, with a conservative upper bound of 1 on degenerate contrasts. Only four institutions are present. No population guarantee follows. The advantage over two-day decay flips when weighting courses equally or excluding UEF. Seven-day decay wins the mean after each single-institution omission.

## Course detail

The last two columns are exploratory. Courses are named as recorded by the data source. Returns total 338.

| Course | n | Returns | Used | Robust | Decay 7 | Ridge | Half | Screen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BMU · Computer networks | 37 | 1 | 0 | 0.05919 | 0.06742 | 0.05664 | 0.09352 | 0.06751 |
| BMU · Computer organization | 63 | 12 | 0 | 0.15323 | 0.15354 | 0.15592 | 0.16250 | 0.15358 |
| SU · E-Learning | 65 | 56 | 7 | 0.36676 | 0.14121 | 0.10768 | 0.08043 | 0.14047 |
| SU · Human Computer Interaction | 33 | 31 | 4 | 0.55125 | 0.50034 | 0.48940 | 0.39115 | 0.49924 |
| UEF · Advanced Data Management Systems | 78 | 49 | 5 | 0.28397 | 0.17540 | 0.19347 | 0.19342 | 0.17512 |
| UEF · Human Factors of Interactive Technology | 251 | 189 | 34 | 0.33660 | 0.20653 | 0.18806 | 0.17561 | 0.20601 |
| UL · Computer Architecture | 11 | 0 | 0 | 0.04239 | 0.03187 | 0.03521 | 0.03159 | 0.03187 |
| UL · Web applications | 16 | 0 | 0 | 0.03794 | 0.02822 | 0.03174 | 0.01708 | 0.02803 |

## Exploratory analyses on the same 554 accounts

**Local transition.** Among accounts active during the first 14 days, estimate week-three return conditional on whether week two was active. Apply the two Laplace-smoothed rates according to each person's week-three state. A week-three entrant receives a prediction but contributes no historical transition. This assumes stability from week three to week four. [Implementation](transition.py) and [results](transition.json).

**Fusion.** Remove the account's own contribution to its selected transition cell to obtain peer. Blend the historical ridge forecast and peer equally (half) or assign the peer prediction weight n/(40+n) where n is the number of remaining observations in that state (support). Guard starts at half, treats support as its probability estimate and applies the original bounded gate. [Implementation](fusion.py) and [results](fusion.json).

| Method | Mean | Equal-course mean | Worst 5% |
|---|---:|---:|---:|
| course | 0.206745 | 0.174608 | 0.896776 |
| course_personal | 0.185024 | 0.153404 | 0.911517 |
| peer | 0.185828 | 0.154827 | 0.910828 |
| shrink | 0.184617 | 0.157750 | 0.870801 |
| ridge | 0.177357 | 0.157264 | 0.820099 |
| half | 0.165378 | 0.143162 | 0.836836 |
| support | 0.173617 | 0.150662 | 0.861351 |
| guard | 0.165428 | 0.143315 | 0.836836 |
| match_guard | 0.165444 | 0.143281 | 0.836836 |

A course-wide rate ignores state. The shrink variant adds ten observations at Brazilian transition rates. Pure local state conditioning beats seven-day decay in the pooled mean but loses after excluding SU. For squared loss, the equal mixture's error equals the mean component error minus a quarter of their mean squared disagreement. Here .18159224 − .25 × .06485813 = .16537771 up to rounding. The benefit is consistent with diversification. Support weighting made the average worse by .008239 relative to half. Guard spent 120 seats, improved 73 and harmed 47 relative to half, **increasing** mean loss by 49.90 micro-Brier before fees. With no peers, support falls back to ridge, whereas half still assigns half its weight to .5.

**Protection around a stronger forecast.** [Code](protected.py) and [results](protected.json). Use decay7 as the starting probability. Screen selects up to one quarter in each course by absolute peer disagreement and computes the detailed ridge prediction only for those accounts. Top computes it for everyone. Move .004 toward half if the gap exceeds .025125, the break-even margin including .02 sensitivity and a .000025 charge. Random reassigns top's sign counts among eligible accounts in hash order. Screen and top have the same ceiling but different usage. Projection moves everyone toward half, limited by the positive root of d²+2zd=.008 with z=b for up and z=1−b for down, leaving numerical slack. It **exceeds the seat budget**. The random arm in this panel is a single frozen roster. Only the primary and fusion panels compute exact conditional random expectations.

| Method | Detailed predictions | Moves | Mean | Charged | Tail | Improved / worse vs decay7 | Max increase |
|---|---:|---:|---:|---:|---:|---:|---:|
| decay7 | 0 | 0 | 0.18804951 | 0.18804951 | 0.700203 | 0 / 0 | 0.0000000 |
| half | 554 | 0 | 0.16537770 | 0.16537770 | 0.836836 | 390 / 164 | 0.5244685 |
| projection | 554 | 554 | 0.18536715 | 0.18539215 | 0.688951 | 390 / 164 | 0.0080000 |
| top | 554 | 134 | 0.18768052 | 0.18768657 | 0.701167 | 85 / 49 | 0.0067375 |
| random | 554 | 134 | 0.18766200 | 0.18766805 | 0.699964 | 100 / 34 | 0.0067205 |
| screen | 135 | 133 | 0.18762634 | 0.18763235 | 0.700437 | 84 / 49 | 0.0066568 |

Screen and top each made eight batch calls to the ridge model. Screening reduced the number of account evaluations inside those calls by 75.6%. Both still evaluated decay and peer features for everyone. They selected 90 of the same accounts. Screen had 84 improvements and 49 deteriorations. Its mean loss rose at BMU and fell at the other three universities.

Screen improved the mean vs decay7 by 423.16 micro-Brier before fees and 417.16 after fees. In all four single-institution omissions the direction persisted. The simultaneous upper bound is still +190.76 micro-Brier. Its marginal tail rose .000234. Top lost to its matched random roster. Projection retained all 390 improvements and 164 deteriorations of half, reducing the size of the losses. The largest absolute loss increased from .725166 to .733166 even as the tail mean fell. The projection limit rounds to .008, with an exact value just below it. The label-wise bound excludes the fee. On including the fee, the largest projection increase is about .008025, which would fail a .008 fee-inclusive cap. For a future fee-inclusive test subtract the fee before computing the root, then validate both possible labels. These comparisons use raw loss unless explicitly labeled charged.

### Does the screen pick safer accounts?

The [protected results](protected.json) and the direction of movement identify a joint table here. For every action, screen moves .004 toward half across an initial gap greater than .025125. It stays strictly between decay7 and half. For a binary outcome the squared error changes monotonically along this segment. An action must improve or worsen the forecast in the same direction as half.

| Relative to decay7 | Half improves | Half worsens |
|---|---:|---:|
| Screen improves | 84 | 0 |
| Screen worsens | 0 | 49 |
| Screen stays put | 306 | 115 |

Screen avoids 115 deteriorations and forgoes 306 improvements. The direction is wrong for 49/133 (36.84%) of the actions. Among those left unchanged, moving toward half would be wrong for 115/421 (27.32%). The 115 are counterfactual errors. They incurred no extra loss under screen. These counts describe signs, not severity.

Even the first screening stage selects a group with higher directional risk. Of 135 detailed evaluations, two ended without a move. If x of these two would lose under half, the difference in error rates between those screened in and out is (49+x)/135 − (115−x)/419. For x in {0,1,2} this ranges from +8.85 to +10.81 percentage points. Uniform sampling for detailed evaluation within each course would include at most 164/4 = 41 wrong directions **in expectation**, since each inclusion probability is at most 1/4. This is a diagnostic for the initial roster only. It does not match the final directions, prove significance or identify the cause of the difference. A future screen should estimate the chance and size of error among selected accounts while keeping the detailed evaluation budget fixed.

## What the costs cover

[Meter](cost.py) · [shared worker](../round50/cost.py). Each panel ran three rotated processes per arm in each phase. Require the same caps, no higher median CPU and no greater charge on every paired run. Seconds × (1 + peak resident GiB) + written GiB includes startup, prepared inputs, scoring, ranking where used, serialization and flush. No credit for unused slots. The hypothetical Brier fee is distinct from these bills. Raw extraction, research analysis, tuning outside the worker and infrastructure are unpriced. The meters do not certify total cost parity.

* Primary, 90 measurements. Caching by course, endpoints and residual bin reduced valuation calls from 554 to 104 with identical outputs (plain control). Service median .17208 vs .17292 and refit .18354 vs .18088. No strict saving against plain. Only decay2 and decay7 passed both cost phases, neither passed the joint test.
* Local transition, fusion and protection used 66, 54 and 48 further measurements. Their respective reference policies passed 0/10, 0/8 and 0/7 strict cost comparisons. These are separate panels with different imports and startup times. No cross-panel price comparisons.
* In the protection panel screen used 135 detailed evaluations instead of 554. Service median .28334 vs .28405 for decay7 and refit .30517 vs .30063. Fewer calls did not establish lower running cost. Exploratory simultaneous bounds are conditional on the selected analyses, seeds 52002–52004. They do not undo reuse of the same outcomes.

**Screening cost sensitivity.** The three service charge ratios for screen relative to decay7 were 1.0468, .9713 and 1.0365. The fresh-fit ratios were 1.0124, .9608 and 1.0622. Median CPU matched in both phases. Against half, the largest charge ratio was 1.0757 and the service CPU median ratio was 1.1667. With both comparators held fixed, the observed bills would require a uniform reduction of at least 7.04% in charges and 14.29% in CPU to match both. Compute each requirement as 1 − 1 / max ratio using the unrounded [ledger](protected.json), pairing by trial for charges and comparing medians for CPU. These are sensitivity calculations for this machine and sample. Reducing prediction counts alone does not establish either saving.

## Reproduction and next decision

Download [Brazil archive](https://ndownloader.figshare.com/files/13552229) as ../br.dat and [ILEDA CSV](https://zenodo.org/records/10114515/files/ILEDA_anonymized.csv?download=1) as ../ileda.csv. Keep both outside the checkout. Hashes in the registration are mandatory. The reference run used Windows, Python 3.12.15, NumPy 2.5.4, psutil 7.2.2 and one BLAS thread. From repository root run

```sh
python -B -m unittest discover -s tests -q
python -B -m research.round37.verify --archives
python -B -m research.round52.verify ../br.dat ../ileda.csv
```

The [replay](verify.py) builds private packets in a temporary directory, refits, checks saved outcomes and reprices all 258 archived measurements. Replaying counters does not repeat a physical timing. To remeasure use new paths and compare the local lock against lock.json. The primary meter reads the committed lock. The following commands require the same source files.

```sh
python -B -m research.round52.source ../br.dat ../dev dev
python -B -m research.round52.train ../dev ../local-lock.json
python -B -m research.round52.source ../ileda.csv ../test test
python -B -m research.round52.cost ../test ../local-budget.json
python -B -m research.round52.transition ../test ../local-transition.json
python -B -m research.round52.fusion ../test ../local-fusion.json
python -B -m research.round52.protected ../test ../local-protected.json
```

For a new study, freeze half, a screened alternative and decay7 before viewing another cohort. Fix a matching screen with the same number of detailed evaluations and the same signs and doses. Compare the number harmed at equal coverage to isolate selection from simple abstention. Separate changes in log semantics from changes in learner behavior, hold out institutions, test a calendar reversal, and require gains in both average and paired individual loss. Retain a no-change option. Do not transfer the primary registration to these exploratory findings.

A single forecast cannot identify lasting weight changes. In a new cohort, compare an immediate adjustment that resets with one that persists, making the first forecast identical. Freeze the same access to subsequent evidence, prices and action limits. Score paired cumulative losses over the next three weeks and the largest 5% of paired increases. Report each combination of weight direction and forecast direction, leaving unobserved cells unidentified.
