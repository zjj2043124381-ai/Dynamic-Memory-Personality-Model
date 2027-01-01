# R53 | When should a correction survive the next observation?

**PARTIAL / BLOCKED** · [Registration](PROTOCOL.md) · [Executable lock](MODEL_LOCK.md) · [Primary results](results.json) · [Timing records](budget.json) · [R52](../round52/README.md)

**结论**　对佩鲁贾大学四门新课的 869 个账号做 3,476 次周预测。新基础模型的平均误差小于七日指数衰减和旧固定融合。持续调权降低了首周误差，却在后续三周损失更多。只做首周修正后复位的平均损失最低。固定融合自身最差 5% 的均损更低，两种方法的最差账号未必相同。在预定的均值、个体损失、方向和费用要求下，持续模型通过 0/15 项联合比较。

**关键发现**　首周入选的 215 人全部下调个人系数、上调回访概率。把这次方向保留下来，等价于给这些人一律上调，不能证明模型识别了每个人不同的方向。后续上调的位移加权命中率为 72.38%，仍低于含费保本线 79.27%。应该先判断改动能否覆盖出错代价，再决定是否继续写入。

**证据范围**　预测的是日志中能否看到一次回访。误差增大不表示学生受到伤害。这里只验证模型记忆的更新，不推断人类真实遗忘、人格形成或教学干预效果。后三周是有限随访。复用同一批人所做的架构消融和低成本方案是探索性结果。

## Design and sources

The [registration](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/93b57aac9a94eea811d0e6bf557f13ea694b38e1) and [executable lock](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/88353b52f643626e8c0dd30cc4ca9e3f1867a91b) preceded extraction of any test labels. The local archive was available for schema and coverage checks. No independent custodian held the answers. References, starting values and thresholds reflect previous rounds. No Unistudium outcomes entered model selection before the locked run.

* Development used Bernardo Pereira Nunes, [Moodle course logs of a Brazilian higher education institution, version 1](https://doi.org/10.6084/m9.figshare.7335860.v1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Rebuilt the R52 development packet, 874 fit and 393 reserved calibration accounts. Only the fit rows trained three logistic predictors. The coefficients match R52 exactly. No ILEDA refitting.
* External courses came from [Alfredo Milani, Giulio Biondi and Valentina Franzoni, Unistudium V1.2, KITLab, University of Perugia](https://zenodo.org/records/13763175), CC BY 4.0. The [import](source.py) converts 208,109 event rows and 1,234 unique account keys into a fixed 869-account cohort. The four courses have disjoint recorded keys. We cannot link real identities across sources. The counters, interpreted as Unix seconds, point to 1977 and conflict with the description. We use relative days only. The tenth distinct viewer starts each course. The last 28 days of the scoring window have course-level coverage. Absence of a view may reflect the course calendar or missing activity.
* One bit per day records a course or module view. Eligibility requires a view during days 0–20. Four rolling forecasts use prefixes ending on days 20, 27, 34 and 41. Outcomes cover the next seven days each, up to day 48. An account stays in the study even if it never returns. The [worker](cost.py) releases only the current prefix to each model. Individual records, credentials and conversations stay out of git.

| Course | Accounts | Returns in each follow-up week | Selected | Persistent mean | Half | Decay7 |
|---|---:|---|---:|---:|---:|---:|
| A | 318 | 246 / 178 / 293 / 282 | 79 | 0.178297 | 0.183368 | 0.284799 |
| B | 115 | 97 / 92 / 98 / 61 | 28 | 0.153791 | 0.153766 | 0.180364 |
| C | 249 | 200 / 200 / 131 / 152 | 62 | 0.178685 | 0.171091 | 0.200069 |
| D | 187 | 152 / 158 / 169 / 170 | 46 | 0.096092 | 0.104236 | 0.166464 |

## From model architecture to falsifiable changes

The [predictor](../../dmpm/course_memory.py) maintains a scalar fast coefficient and a velocity per selected account. The starting prediction weights personal history at .35 and a local transition estimate at .65. Personal history averages a fitted seven-day decay forecast with the fraction of active weeks. Peer counts exclude the target and use only people active during the first 14 days of each moving 21-day window. A finer count bin estimates the probability of return. The [locked rules](MODEL_LOCK.md) specify ties, quotas, prices and update order.

| Primary source | Consequence for R53 |
|---|---|
| [Titans, §3.1](https://arxiv.org/abs/2501.00663) and [MIRAS](https://arxiv.org/abs/2504.13173) | Separate innovation, momentum and retention. Evaluate future loss after the update. Large surprise alone need not imply useful evidence. |
| [Gated DeltaNet](https://arxiv.org/abs/2412.06464) and [Kimi Linear](https://arxiv.org/abs/2510.26692) | Separate selective decay from error correction. Here disagreement between experts directs a one-dimensional correction. There is no learned matrix or language-model training. |
| [Integral DeltaNet](https://arxiv.org/abs/2611.32063) | A second slow readout can preserve past states. Compare with momentum, which stores innovations. Both can prolong errors. |
| [Recurrent depth](https://arxiv.org/abs/2502.05171) and [EnergyGradMem](https://arxiv.org/abs/2612.28909) | Distinguish repeated processing from new observations. Evaluate writes by downstream outcomes, keeping the evidence count fixed. No claim that the scalar implementation reproduces either network. |
| [Cross-course generalization](https://arxiv.org/abs/2604.22812), [selection-conditional coverage](https://arxiv.org/abs/2403.03868) and [LEC](https://arxiv.org/abs/2512.01556) | Report failures by course and among recipients. Neither exchangeability nor a school-level guarantee follows from four courses at one site. |

## Locked external results

Lower Brier is better. First average four weekly losses per account. Macro weights the four courses equally. Tail averages the largest 5% of account losses, with a fractional boundary row. Charged adds .000025 per nonzero correction, divided by all account-weeks. The last column gives service and fresh-fit-plus-service median process charges. Read [the raw contrasts](results.json) for joint limits and course omissions.

| Method | Mean | Charged | Macro | Tail | Maximum | Weekly actions | Service / full |
|---|---:|---:|---:|---:|---:|---|---:|
| persistent | 0.15747575 | 0.15748141 | 0.15171652 | 0.41081756 | 0.47794234 | 215/203/171/198 | 0.1857 / 0.3201 |
| reset | 0.15743445 | 0.15743600 | 0.15171828 | 0.41088929 | 0.47848412 | 215/0/0/0 | 0.1848 / 0.3133 |
| base | 0.15744369 | 0.15744369 | 0.15170911 | 0.41051918 | 0.47696394 | 0/0/0/0 | 0.1835 / 0.3154 |
| half | 0.15890454 | 0.15890454 | 0.15311542 | 0.37214608 | 0.44318244 | 0/0/0/0 | 0.1838 / 0.3113 |
| ridge | 0.19923090 | 0.19923090 | 0.19030554 | 0.48825606 | 0.56904185 | 0/0/0/0 | 0.1675 / 0.3025 |
| decay7 | 0.22123556 | 0.22123556 | 0.20792380 | 0.47599188 | 0.55502806 | 0/0/0/0 | 0.1789 / 0.3026 |
| window | 0.16984336 | 0.16984336 | 0.16103353 | 0.46485054 | 0.57343333 | 0/0/0/0 | 0.1621 / 0.1656 |
| peer | 0.17551056 | 0.17551056 | 0.16950108 | 0.52143224 | 0.61986005 | 0/0/0/0 | 0.1627 / 0.1725 |
| decay2 | 0.32992360 | 0.32992360 | 0.31638789 | 0.54238416 | 0.59898431 | 0/0/0/0 | 0.1748 / 0.3064 |
| delta | 0.15746728 | 0.15747292 | 0.15173423 | 0.41132322 | 0.47822825 | 215/203/183/183 | 0.1862 / 0.3154 |
| frozen | 0.15751507 | 0.15751990 | 0.15182339 | 0.41134179 | 0.48011607 | 215/165/112/180 | 0.1827 / 0.3124 |
| fresh | 0.15749448 | 0.15749866 | 0.15180288 | 0.41159636 | 0.48011607 | 215/135/78/154 | 0.1900 / 0.3204 |
| fixed_sign | 0.15744469 | 0.15745087 | 0.15178795 | 0.41120674 | 0.47782683 | 215/215/215/215 | 0.1816 / 0.3160 |
| fresh_sign | 0.15754630 | 0.15755249 | 0.15185547 | 0.41139058 | 0.47782683 | 215/215/215/215 | 0.1858 / 0.3214 |
| matched | 0.15745637 | 0.15746170 | 0.15170615 | 0.41093467 | 0.47794234 | 215/190/159/176 | 0.1842 / 0.3224 |
| gap | 0.15745502 | 0.15746090 | 0.15169615 | 0.41078496 | 0.47696394 | 215/212/183/208 | 0.1871 / 0.3148 |

The new base alone improved mean loss by .063792 vs decay7 and .001461 vs half. Persistent vs decay7 had mean difference −.063760 and one-sided simultaneous upper bound −.000669, but the worst 5% of paired increases averaged .206279. Vs half the mean difference was −.001429 with upper bound +.008752. Excluding either A or D reversed this apparent advantage. The absolute tail increased by .038671 and 419 of 869 accounts had greater loss than half. A lower mean alone is insufficient.

All 15 strict process comparisons failed in the primary panel. No contrast passed the joint gate. The analysis resamples whole courses with 2,000 PCG64 draws, seed 53001, across all 15 comparisons and four endpoints. With only four courses these are descriptive sensitivity bounds. No independent replication across universities.

### What persisted

The first 215 people, 215 signs, forecast changes and prices were identical for the carry, reset and ablation arms. There were **no initial downward forecasts and no initial increases in the personal coefficient**. Attributing this result to correct personal direction selection is unsupported.

Among the same 215 recipients, persistent minus reset over the next three weeks averaged **+244.74 micro-Brier per account-week** including charges. 98 improved, 116 worsened and one tied. For the entire cohort and all four weeks, the corresponding mean increase was 45.41 micro-Brier. A/B/C/D follow-up differences among recipients were +879.69, −919.03, +356.89 and −288.49. Relative to freezing the initial coefficient, updating saved 207.44 micro-Brier. Relative to removing momentum, it lost 45.74. The weekly loss excludes any learning outcome outside the logged forecasts.

[Directional audit](direction.py) · [Diagnostic aggregates](diagnostics.json). For a movement d, let z be the starting forecast for an upward move or its complement for a downward move. A hit is a change toward the observed binary label. Net gain equals 2|d|(hit − z) − d² − fee. The weighted threshold divides the sum of 2|d|z + d² + fee by the sum of 2|d|. Abstentions have no fee.

| Movement | Actions | Hits | Raw hits | Weighted hits | Weighted break-even | Net per action, micro-Brier |
|---|---:|---:|---:|---:|---:|---:|
| First, up | 215 | 159 | 73.95% | 73.95% | 72.40% | +124.47 |
| Later, up | 259 | 188 | 72.59% | 72.38% | 79.27% | −523.89 |
| Later, down | 313 | 124 | 39.62% | 41.07% | 42.02% | −70.84 |

Initial expected correctness was 91.68%. Later, the fine-rate direction agreed with the actual step only 296/572 times. The fine rate is a diagnostic after the first week, not an independently trained confidence head for the recurrent policy. Upward steps accounted for about 86% of subsequent net deterioration. The .008 fee-inclusive single-step cap applies against the contemporaneous base only.

## Additional analyses using the same outcomes

**Allocation.** The [exact conditional expectation](allocation.py) integrates over uniform rosters within each course, coefficient sign and forecast sign. Of 675 eligible accounts, 62 were in zero-seat strata on private replay (count eligible rows with no selected member sharing course and both initial signs). Logged histories are fixed and other accounts' forecasts do not depend on the allocation. Thus each trajectory enters linearly with its stratum probability k/n. The selected roster lost **19.53 micro-Brier per account-week** versus that expectation. Only the initial exposures are fixed. Later moves, charges and CPU need not match. This calculation does not identify the tail of a random roster or consequences of teaching interventions.

**Matched readout.** The [factorial test](ablation.py) gives each arm the same 215 recipients, three follow-up occasions, 645 movements of .004 and the same action fees. For clean feedback it uses the last *base* residual, unlike the registered policy's own error. We vary clipping, adaptive retention and innovation momentum. The extra slow readout averages fast state and an exponentially smoothed state with fixed equal weights. Integral DeltaNet learns the readout. The fixed-dose diagnostic is unconstrained by the coefficient cap. This comparison isolates prediction direction at the same dose, without a process-cost test.

Across the eight cells, enabling selective retention changed net loss by −187.27 micro-Brier on average. Clipping increased it by 112.31 and momentum by 48.51. Weighting initial recipients equally, all eight cells lost to reset, by 118.05 to 430.07. The slow readout lost 371.89. Reusing the first sign was identical to always moving up. It lost 80.17 to reset but saved 547.63 compared with using the current fine-rate direction every week. These are descriptive factorial contrasts on reused data.

**Sensitivity to course size.** Equal weight per course answers a different question from equal weight per recipient. The first-week net gain changes from +124.47 to -183.31 micro-Brier when each course counts once. The persistent follow-up loss increase vs reset changes from +244.74 to +7.27. In the fixed-dose cell with all three switches on, the loss difference even changes sign from +197.67 to -65.79. These figures use the selected cohort, with equal weighting across the three follow-up weeks. They differ from the macro column for all accounts and all four forecasts. Four courses at one school cannot establish cross-school stability.

**Cheap updating.** [Implementation](local.py) · [Separate panel](local.json). Replace decay7 with a smoothed active-week rate. Compare regularized cumulative residual gradients for the account and its peers using only completed observations. The guard requires agreement, a minimum margin and estimated directional reliability. Other forecasts can still depend on the subject's earlier peer contribution. In 16 course-weeks no quota filled. Both orders selected the same set because all 41 qualifying actions fit the quotas. Ranking was untested in this panel. Relative to static, the guard reduced prediction loss for 33 accounts, raised it for eight and left 828 unchanged. It saved 11.88 micro-Brier per account-week after fees. Removing course C reverses the gain. Its raw mean upper bound is +27.44 micro-Brier above static. The marginal tail rose .000152.

The immediate rule took 332 actions. It narrowly beats the guard before fees and loses after them. Continuous individual, course and repeat estimates do not pay the discrete impulse fee. Their zero impulse counts do not imply unchanged predictions. Counting the same residual three times merely reduces the shrinkage penalty from .5 to 1/6. This control cannot establish independent evidence or actual memory pollution.

## Costs and reproducibility

The R50 tariff is elapsed seconds × (1 + peak resident GiB) + written GiB. Each arm runs three rotated fresh processes per phase. Require no larger paired charge on any run and no greater median CPU in either phase, with common resource caps. The primary ledger contains 96 runs. The exploratory ledger contains 90. A synthetic test caught a missing static-roster check in the exploratory code. After fixing the check, we replaced its timing run and verified identical scores and contrasts. The exploratory guard matched the cost criteria for base, half and persistent, losing on mean error to all three. Never compare charges between panels. Worker startup, packet input, scoring, state updates, output and flush are included. Raw extraction, research iterations, infrastructure and full lifecycle costs remain unpriced.

Download [Brazil v1](https://ndownloader.figshare.com/files/13552229) as ../br.dat and the [Unistudium ZIP](https://zenodo.org/records/13763175/files/Unistudium_students_groups_logs_2022.zip?download=1) as ../uni.zip outside the checkout. Use the archived environment for exact numerical replay (Windows, Python 3.12.15, NumPy 2.5.4, psutil 7.2.2, single BLAS thread). The two source importers check the registered digests. From the repository root run

~~~sh
python -B -m unittest discover -s tests -q
python -B -m research.round37.verify --archives
python -B -m research.round53.verify ../br.dat ../uni.zip
~~~

The [replay](verify.py) reconstructs packets privately, compares every aggregate and reprices archived counters. To measure new process times choose unused output paths. Compare the fresh training file with [the locked parameters](lock.json) before metering.

~~~sh
python -B -m research.round52.source ../br.dat ../dev dev
python -B -m research.round53.train ../dev ../fit53.json
python -B -m research.round53.source ../uni.zip ../test
python -B -m research.round53.cost ../test ../new-bill.json
python -B -m research.round53.evaluate ../test ../new-bill.json ../new-results.json
python -B -m research.round53.local ../test ../new-exploratory.json
~~~

## Next falsifier

Keep the strong fixed base and an immediate reset option. Require a prospective lower bound on next-week benefit *after* selection and fees, with a new course-level calibration split. Freeze loss limits against half as well as the new base. Include downward and upward first actions in the evidence requirements, compare with unconditional up and down policies, and prevent silent exclusion of no-action weeks. A longer horizon and additional independent institutions are needed before arguing for lasting behavioral change.
