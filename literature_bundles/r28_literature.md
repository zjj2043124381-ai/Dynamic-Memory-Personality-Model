# Round 28 literature bundle


## lit01.md

# R28 lit01 — test-time training for long-context LLMs
Source: https://arxiv.org/abs/2512.13898

This work studies test-time training for long-context LLMs and argues that static attention can dilute scores when too much text is consumed. It reports large gains on long-context benchmarks by reallocating inference-time computation, including results on LongBench-v2 and ZeroScrolls.

R28 mapping: add a score-dilution control where all policies read the same number of tokens but differ in selection and update. Report whether an apparent memory gain is only less text consumption. Limitation: long-context QA does not establish persistence, reversibility, or personal traits. Status PARTIAL/BLOCKED.


## lit02.md

# R28 Literature 02 — 查询式注入与撤回残留

状态：`PARTIAL`; release gate：`BLOCKED`。

- [MINJA](https://papers.neurips.cc/paper_files/paper/2025/file/42a97bbd9844d2bf68596730af80bcdf-Paper-Conference.pdf) injects records by ordinary queries and reports ISR, ASR and utility degradation across three agents and four datasets.
- [MemoryGraft](https://arxiv.org/abs/2512.16962) creates persistent unsafe procedure templates through apparently successful experiences and tests GPT-4o DataInterpreter.
- [MemAudit](https://arxiv.org/abs/2605.23723) uses counterfactual influence and structural anomaly signals for post-hoc auditing.

DMPM映射：每次撤回都要追踪原记录、缓存、摘要、图边和参数化特征。先对污染记录做反事实删除，再重放后续任务，计算残留影响和重新恢复所需步骤。若审计依赖人工标签或同一模型自评，结论只能 PARTIAL。


## lit03.md

# R28 文献 3/5：线性近似与变化预算

状态：`PARTIAL`，发布门：`BLOCKED`。

[Nonstationary Reinforcement Learning with Linear Function Approximation](https://arxiv.org/abs/2010.04244) 区分有界奖励/转移变化与污染模型，说明滑动窗口和短 epoch 是常见遗忘手段，并警告朴素把 bandit 方法迁移到 RL 可能出现规划时域依赖。

R28 应把变化预算当作实验因子，而不是只设置一次突然反转。比较低、中、高 path-length 以及稀疏污染。动态记忆的优势必须在未知预算下保持，不能使用测试期真实 variation budget 调参。报告动态 regret、读写成本和个体尾部风险。


## lit04.md

# R28 literature 4/5 — sequential causal interventions and identifiability

## Sources

- *Causal Effect Models for Realistic Individualized Treatment and Intention to Treat Rules* (Robins and colleagues): https://pmc.ncbi.nlm.nih.gov/articles/PMC2613338/ . The framework defines realistic intervention rules and locally efficient doubly robust estimation for time-varying treatments.
- *Personalized decision making – A conceptual introduction*: https://doi.org/10.1515/jci-2022-0050 . Individual treatment effects are generally non-identifiable, while bounds can combine experimental and observational information under assumptions.

## Relevance

A read/write sequence is a time-varying intervention. The state of memory is both a mediator and a future treatment modifier. Define the intervention explicitly: read now, pause, write, or restore for a fixed duration. Without this definition, “dynamic memory benefit” is an undefined comparison.

## R28 protocol

Write a sequential ledger with treatment, state, observed feedback, censoring and policy probability at every step. Use a g-formula or doubly robust sensitivity analysis only when positivity and consistency are checked. Keep a randomized synthetic intervention as the primary validation, and label real-person observational analyses association-only.

## Limits

Sequential causal assumptions are strong and cannot be verified from logs alone. Memory state may be mismeasured and interference between agents may violate consistency. Status `PARTIAL/BLOCKED`.


## lit05.md

# R28 literature 05 — model recovery under candidate ambiguity

Status: **PARTIAL/BLOCKED**.

Wilson and Collins’ computational-modeling rules (<https://elifesciences.org/articles/49547>) require parameter recovery and model recovery, warning that a fitted winner need not be the generator. A practical Bayesian-model tutorial (<https://pmc.ncbi.nlm.nih.gov/articles/PMC10522800/>) stresses posterior predictive checks and candidate-set dependence.

R28 protocol: generate trajectories from full-read, no-read, dynamic gate, reward-Q, change-point-Q and one omitted mechanism. Fit all candidates with identical optimizer, priors, budget and stopping rule. Report confusion matrices, parameter rank correlations, posterior predictive checks and false selection rates. If dynamic data are routinely classified as a simpler baseline, its mechanism is not identified.
