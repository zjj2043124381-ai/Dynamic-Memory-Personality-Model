# Round 25 literature bundle


## lit01.md

# R25 lit01 — AgentGit
Source: https://arxiv.org/abs/2511.00628

AgentGit frames reliable multi-agent workflows as version-control problems and compares rollback-enabled execution with LangGraph, AutoGen, and Agno in a multi-step paper-analysis A/B test. The central claim is that linear pipelines lack localized recovery and branch exploration.

R25 mapping: represent each agent memory update as a commit with parent, evidence hash, reviewer, and rollback branch. Test whether branch recovery reduces shared-memory error without hiding disagreement. Report duplicate side effects and synchronization cost. Limitation: orchestration reliability is not evidence that multiple agents share a human-like memory. Status PARTIAL/BLOCKED.


## lit02.md

# R25 Literature 02 — 层级记忆与证据/信念分离

状态：`PARTIAL`; release gate：`BLOCKED`。

- [MemoryOS](https://arxiv.org/abs/2506.06326) proposes short-, mid- and long-term layers with Storage, Updating, Retrieval and Generation modules. Its EMNLP 2025 paper presents hierarchical management for personalization but does not provide a human intervention test.
- [Hindsight](https://arxiv.org/abs/2512.12818) separates world facts, agent experiences, entity summaries and evolving beliefs. The ACL 2026 demo reports 83.6% LongMemEval and 83.2% LoCoMo with a 20B open model, and 91.4% LongMemEval with Gemini-3 Pro, but these are benchmark-specific system results.

DMPM映射：把稳定习惯、情境经验、近期证据分别对应事实、经历和观念层，禁止单次事件直接晋升稳定人格。每次跨层写入记录证据数、来源独立性、冲突处理和撤回传播。应加入“事实正确但信念不应改变”的负对照。报告模型、数据集和成本，否则性能数字不可横向比较。


## lit03.md

# R25 文献 3/5：窗口、衰减与动态记忆的强基线

状态：`PARTIAL`，发布门：`BLOCKED`。

Gajane、Ortner 与 Auer 的[SW-UCRL](https://arxiv.org/abs/1805.10066)给出变化奖励和转移下的滑动窗口算法与窗口大小分析。Lu、Adams 与 Kantas 的[Adaptive Estimation for Dynamic Bernoulli Bandits](https://arxiv.org/abs/1712.03134)则用自适应遗忘改进 epsilon-greedy、UCB 与 Thompson sampling，并比较 SW-UCB 和 D-UCB。

R25 的强基线不能只用固定窗口。应同时测试固定窗口、指数衰减、adaptive-forgetting bandit、reward-Q 和 change-point reset。各方法共享同一调参候选数、动作预算和读取成本。动态个性化策略只有在独立人群上改善均值、最差个体、误恢复和覆盖率，才有机会超过这些基线。


## lit04.md

# R25 literature 4/5 — policy learning under budgets and welfare constraints

## Sources

- Kitagawa and Tetenov, *Who Should Be Treated? Empirical Welfare Maximization Methods for Treatment Choice* (Econometrica 2018): https://onlinelibrary.wiley.com/doi/abs/10.3982/ECTA13288 . Empirical welfare maximization learns a treatment-assignment rule and gives uniform convergence results under propensity assumptions.
- Athey and Wager, *Policy Learning With Observational Data* (Econometrica 2021): https://onlinelibrary.wiley.com/doi/full/10.3982/ECTA15732 . The method learns constrained policies with doubly robust treatment-effect scores under identification assumptions.

## Relevance

Choosing when to read or restore is a policy problem with a limited memory budget. Optimize welfare including read cost, write pollution and service coverage, rather than prediction loss alone. Constraints such as maximum worst-person harm can be explicit policy constraints.

## R25 protocol

Estimate a policy on one ledger split and evaluate on a new person/seed split. Compare empirical welfare maximization, doubly robust policy learning, reward-Q, windows and the three-head gate. Report average welfare, worst-person welfare, budget use and constraint violations. Include overlap diagnostics for each action.

## Limits

Observational policy learning needs overlap, correct logging propensities and causal identification. The current memory experiments lack randomized read/write interventions. Keep causal welfare claims `BLOCKED`.


## lit05.md

# R25 literature 05 — idiographic time-series prediction

Status: **PARTIAL/BLOCKED**.

Beck et al., *Personalized Prediction of Behaviors and Experiences*, used N=104 college-age adults and 5,971 intensive longitudinal assessments (<https://pmc.ncbi.nlm.nih.gov/articles/PMC9793429/>). Trait, state, situation and time features were lagged so future behavior was predicted from prior observations. Person-specific feature importance varied.

R25 should use rolling prequential splits for DMPM and compare pooled, hierarchical, personal-history and no-history models. It should report per-person gains, harm rates and context-conditioned calibration. This study predicts loneliness, procrastination and studying, not dialogue personality or memory intervention. The population and measures limit external validity. Any synthesis with DMPM remains PARTIAL until a new consented cohort is held out.
