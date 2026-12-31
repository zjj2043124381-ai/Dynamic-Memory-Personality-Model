# Round 27 literature bundle


## lit01.md

# R27 lit01 — memory poisoning threat model
Source: https://arxiv.org/abs/2407.12784

Agent-Poison studies poisoning attacks against LLM agents by inserting records that later alter retrieval or instructions. The threat model is relevant because a dynamic memory update can amplify a false event over many interactions.

R27 mapping: inject one false preference, a repeated low-strength false preference, and a contradictory trusted record. Measure propagation, time-to-detection, rollback residuals, and worst-person loss. Compare provenance-aware and provenance-blind gates under equal writes. Limitation: adversarial poisoning is not ordinary personality development. Status PARTIAL/BLOCKED.


## lit02.md

# R27 Literature 02 — 检索污染的防御迁移

状态：`PARTIAL`; release gate：`BLOCKED`。

- [SafeRAG](https://aclanthology.org/2025.acl-long.230/) evaluates RAG security under manipulated external knowledge and distinguishes attack tasks from ordinary retrieval noise.
- [Benchmarking Poisoning Attacks against RAG](https://arxiv.org/abs/2505.18543) compares 13 attacks and seven defenses across standard and expanded datasets and finds defenses often fail to generalize to expanded and agentic settings.
- [NeuroGenPoisoning](https://papers.nips.cc/paper_files/paper/2025/file/6a24ef95843833b1af4fc6499a213b7d-Paper-Conference.pdf) generates passages targeting internal neurons and tests transfer across RAG settings.

DMPM映射：将检索污染设为写入、读取、信任三个头的联合失败。要求防御在未见攻击、不同embedding和跨模型设置下复验。测污染记录的覆盖率、误激活概率和撤回后残留，不以单一答案准确率作安全指标。NeuroGenPoisoning是对抗性测试，外推到自然记忆污染需要额外观察数据。


## lit03.md

# R27 文献 3/5：先前奖励与当前奖励的区分

状态：`PARTIAL`，发布门：`BLOCKED`。

[Reinforcement Learning in Non-Stationary Environments](https://arxiv.org/abs/1905.03970) 将变化环境视为一组共享状态动作空间但转移/奖励不同的 MDP，先检测变化再使用 Context QL。其结果强调独立情境 Q 表可以避免旧情境污染，但前提是变化检测有效且情境可重识别。

R27 对动态人格模型的对应测试是：旧习惯是否恢复为同一情境，而不是直接恢复最近一次行为。比较单表 Q、情境表 Q、共享表加动态读写权重和全读。需要记录情境识别错误、错误恢复次数、旧模式复用收益与新知识损失。不可把情境标签直接给模型。


## lit04.md

# R27 literature 4/5 — heterogeneous effects and individual harm

## Sources

- Nie and Wager, *Quasi-oracle estimation of heterogeneous treatment effects* (Biometrika 2021): https://academic.oup.com/biomet/article-abstract/108/2/299/5911092 . A two-step procedure isolates causal signal with marginal effects and treatment propensities, and allows flexible learners in the second step.
- *Counterfactual clinical prediction models could help to infer individualized treatment effects in randomized controlled trials* (2020): https://www.sciencedirect.com/science/article/pii/S0895435620300445 . The article illustrates that a treatment helpful on average can harm a minority and uses an RCT to model individualized effects.

## Relevance

The dynamic-memory claim must not hide harm in an average. Estimate conditional effects of read, pause and restore and report the lower tail. A value network should be penalized for false recoveries in people for whom the old memory is harmful, not only rewarded for mean improvement.

## R27 protocol

Pre-register an individual-risk metric, e.g. worst decile and CVaR. Fit effects on training people, freeze the policy, and evaluate a held-out reversal. Include a “no effect” subgroup and a harm subgroup. Report calibration of the individual-effect interval and the number of people for whom the sign is not identifiable.

## Limits

Even RCTs identify population or conditional effects more readily than a person’s two simultaneous potential outcomes. Text-only observational data cannot prove an individual memory intervention effect. Status `PARTIAL/BLOCKED`.


## lit05.md

# R27 literature 05 — long-term memory evaluation as separate abilities

Status: **PARTIAL/BLOCKED**.

LongMemEval (<https://arxiv.org/abs/2410.10813>, code <https://github.com/xiaowu0162/LongMemEval>) evaluates 500 questions over interactive histories and separates information extraction, multi-session reasoning, temporal reasoning, knowledge updates and abstention. LoCoMo (<https://aclanthology.org/2024.acl-long.747/>) uses very long conversations and evaluates QA, event summarization and multimodal dialogue generation.

DMPM should map these abilities to contact/read, compare, trust, write, forget and recover, but should not collapse them to one recall score. Add false recovery, stale-knowledge over-application, latency and evidence coverage. These benchmarks use constructed conversations and do not prove human personality. Dataset overlap, prompt leakage and model-specific context limits must be audited.
