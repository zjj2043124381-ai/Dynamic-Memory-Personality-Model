# Round 20 literature bundle


## lit01.md

# R20 lit01 — Unlearning Is not Deletion
Source: https://arxiv.org/abs/2505.16831

This study shows that token-level forgetting scores can be misleading. Across six unlearning methods, three domains (text, code, math), and two open-source LLMs, representation-level probes distinguish reversible suppression from irreversible removal. Minimal fine-tuning can restore behavior that appeared forgotten.

R20 mapping: after a memory is suppressed or deleted, test direct recall, paraphrase recall, representation similarity, and behavior after a small restoration probe. A value network must price residual influence and restoration risk separately. Limitation: model unlearning is not evidence about autobiographical personality. Status PARTIAL/BLOCKED.


## lit02.md

# R20 Literature 02 — 查询式记忆注入与持久漂移

状态：`PARTIAL`; release gate：`BLOCKED`。

- [MINJA](https://arxiv.org/abs/2503.03704) proposes query-only memory injection. The NeurIPS paper evaluates three agent types and four datasets, measuring injection success rate, attack success rate and utility degradation under benign queries. The attacker does not edit the memory database directly.
- [MemoryGraft](https://arxiv.org/abs/2512.16962) poisons successful experience records so semantic imitation retrieves unsafe procedure templates later. It validates the attack on MetaGPT DataInterpreter with GPT-4o and reports that a small number of poisoned records can dominate retrieved experiences on benign tasks.

DMPM映射：写入估值应预测“未来被检索后造成的行为漂移”，而不只是当前事件的相关性。加入 query-only 注入、跨会话复现、撤回后派生摘要残留和相似任务迁移。以无污染同案为反事实，报告每次写入的长期净值和最坏个体损失。攻击结果是代理安全证据，不能外推为人类错误记忆的发生率。


## lit03.md

# R20 文献 3/5：过期 replay、删除和保留表征

状态：`PARTIAL`，发布门：`BLOCKED`。

[Changepoint-Aware World Models](https://arxiv.org/abs/2609.18950) 用在线 CUSUM 从预测误差发现机器人动力学突变，再清除过期 replay，同时保留学习到的表征。其摘要在重力和执行器增益模拟中报告检测后前 30k 帧回报改善，但这是机器人模拟 workshop 预印本。

R20 将记忆删除拆成三种操作：删除预测权重、删除原始样本、保留样本但关闭写回。应比较 stale replay 全保留、永久删除、可恢复冻结、来源比对只读四组。每组记录旧样本再次写入次数、新知识学习损失、恢复延迟和最差个体损失。机器人世界模型结果不能证明人格记忆永久删除更优，故仍保持 `PARTIAL/BLOCKED`。


## lit04.md

# R20 literature 4/5 — covariate shift and online risk control

## Sources

- Tibshirani, Barber, Candès, and Ramdas, *Conformal Prediction Under Covariate Shift* (NeurIPS 2019): https://papers.nips.cc/paper_files/paper/2019/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html . Weighted conformal prediction is valid when the train/test likelihood ratio is known or accurately estimated from unlabeled test covariates.
- Gibbs and Candès, *Adaptive Conformal Inference Under Distribution Shift* (NeurIPS 2021): https://proceedings.neurips.cc/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html . An online threshold is continually updated and is designed to control long-run coverage under unknown distribution changes.

## Relevance

An abrupt context reversal is a distribution shift. A pre-reversal calibration quantile may undercover after the change. Weighted conformal requires a density ratio, which a memory gate does not observe. Adaptive conformal can track coverage but introduces its own lag and update budget.

## R20 protocol

Report pre-reversal, post-reversal, transient-noise and stable coverage separately. Add a delayed-feedback setting and count calibration updates as a budget. Compare frozen conformal, weighted conformal with known ratio, estimated-ratio conformal, adaptive conformal, and uncalibrated gate. Use a held-out reversal and preserve `coverage`, `false recovery`, `missed recovery`, and `delay` jointly.

## Limits

Long-run marginal coverage is not per-person conditional coverage. Adaptive thresholds can be slow exactly when the gate needs recovery. No shift guarantee establishes a causal human-memory effect. Status `PARTIAL/BLOCKED`.


## lit05.md

# R20 literature 05 — within-person personality measurement

Status: **PARTIAL/BLOCKED**.

A daily-diary study on downscaling personality measures (<https://www.sciencedirect.com/science/article/pii/S0191886924000965>) used 4,976 diaries from 73 people and 5,123 diaries from 71 people. Multilevel exploratory and confirmatory factor analyses found that within-person factor structures differ across individuals, while a smaller set of facets had comparable within/between structures.

This directly constrains the DMPM claim that one dynamic memory vector represents personality. Fit each person’s state measurement model separately, then test whether stable habit, context state and noise factors transfer. Report person-level factor alignment, not only pooled prediction. The study was not preregistered and uses questionnaire states, not dialogue or memory interventions. Applying its result to first-person text is exploratory.
