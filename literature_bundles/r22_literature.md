# Round 22 literature bundle


## lit01.md

# R22 lit01 — LongMemEval
Source: https://mlanthology.org/iclr/2025/wu2025iclr-longmemeval/

LongMemEval evaluates information extraction, multi-session reasoning, temporal reasoning, knowledge updates, and abstention using 500 curated questions embedded in scalable chat histories. The paper reports a substantial accuracy drop on sustained interactions for commercial assistants and long-context models.

R22 mapping: the DMPM reversal protocol should add temporal-update and abstention cases, not only next-action loss. A strategy is unsafe if it predicts the current choice but cannot abstain when an old preference conflicts with a new one. Limitation: benchmark conversations are not randomized human interventions and do not identify a causal personality mechanism. Status PARTIAL/BLOCKED.


## lit02.md

# R22 Literature 02 — 多轮记忆投毒生命周期

状态：`PARTIAL`; release gate：`BLOCKED`。

- [MemoryDojo](https://arxiv.org/abs/2611.09721) proposes a benchmark that traces poisoned information through agent-memory lifecycle and measures influence on later behavior across architectures. It also studies memory-aware poison optimization. The benchmark is a security stress test, not a human-memory model.
- [InjecMEM](https://arxiv.org/abs/2608.23471) targets a single-interaction memory injection without read/edit access. It reports topic-conditioned retrieval and targeted generation across multiple memory systems, with transfer and memory-drift conditions.

DMPM映射：R22 记录写入时间、首次检索、摘要派生、版本更新、撤回和最终行为影响的完整事件账本。分别计算短期误导、长期漂移、恢复成功率和恢复成本。三头网络的写入头需要预测派生传播深度，恢复头需要预测污染解除后多久重新开放。由于这些是攻击基准，不能直接赋予“人格改变”解释，严格 PARTIAL/BLOCKED。


## lit03.md

# R22 文献 3/5：预算约束的检测指标

状态：`PARTIAL`，发布门：`BLOCKED`。

[Online Changepoint Detection on a Budget](https://arxiv.org/abs/2201.03710) 要求存储和每个观测的最坏计算不随历史增长，并用同时惩罚定位误差、漏检和额外检测的指标。其固定候选 run-start 缓冲区是把检测成本显式写入协议的例子。

R22 的成本合同应列出检测、读取、写入、估值、存储和恢复调用。每个策略在相同总预算下运行，超预算返回 `BLOCKED`。只匹配交互轮数不够，因为全读、滑动窗口和动态门扫描的历史条目数不同。

应在 Gaussian、Poisson、重尾 lognormal 和混合流中测试，防止错误分布假设制造记忆收益。


## lit04.md

# R22 literature 4/5 — reject-option optimality and safe abstention

## Sources

- Franc, Prusa, and Voracek, *Optimal Strategies for Reject Option Classifiers* (JMLR 2023): https://www.jmlr.org/beta/papers/v24/21-0048.html . Cost-based, bounded-improvement and bounded-abstention formulations share a Bayes classifier with a randomized selection rule under their assumptions.
- Gangrade, Kag, and Saligrama, *Selective Classification via One-Sided Prediction* (AISTATS 2021): https://proceedings.mlr.press/v130/gangrade21a/gangrade21a.pdf . Class-wise one-sided risks yield high coverage in a low-error regime on static benchmarks.

## Relevance

“Pause memory reads” is an abstention action. It must have either an explicit cost or a coverage target. A model can look safe by pausing almost always, so the acceptance region alone is insufficient.

## R22 protocol

Add cost-sensitive reject, fixed-coverage reject and learned three-head gate arms. Evaluate risk-coverage curves, service coverage, missed recovery, false recovery and time to first useful restore. Require a minimum recovery opportunity rate. Compare thresholds selected before and after context reversal to expose leakage.

## Limits

Reject-option theory is mostly static and assumes the score is calibrated. It does not model a memory state changing after feedback. Status `PARTIAL/BLOCKED`.


## lit05.md

# R22 literature 05 — wearable cross-study generalization

Status: **PARTIAL/BLOCKED**.

A cross-study analysis of wearable datasets (<https://proceedings.mlr.press/v248/kasl24a.html>) examines acute-illness monitoring across heterogeneous sensors, protocols and populations. The paper shows that device placement, sampling, preprocessing and population differences affect transfer. A related smartphone activity benchmark (<https://www.nature.com/articles/s41597-024-03951-4>) provides cross-dataset baselines and documents failures from units, sampling rates, labels and demographic shifts.

For DMPM, this is a data-shift control. Run memory policy evaluation under changes to event rate, missingness, channel vocabulary and source population. A stable ranking under only one representation is insufficient. Neither study measures autobiographical memory or personality. Credentialed raw data, consent and feature harmonization are required before any external result can be labeled beyond PARTIAL.
