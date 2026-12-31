# Round 21 literature bundle


## lit01.md

# R21 lit01 — The Erasure Illusion
Source: https://arxiv.org/abs/2512.19025

The Erasure Illusion stress-tests whether forgetting evaluations generalize from exact examples to surrogate examples. It argues that removing a verbatim training trace can leave learned style, behavior, or related knowledge intact. This is a direct warning against declaring permanent deletion successful from one query family.

R21 mapping: use original, paraphrased, semantically related, and behaviorally conflicting probes after each forget operation. Pre-register a minimum probe family and report the worst probe, not only the average. Limitation: the benchmark focuses on unlearning evaluation and not online dynamic memory. Status PARTIAL/BLOCKED.


## lit02.md

# R21 Literature 02 — 医疗记忆污染与事后审计

状态：`PARTIAL`; release gate：`BLOCKED`。

- [Memory Poisoning Attack and Defense on Memory-Based LLM Agents](https://arxiv.org/abs/2601.05504) studies query-only poisoning in EHR agents using GPT-4o-mini, Gemini-2.0-Flash and Llama-3.1-8B-Instruct with MIMIC-III-derived data. It reports that realistic pre-existing legitimate memories reduce attack effectiveness and evaluates composite trust scoring plus temporal/pattern sanitization.
- [MemAudit](https://arxiv.org/abs/2605.23723) combines counterfactual memory influence with structural anomaly detection. The indexed report tests against MINJA-style poisoning in QA and long-horizon reasoning and identifies an operating boundary as poisoned records become dense.

DMPM映射：将“信任估值”拆成来源可靠性、时间衰减、跨事件一致性和已撤回派生物四项。审计必须支持反事实删去一条记忆后重放，计算其因果影响，而不是只看相似度。医疗数据的隐私和任务分布限制很强，不能把 MIMIC 结果当作一般人格验证。


## lit03.md

# R21 文献 3/5：多变点与选择性反应

状态：`PARTIAL`，发布门：`BLOCKED`。

[The Cost of Learning Under Multiple Change Points](https://arxiv.org/abs/2602.11406) 指出多变点环境中传统高置信检测会出现 endogenous confounding，并提出 horizon-free 的 Anytime Tracking CUSUM。其核心是忽略小而不可检测的变化，同时快速响应足够大的变化。

R21 应生成小反转、可检测反转、连续多个反转和回到旧模式。对每个变化估计 detection delay、false alarm、missed shift、恢复次数和历史污染。门控器必须对不可检测变化输出 abstain/unknown，而不是强制永久遗忘。只报告平均损失会掩盖极端个体，需同时报告 worst-person 和 CVaR。

ATC 的可检测性假设是边界，不能把其理论保证迁移到隐含人格状态。


## lit04.md

# R21 literature 4/5 — general risk and heteroscedastic uncertainty

## Sources

- Bates, Angelopoulos, Lei, Malik, and Jordan, *Distribution-Free, Risk-Controlling Prediction Sets* (JACM 2021): https://arxiv.org/abs/2101.02703 . A held-out calibration set controls expected loss for set-valued predictions at a target level, including cost-sensitive losses.
- Romano, Patterson, and Candès, *Conformalized Quantile Regression* (NeurIPS 2019): https://proceedings.neurips.cc/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html . Quantile regression plus conformal calibration adapts interval width to heteroscedasticity while retaining marginal coverage under exchangeability.

## Relevance

False recovery and missed recovery are asymmetric, heteroscedastic losses. A single confidence score cannot calibrate both. Use a set-valued decision such as {read, pause, restore} with a loss table, or calibrate separate upper bounds for false restore and missed restore.

## R21 protocol

Freeze a calibration partition before tuning. Calibrate thresholds for a pre-specified vector of losses, then evaluate the joint vector after stable, reversal and noise shifts. Report marginal risk, worst-person risk, simultaneous confidence bounds and coverage. A threshold chosen after looking at the reversal outcome must be marked invalid.

## Limits

Risk control is only as valid as calibration and loss monotonicity. It does not control a latent counterfactual or make an adaptive write safe. Status `PARTIAL/BLOCKED`.


## lit05.md

# R21 literature 05 — theory plus machine learning across contexts

Status: **PARTIAL/BLOCKED**.

**BEAST-GB**, Predicting human decisions with behavioural theories and machine learning, Nature Human Behaviour (2025), <https://www.nature.com/articles/s41562-025-02267-6>, combines a behavioral theory with gradient boosting and reports better prediction than neural and several behavioral baselines on two large datasets, including unseen experimental contexts. Code and analyses are linked at <https://doi.org/10.17605/OSF.IO/VW2SU>.

The design suggests a strong comparison for DMPM: combine interpretable context features with a memory gate, then evaluate a new context without tuning on it. Report whether dynamic memory adds incremental value after a theory-based context model. The paper concerns lottery decisions, so it cannot establish personality or memory formation. DMPM must preserve same-budget cost and participant-held-out tests.
