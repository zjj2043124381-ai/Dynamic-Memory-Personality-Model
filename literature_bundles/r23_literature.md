# Round 23 literature bundle


## lit01.md

# R23 lit01 — When to Retrieve
Source: https://aclanthology.org/2025.ranlp-1.73/

When to Retrieve trains an adaptive retrieval LLM to emit a retrieval decision and compares always-retrieve, parametric-only, and popularity-threshold policies on PopQA. The reported design treats retrieval as a decision with a measurable benefit and cost rather than an always-on component.

R23 mapping: use retrieval-gate value as a baseline for the read-estimation head. Evaluate whether dynamic personalization improves over always-read and no-read at the same retrieval budget, and separate answer accuracy from retrieval frequency. Limitation: factual QA retrieval differs from autobiographical memory and does not model writing or erasure. Status PARTIAL/BLOCKED.


## lit02.md

# R23 Literature 02 — 长期记忆评估的可比性

状态：`PARTIAL`; release gate：`BLOCKED`。

- [Same answers, different scores](https://vbcherepanov.com/papers/same-answers-different-scores.pdf) studies how model, judge, retrieval depth, prompt and cost accounting alter long-term memory benchmark scores. It reports that evaluation choices can exceed the small gains commonly highlighted in system comparisons and provides a no-model-call recomputation checklist.
- [MemEval](https://github.com/ProsusAI/MemEval) standardizes backbone, embeddings, scoring and end-to-end token cost across nine memory systems and LoCoMo/LongMemEval. It combines token F1 with judge scores and category breakdowns.

DMPM映射：情境反转实验必须冻结 backbone、judge、embedding、retrieval depth、prompt、seed和cost ledger。报告端到端建设、维护、检索和回答成本，不能只计读取token。用同案重放比较动态门和强基线，若排名随评估选项改变则保留 BLOCKED。以上主要是工程评估框架，不提供真人因果证据。


## lit03.md

# R23 文献 3/5：固定存储、重尾观测和鲁棒变点

状态：`PARTIAL`，发布门：`BLOCKED`。

Wang 等人的预算检测论文[Online Changepoint Detection on a Budget](https://arxiv.org/abs/2201.03710)报告未归一化 lognormal 流会明显损害 Gaussian 检测，而归一化可以恢复表现。该限制对记忆价值网络很重要，因为高损失事件可能只是重尾噪声。

R23 应比较原始值、robust scaling、截尾损失和不确定性扩张。动态策略只能依赖历史前缀估计尺度，不能用测试分布的全局方差。输出要包含标准化参数、检测阈值和每人错误恢复。固定存储还要记录被淘汰的历史候选，避免“遗忘”只是缓存溢出。


## lit04.md

# R23 literature 4/5 — information-directed exploration and regret

## Sources

- Russo and Van Roy, *Learning to Optimize via Information-Directed Sampling* (NeurIPS 2014): https://proceedings.neurips.cc/paper_files/paper/2014/hash/90720a2fcc41f9332e6a1558da327089-Abstract.html . IDS trades squared expected regret against mutual information about the optimal action and supplies regret bounds in broad bandit models.
- Arumugam and Van Roy, *The Value of Information When Deciding What to Learn* (NeurIPS 2021): https://arxiv.org/abs/2110.13973 . Rate-distortion learning targets are combined with information-directed acquisition to balance learnability and performance shortfall.

## Relevance

The strong baseline should include an information-directed gate, not only reward-Q and windows. It is a fair test of whether the proposed value network improves decisions because it knows which information matters, rather than because it reads fewer items.

## R23 protocol

Use the same future ledger, read slots, payload bytes, write budget and tuning calls. Compute an IDS-style ratio with decision gain, not entropy alone. Include a no-information negative control and an omitted environment mechanism. Report regret, paired loss, per-person harm and delayed recovery.

## Limits

Bandit regret results assume feedback structure and do not include stale memory write contamination. A better regret value does not imply a human personality mechanism. Status `PARTIAL/BLOCKED`.


## lit05.md

# R23 literature 05 — open wearable data and consent boundaries

Status: **PARTIAL/BLOCKED**.

**OpenMyHeartCounts (OpenMHC)** (<https://arxiv.org/abs/2607.16235>) releases more than 60 million hours of wearable data across 19 sensor channels from up to 11,894 consenting participants, with linked health, lifestyle, mood and behavior variables. It proposes standardized downstream prediction, imputation and forecasting tracks.

OHC-style data can test whether a memory gate generalizes across long time series and missingness, but sensor history is not a diary and cannot establish identity or personality. DMPM should use only the documented consent scope, hash feature extraction and keep raw records outside GitHub. Report forecast loss, missingness robustness and calibration separately from memory-operation metrics. Until access and licensing are verified, this path is BLOCKED.
