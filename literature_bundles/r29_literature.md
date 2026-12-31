# Round 29 literature bundle


## lit01.md

# R29 lit01 — LLM-independent adaptive retrieval
Source: https://aclanthology.org/2025.emnlp-main.439/

This EMNLP 2025 paper uses query-side features such as entity popularity and question type to decide whether retrieval is needed, avoiding an LLM-based uncertainty call. It reports comparable downstream performance to more complex adaptive retrieval methods with lower compute and fewer model calls.

R29 mapping: make the read-estimation head compete with a cheap non-neural gate using only event type, recency, conflict count, and source reliability. If the dynamic value network cannot beat this same-budget gate, the added architecture is not justified. Limitation: retrieval need is not the same as memory writing, trust, or personality change. Status PARTIAL/BLOCKED.


## lit02.md

# R29 Literature 02 — 长期污染的总实验合同

状态：`PARTIAL`; release gate：`BLOCKED`。

- [Memory Poisoning in EHR Agents](https://arxiv.org/abs/2601.05504) shows that legitimate memories and realistic task context can lower query-only attack success and evaluates trust-aware sanitization.
- [MemoryDojo](https://arxiv.org/abs/2611.09721) traces the lifecycle of poisoned information across memory architectures and later behavior.
- [Hindsight](https://aclanthology.org/2026.acl-demo.27/) separates world, experience, observation and opinion networks and reports benchmark-specific gains; it does not establish human trait learning.

R29 统一实验合同：冻结逐人未来、记忆类型、来源版本、写入/读取预算、seed和运行时。比较 full/no/random/reward-Q/change-point-Q、三头门和类型隔离门。设置稳定、突变、渐变、瞬时噪声、错误上下文、投毒、撤回再恢复七种条件。标签包括增量价值、错失损害、误恢复、延迟恢复、污染残留、跨类型泄漏、服务覆盖和成本。执行 paraphrase/role-swap/derived-summary probes，并由第二实现独立重放。所有真人人格或意识解释保持 BLOCKED。


## lit03.md

# R29 文献 3/5：模型恢复和实验设计先于机制结论

状态：`PARTIAL`，发布门：`BLOCKED`。

[Designing Optimal Behavioral Experiments Using Machine Learning](https://arxiv.org/abs/2305.07721) 要求先定义可模拟的生成模型和设计变量，用 Bayesian optimal experimental design 区分模型，并在真实实验前做模型检查与参数评估。[Wilson 与 Collins 的计算建模规则](https://elifesciences.org/articles/49547) 进一步强调 model recovery、参数分布影响和生成模型误判。

R29 的文献结论是：在宣称动态记忆胜过强化学习或滑动窗口前，必须完成参数恢复、模型恢复、同预算成本审计、逐人未来隔离和遗漏机制负对照。若多个机制产生相同轨迹，不能从行为预测误差改善推断结构决定意识或持久人格。

最终协议应冻结设计集、评估集、seed、runtime、budget、hash 和失败判据，保留所有 `PARTIAL/BLOCKED`。


## lit04.md

# R29 literature 4/5 — integrated protocol for risk-aware memory value

## Sources

- [Adaptive Conformal Inference Under Distribution Shift](https://proceedings.neurips.cc/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html) provides an online coverage update under changing data distributions, while [Conformal Risk Control](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html) controls general monotone losses under calibration assumptions.
- [Prioritized memory access explains planning and hippocampal replay](https://www.nature.com/articles/s41593-018-0232-z) provides a normative action-utility priority score for memory access.
- [Cavagnaro, Pitt, and Myung, Adaptive Design Optimization](https://papers.neurips.cc/paper_files/paper/2009/file/6cd67d9b6f0150c77bda2eda01ae484c-Paper.pdf) selects informative delays by mutual information over a candidate model set and warns that design optimality depends on that set.

## Integrated R29 design

1. Freeze candidate mechanisms, interval grid, random seeds, person split, and loss weights on a design set. Do not use the latent reversal time or evaluation future while choosing the design.
2. Run six arms with one future ledger: no-read, full-read, random same-budget, reward-Q, change-point-Q, and read/trust/write. Add an information-gain and reject-option diagnostic, not as hidden extra tuning.
3. For each event record predicted read gain, predicted false-recovery damage, predicted missed-recovery damage, calibrated uncertainty, actual paired loss, memory bytes, writes, and restoration delay.
4. Calibrate risk on pre-reversal data, then evaluate stable, abrupt reversal, transient noise and delayed feedback separately. Use adaptive conformal only as a tracked online baseline because its updates consume budget.
5. Release only if the dynamic gate has positive paired net value against every strong baseline, no significant worst-person harm, adequate recovery coverage, equal measured costs, and an independent replay hash. Otherwise retain `PARTIAL/BLOCKED`.

## Boundary

The sources support a risk-aware protocol, not a result. They do not identify a person’s counterfactual memory effect from books, diaries or conversations and do not establish that a dynamic memory architecture creates human personality. R29 therefore remains `PARTIAL`, with real-person intervention, cross-language storage erasure and independent external replication `BLOCKED`.


## lit05.md

# R29 literature 05 — integrated external validation plan

Status: **PARTIAL/BLOCKED**.

Recent behavior-model evidence points in the same direction: Centaur reports held-out participants and six out-of-distribution paradigms (<https://doi.org/10.1038/s41586-025-09215-4>), GLOBEM shows weak cross-dataset transfer (<https://doi.org/10.1145/3569485>), BEAST-GB emphasizes theory plus context generalization (<https://www.nature.com/articles/s41562-025-02267-6>), and LongMemEval separates update and abstention (<https://arxiv.org/abs/2410.10813>). Together these sources support a layered validation rather than a single “personality accuracy” number.

Freeze a future ledger and split by person, time, task, source and language. Compare no-read, full-read, random same-budget, reward-Q, change-point-Q and read/trust/write dynamic memory. Use equal measured bytes/items, write count, tuning calls and latency. Report incremental value, false-forgetting, false-recovery, delayed recovery, pollution, coverage, worst-person and CVaR with simultaneous intervals. Run parameter/model recovery and independent replay hashes. External human data require consent and governance. Without these checks, release stays BLOCKED and any synthetic result stays PARTIAL.
