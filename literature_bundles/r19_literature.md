# Round 19 literature bundle


## lit01.md

# R19 lit01 — BEE continual test-time adaptation
Source: https://arxiv.org/abs/2508.12643

BEE studies exploration–exploitation in continual test-time adaptation. It argues that deep-layer updates can react slowly to shifts in shallow features and that one model can forget earlier domains while exploring a new one. The mean-teacher and multi-level consistency design is a useful control for dynamic memory: a stable teacher can preserve prior behavior while a student explores the current context.

R19 mapping: compare a dynamic memory gate with a mean-teacher/source-anchor gate under equal update, queue, and restore budgets. Include a repeated-domain return after reversal and measure recovery delay and retained old-domain loss. Limitation: visual-domain adaptation is not person-level memory. Status PARTIAL/BLOCKED.


## lit02.md

# R19 Literature 02 — RAG污染与安全检索

状态：`PARTIAL`; release gate：`BLOCKED`。

- [Benchmarking Poisoning Attacks against RAG](https://arxiv.org/abs/2505.18543) covers five QA datasets, ten expanded variants, 13 poisoning attacks and seven defenses. It tests sequential, branching, conditional, loop, conversational, multimodal and agent RAG, finding residual susceptibility and weak generalization of defenses.
- [SafeRAG](https://aclanthology.org/2025.acl-long.230/) introduces a security benchmark where external unverified knowledge can be manipulated. Its abstract separates noise, retrieval and generation attack stages rather than treating all errors as hallucination.

DMPM映射：把污染注入作为记忆写入估值的负对照。对同一事件设置可信来源、恶意来源和无关相似来源，冻结预算和检索深度，记录错误记忆存活时间、误恢复次数、污染扩散到摘要的比例。估值网络若只预测即时预测收益而忽略未来污染成本，不得声称净收益。两篇工作主要针对RAG，不等同于个体人格记忆，状态 PARTIAL/BLOCKED。


## lit03.md

# R19 文献 3/5：检测器与学习器的模块化公平比较

状态：`PARTIAL`，发布门：`BLOCKED`。

[D​AL: A Practical Prior-Free Black-Box Framework for Piecewise Stationary Bandits](https://arxiv.org/abs/2501.19401) 把任意静态 bandit 学习器与变点检测器组合，目标是不知道非平稳先验时仍能工作。它的模块化启示是把“检测”与“记忆读取/写入”分开比较。

R19 应固定同一 reward-Q 或 UCB 学习器，只替换检测器与记忆策略。比较 DAL、BOCPD、CUSUM、动态门和无检测窗口。每个模块共享动作、更新和超参预算，单独计 detector calls、reads、writes、payload bytes、false alarms、delay、misses。检测后重启不能获得反转真值。

[D​etection Is All You Need] 的 bandit 证据不能直接外推到人格，但能检验动态门是否只是受益于更快的变化检测。若检测器和估值器共同调参且读取测试损失，结果必须 `BLOCKED`。


## lit04.md

# R19 literature 4/5 — nonmyopic value and adaptive submodularity

## Sources

- Krause, Singh, and Guestrin, *Near-optimal nonmyopic value of information in graphical models* (UAI 2005): https://www.graphics.stanford.edu/courses/cs321-07-fall/Private/Readings/guestrin-uai2005.pdf . The paper gives a constant-factor approximation for selecting observations under a submodular value objective and notes that exact conditional-entropy computation can be intractable.
- Golovin and Krause, *Adaptive Submodularity: Theory and Applications in Active Learning and Stochastic Optimization* (JAIR 2011): https://s.aaai.org/Papers/JAIR/Vol42/JAIR4212.pdf . Under adaptive monotonicity and adaptive submodularity, greedy selection has a near-optimality guarantee for sequential observations.

## Relevance

A memory gate is nonmyopic when reading now changes later read values through trust, write and recovery states. A greedy `highest current V_read` policy is defensible only after testing approximate adaptive-submodularity conditions. Heterogeneous payload costs break the unweighted guarantee. Add cost-normalized marginal value and a two-step lookahead baseline.

## R19 protocol

For each person, generate the same future ledger and enumerate one-step and two-step read schedules under an identical byte/write budget. Compare myopic value, cost-normalized greedy, two-step value, random same-budget, and full-read. Log diminishing returns violations. If the estimated marginal value increases after a prior read, record a violation rather than silently applying a greedy theorem.

## Limits

The theorems assume a valid stochastic objective and often monotonicity. False-memory writes and negative information can make value non-monotone. Therefore no approximation guarantee transfers automatically to DMPM. Status `PARTIAL/BLOCKED`.


## lit05.md

# R19 literature 05 — cross-dataset longitudinal transfer

Status: **PARTIAL/BLOCKED**.

**GLOBEM** provides multi-year passive-sensing data from 497 users and more than 700 person-years (<https://arxiv.org/abs/2211.02733>, PhysioNet access <https://physionet.org/content/globem/1.1/>). Its platform paper (<https://doi.org/10.1145/3569485>) evaluates 19 methods across four institute-year datasets and reports weak transfer, often close to a majority baseline. Individual and population differences dominate many failures.

For DMPM, use leave-person, leave-year, leave-institute and leave-dataset splits. A model that improves one synthetic reversal but fails cross-source transfer cannot be called generally personalized. Record feature version, credentialed access, consent scope and split hashes. GLOBEM predicts well-being labels from passive sensing, not autobiographical memory or stable personality, so it is an external robustness test only. Raw records and clinical interpretation remain BLOCKED.
