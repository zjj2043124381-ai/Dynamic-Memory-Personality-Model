# Round 17 literature bundle


## lit01.md

# R17 literature review 01

## Theme

This round extends the test-time memory review from neural fast weights to reversible agent memory and continual adaptation. The central question is whether an update can improve future decisions after a context shift without making obsolete information harder to remove or restoring it at the wrong time.

## Primary sources and findings

### TestDG / DiCoTTA

Primary source: https://arxiv.org/abs/2504.04981

This work treats continual test-time adaptation as an online domain-generalization problem. It uses domain-invariant feature learning, a queue of past embeddings, prototype selection, and a confidence-change rule to detect transitions. The method aims to preserve knowledge while domains change, and it reports leave-one-domain-out and segmentation experiments. The transition detector compares current confidence with preceding batches, so it has an explicit observability assumption.

DMPM mapping: add a confidence-change detector and representative-memory queue as a strong non-stationary baseline. Freeze the queue size and detector threshold before the reversal test. Record false transitions, detection delay, queue bytes, and whether prototypes are recomputed after memory weights change. A detector that sees the latent reversal or post-reversal labels would be invalid.

Limitations: domain-invariant features are not a persistent-personality model. A confidence shift can be caused by transient noise, and prototype updates may carry stale information. The paper does not provide person-level false-recovery costs or exact memory rollback.

### Can Personalized Agents Really Forget? MEMFORGET

Primary source: https://arxiv.org/abs/2612.44150

MEMFORGET evaluates selective forgetting in personalized agents across retrieval and generated behavior, with rule-based checks, LLM screening, and human review. Its reported diagnostics include direct and indirect privacy-erasure accuracy, revoked preferences that still influence decisions, and the effect of retrieval budgets. The abstract reports only 2%–15% target forgetting in tested settings and up to 52 percentage-point differences between direct and indirect erasure.

DMPM mapping: every R17 memory policy must have both a retrieval-level and behavior-level forgetting test. After a preference is revoked, query direct recall, paraphrase recall, a conflicting new preference, and an action choice. Report residual influence from summaries, caches, and derived features. Treat a lower retrieval rate as insufficient if behavior still reflects the revoked memory.

Limitations: the benchmark concerns agent memory operations and may use synthetic or screened scenarios. It does not establish that a human personality is a memory-weighted process. R17 should keep human-personality claims BLOCKED.

### ChronoMem: Version Control and Semantic Rollback

Primary source: https://arxiv.org/abs/2607.27773

ChronoMem introduces versioned memory states and semantic rollback for LLM agents. Its evaluation includes rollback-consistent question answering and history summarization on long-horizon conversational benchmarks with evolving memory states. The key protocol is post-exposure evaluation: after rollback, the agent must answer and summarize as if later updates had never occurred. The paper describes whole-memory snapshots and hybrid retrieval/reranking.

DMPM mapping: use a versioned event ledger rather than in-place weight mutation. Test three operations separately: suppress a memory for current retrieval, restore a previous snapshot, and permanently erase it. After rollback, include queries that depend on derived summaries and cached embeddings, not just the original record. Hash the ledger and index after each operation.

Limitations: the reported rollback queries are generated from dataset anchors and may not capture ambiguous human requests. A linear rollback can discard later valid information. R17 must include branch/fork behavior and measure collateral loss after a rollback.

### ACRFence: rollback side effects

Primary source: https://arxiv.org/abs/2603.20625

ACRFence studies semantic rollback attacks in agent checkpoint restore. It notes that replaying a tool call after restoration can produce a subtly different request and duplicate an irreversible side effect. The proposed mitigation records irreversible effects and enforces replay-or-fork semantics.

DMPM mapping: treat memory rollback as a state operation with side-effect isolation. The experiment must distinguish model-state restoration from external tool effects. Add an exactly-once ledger field and a no-replay negative control. This is important if the personality model is later connected to a chip or an assistant that can act.

Limitations: this is a safety and systems paper rather than evidence for cognitive memory. It does not tell us which memory should be restored.

### Continual Test-Time Domain Adaptation (CoTTA)

Primary source: https://arxiv.org/abs/2203.13591

CoTTA remains the relevant source-anchored baseline. It uses weight-averaged and augmentation-averaged predictions and stochastic restoration toward source weights to reduce error accumulation and catastrophic forgetting in non-stationary domains. It evaluates four classification tasks and one segmentation task.

DMPM mapping: compare source-weight restoration with memory-level suppression and snapshot rollback under the same update and storage budget. A policy should pay for source-anchor reads and restoration writes. Report whether restoration helps only after a true context change or also activates during transient noise.

### TTT++: adaptation can fail

Primary source: https://proceedings.neurips.cc/paper/2021/hash/b618c3210e934362ac261db280128c22-Abstract.html

TTT++ explicitly shows that self-supervised test-time training can deteriorate under severe shifts and proposes offline feature summaries, online moment matching, a queue, and contrastive supervision. The failure analysis is directly relevant to R17: an update can reduce a self-supervised loss while harming the main decision.

DMPM mapping: include a self-supervision-loss improvement versus behavior-loss deterioration counterexample. A value network must predict the main-task incremental value and the cost of collateral damage, not merely the adaptation loss.

## R17 experimental changes

1. Freeze a versioned person-level future ledger before fitting any gate.
2. Add direct recall, paraphrase recall, derived-summary recall, and behavioral influence after revocation.
3. Compare in-place decay, source-anchored restoration, version rollback, and rollback-then-branch under equal measured bytes and update steps.
4. Add a transient-noise condition with no true preference change to estimate false rollback.
5. Record detection delay, false transition rate, missed recovery, collateral new-information loss, and worst-person/CVaR loss.
6. Re-run the same ledger with an independent implementation and compare event/index hashes.

## Evidence boundary

The literature supports versioning, source anchoring, prototype queues, and explicit post-rollback behavior tests. It does not prove that dynamic memory forms human personality or consciousness, and it does not prove superiority over Q-learning or sliding-window baselines. R17 literature status is `PARTIAL`; human-personality and deployment claims remain `BLOCKED`.


## lit02.md

# R17 Literature 02 — long-term contamination, recovery cost, and selective forgetting

状态：`PARTIAL`; release gate: `BLOCKED`. 本轮避开 R16 已用的 SISA、Amnesiac ML、Deep Unlearn、PersistBench 等作为主要证据，专门核验新的原始来源。文献中的 LLM 记忆、知识编辑与机器遗忘不能直接证明人的人格记忆机制。

## 1. MUSE: Machine Unlearning Six-Way Evaluation for Language Models

原文：[Google Research page](https://research.google/pubs/muse-machine-unlearning-six-way-evaluation-for-language-models/) and [arXiv:2407.06460](https://arxiv.org/abs/2407.06460), ICLR 2025. MUSE defines six requirements for unlearning: no verbatim memorization, no knowledge memorization, no privacy leakage, retain-set utility, scalability with deletion size, and sustainability under sequential requests. The benchmark is built around language-model unlearning rather than retrieval-only memory. The authors report that algorithms vary substantially across the six dimensions and that privacy leakage is not solved by a single utility score.

**DMPM mapping.** A memory policy should be evaluated across a sequence of deletions and recoveries, not just one event. Add six ledgers: exact-text probe, semantic/related-fact probe, privacy or membership probe, retain behavior, computation/storage cost, and repeated deletion stability. The three-head estimator must predict the expected cost of a future deletion and its retain damage. A policy that stops reading but leaves a paraphrase or derived summary active fails the semantic and provenance probes.

## 2. OpenUnlearning

原文：[NeurIPS 2025 benchmark page](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3e4a38f228427ab819ba7899003a44b1-Abstract-Datasets_and_Benchmarks_Track.html). OpenUnlearning integrates 13 unlearning algorithms, 16 evaluations, three benchmarks (TOFU, MUSE and WMDP), and more than 450 public checkpoints. It also performs meta-evaluation of whether metrics are faithful and robust. The contribution is protocol breadth, not a claim that any algorithm is universally correct.

**DMPM mapping.** Use a metric-selection audit before optimizing the value network. For each forget or recovery action, pre-register which metrics are direct behavior, related knowledge, privacy, retain utility, sequential stability and cost. Report metric disagreement. If the gate wins only on a single Brier or log-loss measure while failing related-memory or retain probes, mark it `PARTIAL`, not a gain.

## 3. PersistBench: When Should Long-Term Memories Be Forgotten by LLMs?

原文：[arXiv:2602.01146](https://arxiv.org/abs/2602.01146), ICML 2026. PersistBench evaluates 18 frontier and open-source LLMs for long-term memory safety. It defines cross-domain leakage, where an old memory is injected into a new task, and memory-induced sycophancy, where a stored user preference reinforces bias. The abstract reports median failure rates of 53% on cross-domain samples and 97% on sycophancy samples. It also measures beneficial memory use, so indiscriminate deletion is not the intended solution.

**DMPM mapping.** Add a “wrong-context activation” cost to the read and trust heads. The same memory should be tested in a matching context, a neutral unrelated context, and an adversarial context. The policy receives no domain label unavailable at decision time. A recovery can be harmful even when its local prediction is correct if it increases sycophancy or leaks a private detail. Record beneficial-use coverage separately from leakage and sycophancy rates.

## 4. ForgetBench: forgetting dynamics under sequential editing

原文：[arXiv:2607.26455](https://arxiv.org/abs/2607.26455). ForgetBench constructs temporally ordered knowledge streams and evaluates concept-based QA and scenario-based QA at multiple editing stages. It indexes memory age by the number of subsequent edits and reports temporal decay, retention strength and cross-instance stability. The authors find distinct forgetting trajectories and a recurring tension between long-term retention and generalization.

**DMPM mapping.** The current experiment should index every memory by age and by number of intervening writes, not only wall-clock time. Evaluate a useful memory, an invalidated memory, and a memory that becomes useful again after several edits. The recovery head must predict both recovery value and expected delay. A single end-of-run score hides the cost of a policy that recovers too late or never recovers.

## 5. MemGuard: preventing heterogeneous memory contamination

原文：[arXiv:2605.28009](https://arxiv.org/abs/2605.28009), EMNLP 2026. MemGuard separates stable user facts, episodic events and behavioral rules by functional type during writing and retrieval. Across hallucination and long-horizon conversation benchmarks it reports up to 28.27% improved memory reliability while retrieving up to 5.8x fewer memory tokens than prior methods. The result depends on type annotations and benchmark definitions. It does not establish a human trait/episodic distinction.

**DMPM mapping.** Keep the project’s three layers, but make the type boundary explicit. Stable habit, contextual episode and recent evidence should have separate read, trust, write, forget and recover gates. Add cross-type contamination tests: an episode must not be promoted to a stable trait without repeated independent evidence, and a stable trait must not suppress a contrary recent observation. Measure the number of retrieved tokens and the wrong-type activation rate.

## 6. LLM Unlearning Reveals a Stronger-Than-Expected Coreset Effect

原文：[arXiv:2504.10185](https://arxiv.org/abs/2504.10185), COLM 2025. The study reports that a small coreset of the forget set can drive much of the apparent unlearning effect across current benchmarks and methods such as NPO and RMU. A keyword-based analysis suggests that high-impact tokens can account for a large portion of the benchmark change. The result warns that benchmark success may depend on a compact shortcut rather than broad removal of the forget distribution.

**DMPM mapping.** For a memory policy, test whether a small number of salient events or keywords cause the apparent gain. Re-run the reversal experiment after masking or permuting high-impact cues, and compare full-event deletion with coreset deletion. A value network trained on only salient cues may overestimate general memory value. Include a “coreset-only” negative control and report generalization to paraphrased or relation-reversed events.

## 7. Erasing Without Remembering: Implicit Knowledge Forgetting

原文：[ACL 2026](https://aclanthology.org/2026.acl-long.88/) and preprint [arXiv:2502.19982](https://arxiv.org/abs/2502.19982). The work evaluates 15 unlearning methods across three datasets and expands the forget scope to paraphrases, subject replacements, reversed relations and one-hop reasoning. It reports that models can still recall related knowledge and retain target facts in intermediate layers even when direct target answers are suppressed.

**DMPM mapping.** “No answer” is insufficient evidence of forgetting. For each deleted or frozen event, add paraphrase, role-swap, relation-reversal and one-hop derived probes. Inspect the retrieval ledger and any derived summary or embedding. A policy that merely lowers prediction weight while retaining an active relation should be labelled `PARTIAL`; recovery cost includes residual contamination in later writes.

## 8. MU-Coreset and SemEval-2025 sensitive-content task

原始来源：[MU-Coreset code](https://github.com/OPTML-Group/MU-Coreset), [SemEval-2025 Task 4](https://aclanthology.org/2025.semeval-1.329/). MU-Coreset provides reproducible coreset ratios and scripts. SemEval Task 4 spans long-form synthetic documents, synthetic PII biographies and real documents sampled from a training corpus. It separates forget and retain performance across heterogeneous content. The challenge is useful for protocol design but its synthetic portions do not represent personal memory or causal personality change.

**DMPM mapping.** Use a three-level external validation ladder. First use synthetic counterfactual event ledgers for exact ground truth. Second use public observational dialogues with speaker- and dialogue-level isolation. Third require a consented intervention or correction record before claiming individual-level causal memory effects. Do not treat a synthetic biography or a benchmark forget score as a human-personality result.

## R17 experiment contract

Freeze a person-level future ledger before fitting any estimator. Compare full read, no read, random same-budget, reward-Q, change-point-Q, action/context windows, a three-head gate, and a type-isolated MemGuard-style gate. Use stable, abrupt reversal, gradual reversal, transient noise, wrong-context and recurrence conditions. Equalise measured payload scans, read/write/tuning calls and storage. For each memory record age, intervening writes, type, source, version, withdrawal state and derived descendants. The value target must include incremental prediction value, wrong-context leakage, sycophancy or agreement distortion, false recovery, missed recovery, delayed recovery, write pollution, and service coverage. Run paraphrase, relation-reversal and coreset controls. Report paired per-person effects, worst-person/CVaR, simultaneous confidence bounds and an independent replay hash. Until these controls run on external held-out data and a second implementation, retain `PARTIAL/BLOCKED`.


## lit03.md

# R17 文献审查 3/5：更新的非平稳 RL、变点检测与预算公平性

状态：`PARTIAL`，发布门：`BLOCKED`。本轮使用了可访问的 2025–2026 预印本，也保留较早的原始基线作为可复现对照。新论文的实验结果不能直接替代本项目的逐人账本。

## 1. 非平稳 ICRL 的证据管理框架

Xu 与 Ding 的 [In-Context Reinforcement Learning under Non-Stationarity: A Survey](https://arxiv.org/abs/2607.11906) 将系统拆成策略、上下文管理器和变化环境，区分奖励、动力学、接口变化以及旧情境复现。其摘要提出 recovery curves、resource accounting、以及对 stale/missing evidence 的 paired interventions，并展示冻结模型在 20 个任务种子上的奖励符号变化实验。

对 R17 的贡献是把动态记忆实验的主指标从单一平均损失扩展为恢复曲线、资源账本和成对干预。反转后必须分别测全读、停读、随机同预算、动态读取、旧证据注入和旧证据删除。论文仍是综述和示例框架，不能证明某种门控机制优于强基线，故本项目仍保持 `PARTIAL`。

## 2. 检测增强学习（DAL）

Gerogiannis 等人的 [DAL: A Practical Prior-Free Black-Box Framework for Piecewise Stationary Bandits](https://arxiv.org/abs/2501.19401) 将任意静态 bandit 算法与变点检测器结合，目标是在未知非平稳结构下工作。论文报告合成与真实数据的广泛比较，并强调 prior-free 的检测增强方式。

R17 可以把 DAL 作为动态记忆门之外的强基线。关键是同一个静态学习器、同一训练和检测预算、同一逐人未来，只有上下文管理策略不同。要记录 detector calls、重启次数、延迟、误报、累计损失和最差个体。DAL 的 bandit 设定不等于有记忆的人格模型，不能直接外推长期人格，只能用来检验“检测后暂停/重置”是否已经解释收益。

## 3. 过期 replay 的检测与删除

Yang 的 [Changepoint-Aware World Models](https://arxiv.org/abs/2609.18950) 在 DreamerV3 世界模型中用在线 CUSUM 监测预测误差，发现动力学突变后刷新过期 replay，同时保留学习到的表征。摘要报告在模拟机器人重力和执行器增益变化中，触发后的前 30k 帧累计回报较被动重训高 95–153，且与重新生成模型的基线在渐近阶段相当。

对本项目的启示是将“删除记忆”拆为删除预测权重、删除 replay 样本和保留表征三种操作。R17 应加入 stale replay 但保留来源索引的对照，并报告触发延迟和旧样本重新写入率。该工作是机器人模拟和 workshop 预印本，不能证明永久删除在个体记忆或人格预测中普遍有利。

## 4. 多变点下选择性检测

Gafni、Iyengar 与 Zeevi 的 [The Cost of Learning Under Multiple Change Points](https://arxiv.org/abs/2602.11406) 研究多个变点下的在线学习，指出传统高置信检测可能遭遇 endogenous confounding，并提出 horizon-free 的 Anytime Tracking CUSUM。其核心原则是忽略小而不可检测的变化，同时对足够大的变化快速响应，并给出接近 minimax 的 regret 界。

R17 首轮反转不应把所有短暂噪声都视为应遗忘事件。应预先定义最小可检测效应，报告小变动的保持率和大变动的响应延迟。动态记忆若以一次噪声触发永久降权，必须在多变点压力测试中记录误删代价。该理论依赖可检测性条件，若个体信号太弱，应报告“不可判定”而不是强迫恢复或遗忘。

## 5. 变点检测与非平稳 RL 的经典对照

[Restarted BOCPD-UCRL2](https://arxiv.org/abs/2304.00232) 说明检测延迟和误报会进入非平稳 regret，[SW-UCRL](https://arxiv.org/abs/1805.10066) 说明窗口长度决定适应速度与历史偏差，[Reinforcement Learning in Non-Stationary Environments](https://arxiv.org/abs/1905.03970) 说明检测后使用独立 Q 表可以避免旧情境污染。R17 必须包含这些对照，不能只比较动态记忆和一个未调参 Q 学习器。

## 6. 固定计算与误差指标

[Online Changepoint Detection on a Budget](https://arxiv.org/abs/2201.03710) 约束在线检测的固定存储和每点最坏计算，并用同时惩罚定位误差、漏检和额外检测的指标。它还显示未归一化 lognormal 流会显著损害 Gaussian 假设。R17 应记录候选 run-length 缓冲区、估值调用、payload 条目和存储字节，且在 stable、reversal、gradual drift、transient noise 和重尾噪声下报告误报与漏报。

[Sequential Changepoint Detection in Neural Networks with Checkpoints](https://arxiv.org/abs/2010.03053) 用 checkpoint 预测得分和顺序广义似然比检验，并对 Type-I 错误给出控制思路。R17 可以把冻结的预测 checkpoint 作为“变化证据”分支，防止估值网络同时改变预测器和检测阈值而产生自证循环。

## 7. 动态遗忘的 bandit 对照

Lu、Adams 与 Kantas 的 [On Adaptive Estimation for Dynamic Bernoulli Bandits](https://arxiv.org/abs/1712.03134) 说明固定样本均值在动态 Bernoulli bandit 中反应过慢，并提出自适应遗忘版本的 epsilon-greedy、UCB 和 Thompson sampling，与 SW-UCB、D-UCB 比较。R17 应至少加入一种自适应遗忘强基线，否则动态记忆的优势可能只是对比了过于僵化的全历史模型。

## 8. R17 试验协议

1. 预注册四类环境：稳定、突然反转、渐变、暂态噪声，并另外加入重尾观测和多个变点。
2. 在训练人群上选择 detector hazard、CUSUM 阈值、窗口、遗忘率、恢复阈值和成本权重。测试人群完全冻结参数。
3. 共享每人同一未来账本和随机种子，所有策略使用同一动作、更新、读取、写入和检测预算。
4. 记录 detector_calls、memory_items、bytes_read、writes、false_alarm、detection_delay、missed_shift、false_recovery、missed_recovery、pollution、coverage 和最差个体损失。
5. 主要比较 full-read、no-read、random same-budget、reward-Q、change-point-Q、SW-UCRL/窗口、adaptive-forgetting bandit、DAL 与三头估值门。
6. 先做参数恢复和模型恢复，再进行逐人净损失、CVaR、simultaneous CI 和独立双实现重放。成本不等价、外部逐人数据缺失、跨语言存储未复验时，保持 `PARTIAL/BLOCKED`。

## 原始来源

- https://arxiv.org/abs/2607.11906
- https://arxiv.org/abs/2501.19401
- https://arxiv.org/abs/2609.18950
- https://arxiv.org/abs/2602.11406
- https://arxiv.org/abs/2304.00232
- https://arxiv.org/abs/1805.10066
- https://arxiv.org/abs/1905.03970
- https://arxiv.org/abs/2201.03710
- https://arxiv.org/abs/2010.03053
- https://arxiv.org/abs/1712.03134


## lit04.md

# R17 literature review 4/5

## Question for this round

R16 separated the nominal value of reading from the cost of a read. R17 adds three requirements. The gate must separate *choosing to read* from *choosing to abstain*, report a calibrated risk-coverage curve, and avoid claiming a person-level counterfactual gain from observational prediction alone. The target remains the pre-decision net value

`V(m,x) = E[min_a L(a,Y)|x] - E[min_a L(a,Y)|x,m] - c_read`,

with separate labels for false recovery, missed recovery, delayed recovery, write pollution, and lost learning.

## New primary sources

### Active learning and information gain

- Houlsby, Huszar, Ghahramani, and Lengyel, [Bayesian Active Learning for Classification and Preference Learning](https://mlg.eng.cam.ac.uk/pub/pdf/HouHusGha11a.pdf), expresses data utility through predictive entropy and applies it to Gaussian-process classification and preference learning. It treats active learning as reducing uncertainty with fewer labels and relates decision-theoretic and information-theoretic acquisition. This suggests an information-gain baseline for selecting a memory probe.
- The acquisition objective is still model dependent. A memory probe can reduce entropy while increasing downstream action loss if the retrieved item is stale or is written back incorrectly. R17 should compare entropy gain, expected action loss reduction, and the learned value head using the same probe and payload budget.

- Russo and Van Roy, [Learning to Optimize via Information-Directed Sampling](https://proceedings.neurips.cc/paper_files/paper/2014/hash/90720a2fcc41f9332e6a1558da327089-Abstract.html), minimize a ratio between squared expected regret and mutual information about the optimal action. The result gives regret bounds and simulations against UCB, Thompson sampling, and knowledge-gradient methods in bandit models.
- The bandit feedback assumption does not include a memory record that changes the future learner. For DMPM, add a write-state transition to the ledger and count information acquisition, memory reads, state updates, and tuning calls separately.

### Selective prediction and reject decisions

- Franc, Prusa, and Voracek, [Optimal Strategies for Reject Option Classifiers](https://www.jmlr.org/beta/papers/v24/21-0048.html), prove that cost-based, bounded-improvement, and bounded-abstention formulations share a Bayes classifier with a randomized selection function. They provide Fisher-consistent estimators of a proper uncertainty score for classification, ordinal, and structured-output settings.
- This result supports treating “pause reading” as a reject decision with an explicit abstention cost or a fixed coverage target. It does not solve a sequential restore problem. A gate that abstains too often can satisfy risk while never recovering useful memories, so R17 must report coverage, missed recovery, and time to first correct restore.

- Geifman and El-Yaniv, [Selective Classification for Deep Neural Networks](https://papers.neurips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html), calibrate a confidence threshold to a user-specified risk. Their ImageNet example reports approximately 2% top-5 error with about 60% test coverage and high-probability control.
- The guarantee is calibrated on a holdout distribution and is not automatically valid after an unobserved context reversal. Use pre-reversal calibration only, then evaluate stable, abrupt-reversal, transient-noise, and delayed-feedback strata separately.

- Gangrade, Kag, and Saligrama, [Selective Classification via One-Sided Prediction](https://proceedings.mlr.press/v130/gangrade21a/gangrade21a.pdf), construct class-specific decision regions with an abstention gap. Their experiments on CIFAR-10, SVHN, and Cats-vs-Dogs show high-accuracy coverage advantages over several alternatives. The one-sided risk formulation is useful for an asymmetric error budget, but the data are static and do not include memory poisoning.

### Risk-controlling prediction sets

- Bates, Angelopoulos, Lei, Malik, and Jordan, [Distribution-Free, Risk-Controlling Prediction Sets](https://arxiv.org/abs/2101.02703), calibrate set-valued predictions on held-out data to control expected loss at a target level. The paper demonstrates cost-sensitive losses in multiple large-scale tasks and gives finite-sample control under its calibration assumptions.
- Romano, Patterson, and Candès, [Conformalized Quantile Regression](https://proceedings.neurips.cc/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html), combines quantile regression with conformal calibration to obtain heteroscedastic intervals and reports shorter intervals than less adaptive conformal baselines on regression datasets.
- Both methods rely on an exchangeability or calibration assumption. A reversal changes the data distribution and adaptive retrieval changes the filtration. In R17, use a frozen pre-reversal calibration set, calculate marginal and per-person risk separately, and mark any post-reversal coverage guarantee as `PARTIAL` unless a valid shift-robust argument is provided. Intervals can bound prediction loss, not unobserved human intervention effects.

### Individualized decisions and counterfactual identification

- [Personalized decision making – A conceptual introduction](https://doi.org/10.1515/jci-2022-0050) distinguishes individual treatment effects from conditional average treatment effects and explains that individual counterfactual responses are generally non-identifiable. It shows how experimental and observational data can provide bounds under explicit assumptions.
- [Causal Effect Models for Realistic Individualized Treatment and Intention to Treat Rules](https://pmc.ncbi.nlm.nih.gov/articles/PMC2613338/) develops a causal effect model with locally efficient doubly robust inverse-probability weighting for individualized interventions. It clarifies that realistic treatment rules need an intervention definition and a causal estimand, rather than a prediction score alone.
- [Counterfactual clinical prediction models could help to infer individualized treatment effects in randomized controlled trials](https://www.sciencedirect.com/science/article/pii/S0895435620300445) illustrates the distinction between population-level RCT averages and patient-level benefit/harm using a large stroke trial. The paper warns that an intervention beneficial on average can harm a minority, which maps directly to the project’s worst-person and CVaR requirements.
- These sources imply that a “personalized memory gain” label requires a randomized memory-read/write intervention or a justified sequential causal design. A held-out person’s transcript can measure prediction, not the causal effect of changing that person’s memory state. Keep such results `PARTIAL` and the causal claim `BLOCKED`.

- Kallus and Zhou, [Balanced Policy Evaluation and Learning](https://papers.neurips.cc/paper_files/paper/2018/file/6616758da438b02b8d360ad83a5b3d77-Paper.pdf), propose balance-based policy evaluation and learning for observational outcomes, avoiding some variance and data-rejection problems of inverse-propensity approaches. The method is relevant to evaluating personalized read/restore policies when propensities are known or estimated.
- It still needs overlap, a valid logging policy, and no unmeasured confounding. Existing DMPM logs do not satisfy these conditions for human memory interventions. Use it as a sensitivity analysis only, never as a replacement for a randomized future ledger.

## R17 protocol changes

1. Add an abstention-cost arm and a fixed-coverage arm to the same-budget comparison. The former optimizes `expected loss + c_pause`; the latter chooses a threshold to meet a prespecified coverage. Report both because choosing a cost after seeing results can reverse the ranking.
2. Add an entropy/information-gain baseline and an IDS-inspired baseline. Both must use the same number of memory probes, payload bytes, writes, and tuning calls as the three-head gate.
3. For every person and event, log `p(read)`, estimated gain, estimated damage, confidence interval, action with and without memory, actual paired loss, and whether the memory was restored later. The estimator must not see the latent reversal time or future labels before the action.
4. Calibrate risk on a frozen pre-reversal set. At evaluation report risk-coverage, worst-person risk, CVaR, false recovery, missed recovery, recovery delay, and write pollution. Use a held-out reversal and a transient-noise condition to distinguish safe abstention from excessive conservatism.
5. For person-level claims, define an intervention protocol first. If no randomized or sequentially ignorable intervention exists, only report predictive association and leave causal/person-level benefit `BLOCKED`.

## Boundaries

The cited methods establish useful decision variables and finite-sample or asymptotic properties under their assumptions. They do not show that a dynamic memory model forms personality, that it will beat reward-Q or sliding windows, or that individual human memory interventions are identifiable from text alone. R17 should therefore keep all exploratory results `PARTIAL`, keep real-person causal memory benefit and real storage erasure `BLOCKED`, and retain an omitted-model negative control.


## lit05.md

# R17 literature review 05 — cross-person recovery and external generalisation

Status: **PARTIAL**. The sources below constrain how DMPM should test individual memory policies. None demonstrates that a dynamic memory mechanism is a human personality generator.

## Human-held-out behavioral foundation models

1. **Binz et al., A foundation model to predict and capture human cognition**. Nature (2025), DOI <https://doi.org/10.1038/s41586-025-09215-4>, preprint <https://arxiv.org/abs/2410.20268>. Psych-101 contains trial-level behavior from 160 experiments, 60,092 participants and 10,681,650 choices. Centaur is evaluated on held-out participants and six out-of-distribution paradigms. The held-out design is a useful template for DMPM, but high choice prediction does not identify autobiographical memory, persistent traits, or causal cognitive mechanisms. DMPM should report participant-held-out and task-held-out results separately, never pool them into one “personality” score.

2. **Small Foundation Models of Human Cognition and Behaviour**. <https://arxiv.org/abs/2608.05224>. This work compares fourteen model sizes and four architecture families on Psych-101, with held-out participant evaluation. It reports that smaller models can match a large baseline within the seen paradigm range, while scope remains bounded by training tasks. DMPM should include model-size and training-task controls so a dynamic memory gain is not a scale or data-overlap artifact.

## Cross-dataset longitudinal behavior generalisation

3. **GLOBEM Dataset: Multi-Year Datasets for Longitudinal Human Behavior Modeling Generalization**. NeurIPS Dataset track, <https://arxiv.org/abs/2211.02733>. The data include more than 700 person-years and 497 unique users across multiple years. The dataset is intended for leave-one-dataset-out and cross-year generalization. Access is credentialed because behavior data are sensitive. DMPM can use its split logic for person/year held-out tests, but must not assume that a passive-sensing dataset measures autobiographical memory or personality.

4. **GLOBEM: Cross-Dataset Generalization of Longitudinal Human Behavior Modeling**. IMWUT 2022/2023, DOI <https://doi.org/10.1145/3569485>, paper <https://homes.cs.washington.edu/~althoff/docs/globem_imwut.pdf>, code <https://github.com/UW-EXP/GLOBEM>. The authors reimplemented 19 algorithms across four institute-year datasets. Prior methods and domain-generalization methods showed weak cross-dataset transfer, often close to the majority baseline, although Reorder improved some settings. Individual and population differences were a major source of failure. DMPM should add leave-person, leave-year, leave-source and leave-context splits before claiming personalization benefit. A gain on one synthetic reversal cannot substitute for this external robustness test.

5. **GLOBEM dataset access**. PhysioNet record <https://physionet.org/content/globem/1.1/>. The credentialed access and feature-level release impose governance and reproducibility requirements. DMPM must record accession/version, consent scope, feature extraction code and split hash without uploading raw personal records. If access cannot be obtained, mark the external validation `BLOCKED` rather than replacing it with a synthetic proxy.

## Personality state, trait and situation

6. **Are state-trait fit and state-situation fit relevant for within-person dynamics of personality states?** PubMed record <https://pubmed.ncbi.nlm.nih.gov/39570691/>. Three intensive longitudinal samples were used (N=194, 4,244 observations; N=254, 7,667; N=374, 16,418). The reported state-trait and state-situation interactions were not consistently replicated, with several apparent effects disappearing across samples. For DMPM, any latent “personality memory weight” must be tested for within-person stability and cross-sample replication. A single person’s improved prediction after adding memory is not evidence of a persistent trait.

7. **Latent-state/trait model development and evaluation**. Example methodological paper: <https://pure.st-andrews.ac.uk/ws/portalfiles/portal/323996396/Bader_2025_EJP_Developing-evaluating_CC.pdf>. The framework treats traits as distributions of states and evaluates reliability and situation specificity using experience-sampling data. DMPM should separate stable habit parameters, context-conditioned states, and measurement noise. Report state prediction and trait stability as different endpoints, rather than forcing a single personality vector to explain both.

8. **Personalized Prediction of Behaviors and Experiences: An Idiographic Person–Situation Test**. <https://pmc.ncbi.nlm.nih.gov/articles/PMC9793429/>. The study used N=104 people and 5,971 assessments, with lagged time-series features from trait, state, situation and time. It supports person-specific forecasting but does not imply a universal trait mechanism. DMPM should use rolling prequential evaluation and compare a person-specific model with pooled, hierarchical and no-history baselines. The test split must be later in time for each person.

## Parameter and model recovery

9. **Katahira, Oba & Toyama (2024), Does the reliability of computational models truly improve with hierarchical modeling?** Psychonomic Bulletin & Review, DOI <https://doi.org/10.3758/s13423-024-02490-8>, open article <https://pmc.ncbi.nlm.nih.gov/articles/PMC11680638/>. The paper uses theory and numerical simulations for reinforcement-learning parameter reliability. Hierarchical priors can alter individual estimates and do not automatically guarantee reliable parameters. DMPM must report recovery under no-pooling, partial-pooling and complete-pooling alternatives, varying trials per person, heterogeneity and intersession variability.

10. **Evaluating Bayesian causal inference models through parameter and model recovery**. Scientific Reports (2024), <https://www.nature.com/articles/s41598-024-53071-7>. The study simulates 76 ideal observers, reports parameter correlations around r=.74 in its setup, and performs model recovery across 12 candidate models. The values are task-specific, not a general threshold. DMPM should produce its own confusion matrix, parameter rank correlation and posterior predictive checks across all candidate memory mechanisms, including an omitted mechanism. A recovered parameter does not prove the model generated real behavior.

11. **Robustness of parameter estimates across fitting choices**. Meta-analytic review of MPT models, DOI <https://doi.org/10.1037/bul0000434>, PubMed <https://pubmed.ncbi.nlm.nih.gov/38934916/>. The review synthesizes 13,956 participants from 164 datasets and finds that aggregation and statistical framework can materially change parameters. This motivates a pre-registered sensitivity grid for DMPM fitting, with fixed optimizer, priors, aggregation and reporting of decisions.

## R17 design implications

- Freeze a person-level future ledger and all split hashes before fitting. Use participant-held-out, time-held-out, task-held-out and source-held-out tests as separate estimands.
- Compare no-read, full-read, random same-budget, reward-Q, change-point-Q and dynamic read/trust/write. Equalise interaction calls, memory payload bytes/items, tuning calls, write operations and measured latency.
- For each person report incremental value, false-forgetting damage, false-recovery damage, delayed-recovery damage, write-pollution damage, coverage, worst-person loss and CVaR. Use simultaneous intervals over all policies and conditions.
- Perform parameter recovery and model recovery under no-, partial- and complete-pooling. Include an omitted mechanism and report the model-confusion matrix.
- Treat public behavioral or conversational data as evidence for memory operations and prediction only. Persistent personality, clinical claims and consciousness remain outside the evidence unless there is independent longitudinal validation, consent and causal design.

## Release boundary

R17 literature supports the next experiment design but does not close P0. Any result from synthetic ledgers or observational public corpora remains **PARTIAL**. Credentialed or private human data, real erasure, cross-language identity linkage and deployment-level claims remain **BLOCKED** until independently verified.
