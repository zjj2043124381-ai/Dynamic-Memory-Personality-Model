# Round 16 literature bundle


## lit01.md

# R16 literature review 01

## Scope

This review covers test-time learning and dynamic memory modules that can inform the context-reversal experiment. It distinguishes persistent state updates from per-sample adaptation, because a method that improves the next prediction is not automatically a mechanism for deciding whether a person-specific memory should be retained, suppressed, or restored. All mappings below are proposals for the DMPM experiment, not evidence that the proposed mechanism models human personality.

## Primary sources

### Titans: Learning to Memorize at Test Time

Primary source: https://arxiv.org/abs/2501.00663 (Behrouz, Zhong, Mirrokni, submitted 31 Dec 2024). The paper describes a neural long-term memory whose parameters continue to learn from sequence data at inference time. It combines short-term attention with long-term memory and evaluates language modeling, commonsense reasoning, genomics, time series, and needle-in-a-haystack retrieval. The abstract reports scaling beyond a 2M-token context and comparisons with Transformers and modern linear recurrent models.

The useful design idea for DMPM is a separate slow memory state with an adaptive update signal, rather than treating every token as an equally persistent record. The paper does not provide a person-level counterfactual ledger, a held-out context reversal, a false-recovery cost, or an exact deletion/rollback protocol. Its reported gains therefore cannot establish that a dynamic memory gate protects individuals after their preferences reverse. R16 should use a Titans-like update only as one factor in a 2x2 design with frozen writes, reversible suppression, and an explicit source snapshot.

### Test-Time Training with Self-Supervision for Generalization under Distribution Shifts

Primary source: https://arxiv.org/abs/1909.13231 (Sun et al., ICML 2020). The method turns an unlabeled test sample into a self-supervised task, updates parameters before the main prediction, and extends to an online stream. The paper evaluates image-classification robustness under distribution shifts. It is a model-adaptation protocol, not a memory-retrieval protocol.

For DMPM this motivates measuring adaptation latency and update cost separately from prediction loss. The self-supervised signal can be wrong when the shift is semantic or abrupt. R16 should include an update-disabled control and a delayed-feedback condition. A gate must not inspect the latent reversal time or future outcomes when deciding whether to update.

### TTT++: When Does Self-Supervised Test-Time Training Fail or Thrive?

Primary source: https://proceedings.neurips.cc/paper/2021/hash/b618c3210e934362ac261db280128c22-Abstract.html and PDF https://proceedings.neurips.cc/paper_files/paper/2021/file/b618c3210e934362ac261db280128c22-Paper.pdf. Liu et al. show that test-time training can deteriorate performance under severe distribution shifts. Their remedy uses an offline feature summary, online moment matching, a batch queue, and more informative contrastive self-supervision. The paper explicitly frames extra stored information as useful for stabilizing adaptation.

The direct R16 lesson is to add a source anchor and a bounded queue, but to score the queue as a paid memory payload. The experiment must report whether the anchor reduces false recovery and whether the queue merely increases reads. It should include a reversal whose low-level statistics stay similar while the action preference changes, because feature alignment can appear successful while the person-level decision is wrong.

### Continual Test-Time Domain Adaptation (CoTTA)

Primary source: https://arxiv.org/abs/2203.13591 and CVPR paper https://openaccess.thecvf.com/content/CVPR2022/papers/Wang_Continual_Test-Time_Domain_Adaptation_CVPR_2022_paper.pdf. Wang et al. study non-stationary target domains without source data. CoTTA combines weight-averaged and augmentation-averaged predictions to reduce pseudo-label error accumulation and stochastically restores a small fraction of neurons to source weights to reduce catastrophic forgetting. It reports experiments on four classification tasks and one segmentation task.

This is a strong architectural control for DMPM. Implement `source_restore` with the same update budget as dynamic suppression and compare it with memory-level restoration. The restoration probability must be frozen before evaluation. Report time-to-recovery, false-positive restoration, and post-reversal harm. CoTTA does not show that restoration is beneficial for persistent individual traits, so a positive result would still be limited to the tested task.

### Learning to (Learn at Test Time): RNNs with Expressive Hidden States

Primary source: https://arxiv.org/abs/2407.04620. Sun et al. make the hidden state itself a learned model and update it by a self-supervised learning step. They evaluate TTT-Linear and TTT-MLP at 125M to 1.3B parameter scale against a Transformer and Mamba. The reported long-context behavior improves as more tokens are seen, while the paper notes memory-I/O challenges for TTT-MLP.

For DMPM this suggests separating the fast event state from the slow person profile and measuring memory I/O explicitly. A state update that keeps improving perplexity may still harm a person-level choice after a reversal. R16 should therefore use the same future ledger for all policies and charge the hidden-state update, read, and write operations in one accounting unit.

### Titans Revisited: A Lightweight Reimplementation and Critical Analysis

Primary source: https://arxiv.org/abs/2510.09551. The reimplementation uses a 30%/10%/60% CC-News train/validation/test split, freezes the Transformer backbone, and updates only neural-memory weights through associative loss. The reported accuracy and F1 remain stable only to about the fourth decimal place for 50 epochs and then deteriorate. This is a useful warning that a test-time memory can over-adapt even when the backbone is frozen.

The DMPM analogue is a long stable segment followed by a reversal and a transient-noise segment. R16 should include long-run drift, not just a short reversal window, and should publish the full trajectory of memory weight, decision loss, false recovery, and missed recovery. A stable aggregate score alone is insufficient.

## R16 protocol changes derived from the literature

1. **Three update arms.** Compare no-update, memory-only update, and source-anchored reversible update. Keep the backbone and person ledger fixed across arms.
2. **Pre-registered reversal filtration.** The gate observes cues, past actions, and paid feedback only. It cannot access the latent reversal time, future outcomes, or the test condition label.
3. **Measured cost.** Record read payload bytes, update steps, queue size, source-anchor reads, and writes. Equal read slots are insufficient when payload size differs.
4. **Recovery safety.** Report false recovery, missed recovery, delay to first correct recovery, recovery duration, and worst-person/CVaR loss. Do not call a policy safe if it avoids all recovery opportunities.
5. **Long-horizon stress.** Use stable, abrupt reversal, transient noise, and reversal-plus-noise. Evaluate at early, middle, and late horizons to detect slow over-adaptation.
6. **Independent replay.** Freeze seeds and a person-level future ledger before fitting any value gate. Re-run from a second implementation or compare a canonical event hash.

## Evidence status

These papers support architectural hypotheses about test-time updating, source anchoring, and memory I/O. They do not validate a human personality mechanism, a consciousness claim, or a universal advantage over Q-learning and sliding windows. The R16 literature component is therefore `PARTIAL`; deployment and human-person claims remain `BLOCKED`.


## lit02.md

# R16 Literature 02 — selective forgetting, unlearning, pollution, and recovery

状态：`PARTIAL`。本记录只总结可核验的原始论文和其对 DMPM 的可检验映射，不把机器遗忘等同于人格遗忘。

## 1. Bourtoule et al., Machine Unlearning / SISA

原文：[arXiv:1912.03817](https://arxiv.org/abs/1912.03817), published IEEE S&P 2021. SISA partitions training data into shards and slices so a deletion request retrains only affected portions. The paper reports 4.63x and 2.45x faster unlearning on Purchase and SVHN, and 1.36x speed-up for an ImageNet transfer-learning setting, with a small accuracy degradation. These are classification and retraining-time results, not a test-time memory-retrieval study.

**DMPM mapping.** Treat a memory item as a versioned shard or slice. A deletion action should reduce future retrieval and write influence while retaining a provenance record. The experiment must compare full retraining, SISA-like partitioning, lazy suppression, and permanent deletion under identical prediction, write, and storage budgets. Report residual influence on retain events and a membership/privacy probe. SISA does not show that deletion improves behavioral prediction or personality simulation.

## 2. Graves, Nagisetty & Ganesh, Amnesiac Machine Learning

原文：[arXiv:2010.10981](https://arxiv.org/abs/2010.10981). The paper frames deletion as a privacy problem because removing a raw record is insufficient when a model has memorized it. It proposes unlearning and amnesiac unlearning and evaluates efficacy and resistance to model-inversion and membership-inference style attacks.

**DMPM mapping.** A “forgotten” event needs at least two tests. First, target influence should approach a retrained-without-target reference. Second, unrelated retain behavior must not degrade beyond a prespecified bound. Add a derived-memory scan, because deleting the source text while retaining a summary, cache, embedding, or parameter update can leave the information active. This supports the project’s provenance/version/retraction ledger, but it does not identify when a memory should be forgotten for prediction.

## 3. Zou et al., Certified Machine Unlearning Under High Dimensional Regime

原文：[JMLR 26, 25-1751](https://jmlr.org/papers/v26/25-1751.html). The method uses theory-guided Newton updates followed by scaled Laplace noise. The paper stresses that high-dimensional regimes require more than one Newton step and more steps as the deletion set scales with data size. Numerical experiments support the theoretical claims.

**DMPM mapping.** “Permanent delete” must not be represented as a single boolean. The ledger should record deletion set size, update depth, noise/random seed, and residual influence confidence interval. A three-head estimator can predict the cost of deletion and the expected retain loss, but the certified removal condition is an external acceptance test. Keep `BLOCKED` until an independent implementation can reproduce the reference distribution and hash the post-delete state.

## 4. Cadet et al., Deep Unlearn

原文：[arXiv:2410.01276](https://arxiv.org/abs/2410.01276), accepted EuroS&P 2025. The benchmark evaluates 18 unlearning methods over several image models and datasets, with 10 initializations per evaluation and over 100,000 model runs. It uses accuracy, runtime, population membership-inference attacks and per-sample U-LiRA. The authors report that MSG and CT can perform well with appropriate hyperparameters and warn that weak baselines such as gradient ascent or random relabeling are inadequate compared with stronger NG+ tuning.

**DMPM mapping.** The dynamic-memory claim needs a baseline grid with tuned reward-Q, change-point-Q, action/context windows, full read, no read, random same-budget read, and a retrain/delete reference. One fixed baseline or one seed is insufficient. For each person, record loss, read/write cost, false recovery, missed recovery and a privacy/residual-influence score. The project’s current synthetic baselines are useful diagnostics but do not meet this external benchmark standard.

## 5. Kim, Cha & Kim, Are We Truly Forgetting?

原文：[arXiv:2503.06991](https://arxiv.org/abs/2503.06991), v3 January 2026. The paper argues that logit-only unlearning metrics can create false confidence. It evaluates representation-level similarity at larger scale and adds semantically similar downstream classes. Some methods either damage representations or mainly modify the classifier while remaining close to the original representation.

**DMPM mapping.** For a memory item, prediction loss alone cannot certify forgetting. Add three probes to the ledger: output behavior, representation or embedding similarity on target and retain events, and an attack or retrieval probe for the deleted item. A memory can be denied prediction access while still influencing a derived representation. The project’s selective-forgetting experiment should therefore report both behavior and residual-memory probes.

## 6. Bonnet et al., Bayesian continual learning and forgetting in neural networks

原文：[Nature Communications, 2025](https://www.nature.com/articles/s41467-025-64601-w). The study presents a Bayesian continual-learning method (MESU) aimed at avoiding both catastrophic forgetting and catastrophic remembering. It evaluates domain-incremental animal classification, Permuted MNIST and incremental CIFAR-100. The reported advantage is strongest when task boundaries are not given and uncertainty estimates remain useful. This is task learning, not a human personality experiment.

**DMPM mapping.** The trust head should predict uncertainty and the write head should distinguish useful plasticity from “catastrophic remembering” of stale rules. Include stable, reversal and transient-noise streams with hidden boundaries. Evaluate old-task retention, new-task acquisition, calibration and worst-person loss. Do not use the latent task identity or reversal time as a feature.

## 7. Perkonigg et al., Dynamic memory to alleviate catastrophic forgetting in continual learning with medical imaging

原文：[Nature Communications 12, 5678 (2021)](https://www.nature.com/articles/s41467-021-25858-z). The method detects pseudo-domains and uses a dynamic memory/rehearsal subset to adapt to emerging scanner or protocol variation. It reports consistent benefits on cardiac MRI segmentation and lung-nodule detection compared with naive continual learning and performance close to a static all-domain model.

**DMPM mapping.** The result motivates a memory bank stratified by inferred context, but pseudo-domain detection can itself be wrong. The R16 reversal experiment should compare context-stratified memory, no context, and an oracle context only as a diagnostic upper bound. Measure false context changes and delayed recovery. A context cluster is not evidence of a stable personality trait.

## 8. Critical protocol lesson

SISA and Amnesiac ML evaluate deletion efficiency and privacy. Deep Unlearn and the critical re-examination evaluate whether output-only metrics miss residual representation. Bayesian continual learning and dynamic-memory rehearsal evaluate retention/plasticity under task streams. None proves that an adaptive memory policy predicts a person’s persistent personality, and none supplies a human causal intervention for the proposed mechanism.

**R16 experiment contract.** Freeze one person-level future ledger before fitting the estimator. Compare full-read, no-read, random same-budget, reward-Q, change-point-Q, action/context windows, and a three-head gate. Equalise measured payload scan, read, write and tuning budgets. Include stable, abrupt reversal, gradual reversal and transient noise. Label the incremental value of contact, read, trust, write, forget and recover separately. Penalise false recovery, missed recovery, delayed recovery, write pollution and service failure. Report paired per-person effects, worst-person/CVaR, simultaneous confidence bounds, representation/residual probes, and independent replay hashes. Until this contract is run on an external held-out source and a second implementation, status remains `PARTIAL` and release gate `BLOCKED`.


## lit03.md

# R16 文献审查 3/5：非平稳强化学习、变点检测与公平预算

状态：`PARTIAL`，发布门：`BLOCKED`。本文件只整理公开论文的方法与限制，不能替代 R16 的实证结果。

## 1. Bayesian Online Changepoint Detection

Adams 与 MacKay 的原始论文 [Bayesian Online Changepoint Detection](https://arxiv.org/abs/0710.3742) 将最近变点后的 run length 作为在线后验状态。论文给出基于 hazard 的消息传递递推，并在三个真实数据集上展示模块化实现。它的关键优势是每一步只用到当前及过去观测，变点时间不是提前提供给模型。对本项目的约束是，R16 必须保存每一步的 run-length 后验、hazard、阈值和检测时刻，不能只记录最终是否发现反转。应报告检测延迟、漏检、误报，以及反转前后的预测损失和恢复损失。

限制是检测后验依赖观测模型、hazard 和先验。若把隐藏的真实反转时刻直接传给门控器，会产生未来信息泄漏。若以固定阈值把后验转成暂停或恢复，也必须在训练留出集冻结阈值。原方法的精确 run-length 表在长流上需要截断或预算控制，不能假定计算成本为零。

## 2. 变点检测驱动的非平稳强化学习

Alami、Mahfoud 与 Moulines 的 [Restarted Bayesian Online Change-point Detection for Non-Stationary Markov Decision Processes](https://arxiv.org/abs/2304.00232) 将 R-BOCPD 接到 UCRL2。论文研究分段平稳 MDP，明确讨论 false-alarm rate 与 detection delay，并给出依赖变点数量、时域和前后分布 KL 间隔的 regret 界。实验比较了滑动窗口、周期性重启和变点重启，说明变点探测不是额外标签，而是影响重启时机和累计 regret 的组件。

映射到 R16，强基线应至少包括 reward-Q、change-point reset、滑动窗口和动态记忆门。所有方法要共享状态、动作、奖励、训练预算和未来账本。门控器只能看到前缀观测。必须按人报告累计 regret、反转后的恢复延迟、误重启次数和最差个体损失。论文的分段平稳假设不覆盖连续漂移与暂态噪声，因此 R16 需要增加 stable、abrupt reversal、gradual drift、transient noise 四种条件。

## 3. 滑动窗口基线

Gajane、Ortner 与 Auer 的 [A Sliding-Window Algorithm for Markov Decision Processes with Arbitrarily Changing Rewards and Transitions](https://arxiv.org/abs/1805.10066) 针对奖励和转移都可变化的 MDP 提出 SW-UCRL，并分析窗口大小对非平稳 regret 的影响。论文给出面向非平稳最优策略的 regret 与次优步数界，并提供实验曲线。窗口大小既是统计偏差与适应速度的权衡，也是一种隐含的遗忘机制。

对本项目的直接启示是，不能拿一个未调参的滑动窗口与调参充分的动态记忆比较。应在同一训练预算和同一留出机制下，在训练人群上选择窗口，在未见人群与冻结的反转时点上测试。动态记忆若只减少读取次数而不等价计算 payload、写入和调参成本，不能声称胜过窗口基线。每个策略都要记录有效历史条数、实际读取字节或条目数和决策调用数。

## 4. 固定在线计算预算的变点检测

Wang、Lin、Mishra 与 Sriharsha 的 [Online Changepoint Detection on a Budget](https://arxiv.org/abs/2201.03710) 要求在线检测器的存储和每点最坏计算不随历史长度增长，并同时处理单变量和多变量数据。其贡献不只在检测精度，也在固定资源约束和在线超参数自动调节。该论文提醒我们，预算比较应包含存储、检测、读取和更新，而不是只匹配交互次数。

R16 可以加入两种预算合同。第一种固定每人每步的检测与估值调用数，第二种固定总 payload 与存储上限，并把延迟、误报和预测损失一起报告。对于任何超过预算的候选，记录 `BLOCKED`，不得静默截断后继续比较。自动调参必须只使用训练阶段，不能读取测试反转后的损失。

## 5. 神经网络中的顺序变点检测

Titsias、Sygnowski 与 Chen 的 [Sequential Changepoint Detection in Neural Networks with Checkpoints](https://arxiv.org/abs/2010.03053) 用旧参数 checkpoint 对未来未见数据打分，再用广义似然比顺序检验检测变化，并讨论 Type-I 错误控制。论文在持续学习任务中比较了 Bayesian online changepoint detection 和其它基线。它把“模型预测变差”与“真实环境发生变点”分开，适合检验动态记忆门是否只是对噪声反应。

对 R16 的设计建议是保存 checkpoint 的时间、预测得分序列、检验窗口和预设错误率。将反转后连续的预测恶化作为可观测证据，而不是直接使用生成器的变点标记。实验要同时报告检测延迟和反转前误报，避免把更频繁暂停造成的低风险误读为更优。

## 6. 预算与实验设计

Valentin 等人的 [Designing Optimal Behavioral Experiments Using Machine Learning](https://arxiv.org/abs/2305.07721) 以可模拟的行为模型做 Bayesian optimal experimental design，并强调设计变量、模型参数和生成机制必须显式定义。论文同时提供模型检查、参数检验和真实实验验证，提醒最优设计是目标依赖的，模型错设会扭曲选择。

因此 R16 首轮应先冻结一组能区分动态记忆、reward-Q、change-point-Q 和窗口模型的反转时序，而不是先看结果再选择反转间隔。设计集与评估集必须分离，评估集包含未参与挑选的反转比例、噪声强度和人物。若模型恢复失败或多个模型产生相同轨迹，应把机制结论标为 `BLOCKED`。

## 7. 对 R16 的可执行协议

1. 生成同一批逐人未来账本，写入 seed、运行时、预算、版本和哈希，策略不能读取潜在状态。
2. 训练集用于选择 hazard、窗口、恢复阈值和估值校准。测试集冻结全部超参数，含稳定、反转、渐变和暂态噪声。
3. 比较 full-read、no-read、random same-budget、reward-Q、change-point-Q、action-window、context-window 和动态三头门控。
4. 逐人记录 missed-use、false-recovery、delayed-recovery、write-pollution、coverage、服务失败和实际读取成本。
5. 主指标为含成本的逐人净损失，辅以最差个体、CVaR、误报/漏报、首次正确恢复延迟和 simultaneous confidence bound。
6. 先做模型恢复与参数恢复，再解释动态权重是否代表人格或记忆机制。若成本等价、未来隔离、独立复放或外部验证任一缺失，保持 `PARTIAL/BLOCKED`。

## 参考来源

- https://arxiv.org/abs/0710.3742
- https://arxiv.org/abs/2304.00232
- https://arxiv.org/abs/1805.10066
- https://arxiv.org/abs/2201.03710
- https://arxiv.org/abs/2010.03053
- https://arxiv.org/abs/2305.07721
- https://elifesciences.org/articles/49547


## lit04.md

# R16 literature review 4/5

## Scope

This review supplies methods for an estimator that decides whether to read, temporarily stop reading, or restore a memory. The relevant target is an incremental value, not a generic confidence score. For an event context `x`, memory state `m`, action `a`, and measured read cost `c`, define a pre-decision quantity

`V_read(x,m) = E[min_a L(a,Y) | x] - E[min_a L(a,Y) | x,m] - c`.

The first expectation is the best decision without reading. The second is the best decision after the memory is read. A separate write value must include future pollution and future learning loss. The expectation must be estimated without using the latent reversal time or future outcomes used for scoring.

## Primary sources and direct implications

### Expected value of information

- [Value of information for decisions](https://www.sciencedirect.com/science/article/pii/0022249669900157) formalizes the idea that information has a fair price determined by payoff, diagnosticity, priors, and acquisition cost. A test is worthwhile only when expected risk reduction exceeds its cost. This is the correct sign convention for the project’s `incremental value` label. It also gives a clean negative control: if a read cannot change the optimal action under either possible state, its value is zero before cost.
- The framework depends on a specified utility/loss function and a probability model. It does not identify the loss of an unobserved human counterfactual. For DMPM, false recovery, missed recovery, write pollution, and reduced learning must be explicit components of `L`, with costs frozen before scoring.

### Information-directed sampling and learning targets

- Russo and Van Roy, [Learning to Optimize via Information-Directed Sampling](https://proceedings.neurips.cc/paper_files/paper/2014/hash/90720a2fcc41f9332e6a1558da327089-Abstract.html), choose actions by balancing squared expected regret against mutual information about the optimal action. The paper provides regret bounds in bandit models and simulations against UCB, Thompson sampling, and knowledge-gradient baselines.
- Arumugam and Van Roy, [The Value of Information When Deciding What to Learn](https://arxiv.org/abs/2110.13973), combines rate-distortion learning targets with information-directed sampling. It makes the trade-off between information needed and performance shortfall explicit, rather than assuming the designer knows the right target.
- Both papers assume an online decision model with partial feedback and do not model a memory item that can become false, contaminate later writes, or become valid again. They are useful strong baselines for an information-gain head, but a DMPM gate must add stale-memory and write-pollution terms. The comparison must use equal decision, read, tuning, and payload-scan budgets.

### Normative memory prioritization

- Mattar and Daw, [Prioritized memory access explains planning and hippocampal replay](https://www.nature.com/articles/s41593-018-0232-z), propose ordering memory access by the expected utility gain from computation. Their simulations of spatial navigation prioritize memories that can improve imminent choices or propagate newly useful information to predecessor states. The work gives a principled feature for `read value`: estimated action improvement multiplied by the probability that the memory is relevant.
- The model is a normative navigation account with simulated replay, not a test of a personalized language model or a proof that a memory should be deleted. It does not include a false-memory write channel. In the next experiment, use its priority score as an input-only baseline and test whether a learned gate adds value after equalizing the number and payload size of reads.

### Individual differences in information preference

- [Intrinsic Valuation of Information in Decision Making under Uncertainty](https://doi.org/10.1371/journal.pcbi.1005020) compared an expected-value-of-information model with an uncertainty-penalty model in a Markov decision task. The reported analysis used 4,405 choices from 40 participants. A participant-specific uncertainty-penalty parameter improved fit over the instrumental EVI model, with a likelihood-ratio statistic reported as `chi^2(40)=1338.34, p<.001`; the parameter correlated with information-seeking choices (`rho=.95`).
- The result supports a separate person-specific information preference or uncertainty-cost head. It assumes the penalty is a stable trait within the task and does not establish that the trait is a persistent personality mechanism. DMPM should estimate it on training blocks, freeze it, and test both held-out people and within-person context reversals. An adaptive gate that changes this parameter after every surprising event risks confounding preference change with environmental drift.

### Selective prediction and abstention

- Geifman and El-Yaniv, [Selective Classification for Deep Neural Networks](https://papers.neurips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html), calibrate a reject option to target a desired risk with high probability. Their reported ImageNet example reaches a 2% top-5 error guarantee at about 60% coverage. This is a direct analogue of pausing memory reads: it provides a risk-coverage curve, so a gate cannot claim safety by abstaining on almost every case.
- Gangrade, Kag, and Saligrama, [Selective Classification via One-Sided Prediction](https://proceedings.mlr.press/v130/gangrade21a/gangrade21a.pdf), formulate class-wise one-sided risks and show near-optimal coverage in a low-error regime, with experiments on CIFAR-10, SVHN, and Cats-vs-Dogs. Their reject decision is static for a test input and does not represent a memory whose validity changes after feedback.
- Geifman and El-Yaniv, [SelectiveNet](https://proceedings.mlr.press/v97/geifman19a/geifman19a.pdf), use an integrated prediction and selection architecture and report improved risk-coverage trade-offs on several datasets. The three-head layout is a useful engineering analogy for read, trust, and write heads. It does not establish that three heads are sufficient for delayed recovery or memory pollution.

### Distribution-free risk control

- Angelopoulos, Bates, Fisch, Lei, and Schuster, [Conformal Risk Control](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html), extends split conformal prediction to monotone losses and discusses distribution-shift, quantile, multiple, and adversarial risk-control variants. It provides finite-sample expected-loss control up to an order `1/n` term under its calibration assumptions.
- The exchangeability assumption is fragile under a context reversal and under adaptive retrieval. DMPM should use a frozen calibration set from pre-reversal histories, report calibration and reversal segments separately, and treat simultaneous per-person/worst-person guarantees as a separate task. A conformal bound cannot turn an unobserved future counterfactual into evidence.

### Personalized decisions and identifiability

- [Personalized decision making – A conceptual introduction](https://doi.org/10.1515/jci-2022-0050) distinguishes individual treatment effects from conditional average treatment effects. It notes that an individual counterfactual response is generally non-identifiable, while bounds may be obtained by combining experimental and observational data under assumptions.
- This is directly relevant to “does the personalized memory help this person?” A person-level improvement label requires paired counterfactual futures or a valid randomized intervention. A held-out negotiation transcript can test prediction and leakage, but cannot identify the effect of writing or restoring a memory on that same person.

### Adaptive design for model discrimination

- Cavagnaro, Pitt, and Myung, [Adaptive Design Optimization in Experiments with People](https://papers.neurips.cc/paper_files/paper/2009/file/6cd67d9b6f0150c77bda2eda01ae484c-Paper.pdf), uses mutual information between candidate models and observations to choose informative delays in a memory experiment. The paper explicitly makes the design depend on the candidate model set.
- This supports a two-stage protocol. First choose intervals using an independent design set. Then freeze the interval grid and evaluate all models on a fresh parameter/seed set. Report indistinguishable intervals and omitted-model misclassification. It prevents the gate from selecting the same reversals on which it is later judged.

## Experimental translation for R16

1. Add two value labels for each eligible read. `gain_if_read` is the paired loss reduction relative to no-read. `damage_if_read` is the paired increase after a false restoration. Add a third label for missed recovery when a useful memory was withheld.
2. Train the read head only on pre-decision features. Train trust on source reliability, age, agreement, and post-read consistency. Train write on future pollution and learning-retention loss. Keep the three labels separate during calibration.
3. Compare six arms under one person-level future ledger: no-read, full-read, random same-budget, reward-Q, change-point-Q, and the three-head gate. Measure decisions, read slots, payload bytes, tuning calls, and writes. Equal read-slot counts alone are insufficient.
4. Use stable, abrupt reversal, transient noise, and delayed-feedback conditions. Freeze a design set before selecting reversal intervals. Hold out people and seeds, and include a negative-control memory that cannot change the optimal action.
5. Report mean paired net value, proportion helped/harmed, worst-person and CVaR, coverage, false recovery, missed recovery, recovery delay, and a finite-sample risk bound. Keep `PARTIAL` when only synthetic futures are available and `BLOCKED` for real-person counterfactual, real erase, or cross-language implementation evidence.

## Limits

The sources above justify the decision variables and evaluation protocol. They do not prove that dynamic memory forms human personality, that a value network will beat Q-learning or windows, or that a selected memory corresponds to a neural substrate. Any such claim remains outside the evidence until independent person-level data, randomized interventions, and an equal-cost external replication are available.


## lit05.md

# R16 literature review 05 — recovery, generalisation, personality, and human-held-out memory

Status: **PARTIAL**. These sources motivate design and evaluation. They do not establish that a dynamic-memory model recreates a human personality or consciousness.

## Parameter and model recovery

1. **Wilson & Collins (2019), Ten simple rules for the computational modeling of behavioral data**, eLife. Primary article and DOI: <https://elifesciences.org/articles/49547>. The paper separates parameter recovery from model recovery and warns that fitting a winning model backward does not prove it generated the data. Recovery depends on the parameter distribution, trial count, fitting procedure, and candidate model set. For DMPM, simulate each candidate memory policy with the same person-level future, fit every candidate to every generated trajectory, and report the confusion matrix, parameter rank correlation, and false mechanism-selection rate. A single loss improvement is insufficient.

2. **Heathcote, Brown & Wagenmakers, Good practices in cognitive modeling**. Primary tutorial PDF: <https://www.ejwagenmakers.com/inpress/HeathcoteModelingIntro.pdf>. Parameter-recovery simulations need the same estimator and design used for real data. Vary participant count and observations per person to identify where effects become recoverable. DMPM should vary ledger length, reversal timing, noise, and missing feedback before interpreting read/trust/write heads.

3. **Troubleshooting Bayesian cognitive models**. Open-access tutorial: <https://pmc.ncbi.nlm.nih.gov/articles/PMC10522800/>. Recovery may fail after changing hierarchy, grouping, computation, or priors even when the base model recovered well. The DMPM protocol should preserve the exact runtime, optimizer, priors, and parameterization in its ledger. A failure to recover a gate parameter is a BLOCKED mechanistic claim, not evidence that the gate is absent.

4. **Evidence-accumulation modeling planning guide**. <https://journals.sagepub.com/doi/10.1177/25152459251336127>. It recommends parameter recovery, model recovery, cross-fitting, and generalisation tests to check whether an experimental design can identify the intended effect. DMPM must include a held-out generator and an omitted-memory-mechanism control so a flexible gate cannot win only because it resembles the data-generating model.

## Cross-task and cross-person generalisation

5. **Beck et al. (2023), Personalized prediction of behaviors and experiences**, Person–Situation Test. Open article: <https://pmc.ncbi.nlm.nih.gov/articles/PMC9793429/>. The study used intensive longitudinal data from N=104 people with 5,971 assessments and compared person-specific prediction from personality, affective state, situation and time features. Feature importance varied substantially across people. For DMPM, train and tune on past blocks of each person, then evaluate future blocks under a strict time split and a completely unseen-person split. Report both average and worst-person loss, since population averages can hide people harmed by personalization. This observational design predicts behavior and does not prove a stable latent personality mechanism.

6. **Binz et al., large-scale behavioral model / Psych-101 (Nature, 2025)**. DOI landing page: <https://doi.org/10.1038/s41586-025-09215-4>. The work trains a behavioral model on many psychology experiments and evaluates held-out choices. It supports cross-task behavior prediction as a useful benchmark, while leaving the interpretation of latent states distinct from a person’s autobiographical memory or personality. DMPM should use task-held-out and person-held-out evaluations rather than treating a low choice loss as personality identification.

## Long-term conversational-memory benchmarks

7. **LongMemEval (2024/ICLR 2025), Benchmarking Chat Assistants on Long-Term Interactive Memory**. Paper: <https://arxiv.org/abs/2410.10813>, code/data: <https://github.com/xiaowu0162/LongMemEval>. It defines five abilities: information extraction, multi-session reasoning, temporal reasoning, knowledge updates and abstention, with 500 curated questions embedded in multi-session histories. Reported systems show substantial degradation over sustained interactions. DMPM can map these to read, compare, trust, write, forget and recover decisions, but the benchmark evaluates answer behavior, not enduring human traits. Add explicit false-recovery and stale-memory cost labels rather than only recall accuracy.

8. **LoCoMo (ACL 2024), Evaluating Very Long-Term Conversational Memory of LLM Agents**. Paper: <https://arxiv.org/abs/2402.17753>, ACL version: <https://aclanthology.org/2024.acl-long.747/>. Conversations span roughly 300–600 turns, about 9K–16K tokens, and up to 32–35 sessions. Tasks include question answering, event summarization and multimodal dialogue generation. Long-context or retrieval systems improve results but remain below human performance. The dataset is synthetic/constructed conversation and not an intervention study. DMPM should preserve session-time order, test temporal reversals and report whether a recovered memory remains correct after a contradictory session.

9. **LongMemEval-V2**. <https://xiaowu0162.github.io/longmemeval-v2/> and <https://arxiv.org/abs/2605.12493>. The benchmark targets agents acquiring experience in customized environments, with both accuracy and query latency. It includes multimodal web-agent trajectories and dynamic workflows. This suggests a two-budget evaluation for DMPM: predictive loss and evidence-access latency/cost. It cannot validate autobiographical identity or clinical memory.

10. **BenchPreS**, context-aware personalized preference selectivity. <https://arxiv.org/abs/2603.16557>. The benchmark finds that stronger preference adherence can increase over-application, where a preference is applied outside its valid context. This is directly relevant to context reversal. The DMPM gate should be scored on correct application, abstention, and harmful over-application, with the same retrieval/read budget for all baselines. Preference selectivity is not equivalent to personality simulation.

## Design consequences for R16

- Freeze the future ledger before fitting any policy. Fit on an early block, choose hyperparameters only on a separate validation block, and report a new reversal/noise/stable block untouched by tuning.
- Use six matched arms: no-read, full-read, random same-budget, reward-Q, change-point-Q, and three-head dynamic read/trust/write. Equalise interaction calls, memory payload bytes or item count, tuning calls, writes and wall-time accounting. If payload cost is not equal, mark the comparison `BLOCKED`.
- For each person, record incremental value `V_read`, false-forgetting damage, false-recovery damage, delayed-recovery damage and write-pollution damage. Report paired mean, median, worst-person, CVaR and simultaneous confidence intervals.
- Run parameter and model recovery over the same candidate set plus an omitted mechanism. A recovered dynamic gate with poor model confusion is not evidence for the mechanism.
- Keep public conversation benchmarks separate from first-person datasets. LoCoMo, LongMemEval and CaSiNo can test memory operations and leakage control. They cannot by themselves identify a persistent human personality or justify clinical claims.

## Release boundary

R16 literature supports experiment design only. No source supplies a causal proof that dynamic memory weights form personality. Any result using synthetic ledgers or observational conversation remains **PARTIAL**. Real-person raw data, clinical PTSD data, identity linkage, and deployment-level erasure remain **BLOCKED** until consent, provenance, privacy, and independent replication are documented.
