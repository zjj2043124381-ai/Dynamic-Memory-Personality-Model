# Round 12 literature


## lit01.md

# R12 文献核验：NOTE

- **原始论文**：Taesik Gong 等，*NOTE: Robust Continual Test-time Adaptation Against Temporal Correlation*（NeurIPS 2022）。
- **可访问来源**：[arXiv:2208.05117](https://arxiv.org/abs/2208.05117)、[NeurIPS PDF](https://proceedings.neurips.cc/paper_files/paper/2022/file/ae6c7dbd9429b3a75c41b5fb47e57c9e-Paper-Conference.pdf) 和 [官方代码](https://github.com/TaesikGong/NOTE)。摘要及正文确认 IABN 逐实例处理归一化，PBRS 用预测平衡蓄水池从非独立同分布流中近似均衡样本。
- **关键方法**：IABN 减少批次时间相关性对归一化的影响。PBRS 按预测类别和时间均衡保存样本，再用近似独立同分布的记忆池更新模型。
- **适用边界**：PBRS 依赖模型预测类别，预测偏差会污染采样。IABN 和蓄水池设计针对视觉归一化，不能直接处理自然语言中的语义冲突与事实更新。
- **DMPM 实验映射**：把真实对话的时间顺序作为非独立流，按记忆范围、有效期和冲突类型做分层蓄水池。对比顺序流、随机打乱流和均衡抽样流，报告近期话题偏斜是否导致旧偏好误用。
- **边界提醒**：均衡抽样能控制时间相关性，不能证明记忆内容本身正确。所有抽样策略都要保留原始顺序日志用于复核。
- **联网核验时间**：2026-12-31 UTC。


## lit02.md

# R12 文献核验

## 原始论文
[Wu et al., LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory, 2024](https://arxiv.org/abs/2410.10813)  
LongMemEval 针对聊天助手的长期交互记忆，覆盖信息抽取、跨会话推理、时间推理、知识更新和拒答。

## 样本和指标
- 500 个人工精心构造的问题，嵌入可扩展的用户助手历史。
- 论文报告商业助手和长上下文模型在持续交互中出现约 30% 的记忆准确率下降。
- 指标包括按五种能力分组的回答准确率、记忆召回和下游问答，并比较索引、检索、阅读三个阶段的四类设计选择。

## 同预算限制
固定历史生成顺序、500 个问题、同一题的证据会话和时间戳。统一上下文 token 上限、检索 top-k、摘要调用次数、读取模型和 judge。不得把 oracle 证据会话提供给某一策略而不给其他策略。开发组和测试组按题族、关系组和时间切分。

## DMPM 映射
这是与 DMPM 最直接的外部基准。知识更新题可映射从旧偏好到新偏好的替换，时间推理题可映射临时例外，abstention 可映射未知或撤回后的拒答。建议额外加“撤回后不复述”和“无关任务不调用”两个指标。

## 证据边界
论文主要是 2024 年聊天助手设定，30% 是作者报告的总体现象，不是每个模型都相同。需要按模型、能力和历史长度分层报告。


## lit03.md

# R12 文献核验｜CUSUM-UCB 与 PHT-UCB

**原始研究**
- Liu, Lee, Shroff, 2018, *A Change-Detection Based Framework for Piecewise-Stationary Multi-Armed Bandit Problem*。
- AAAI 论文：[PDF](https://ojs.aaai.org/index.php/AAAI/article/download/11746/11605)，预印本：[arXiv 1711.03539](https://arxiv.org/abs/1711.03539)。

**方法与适用边界**
- CD-UCB 在每个 arm 上并行运行检测器，报警后重置 UCB 统计。CUSUM-UCB 使用带容差 ε 的双侧随机游走，PHT-UCB 用 Page–Hinkley 变体。
- CUSUM 统计超过阈值 `h` 报警。主动探索比例 α 让每个 arm 获得足够样本，避免只检测当前最优 arm。

**检测延迟与误报限制**
- 在 Bernoulli、最小均值跳跃和 pre-change 估计误差小于 ε 的假设下，论文给出 CUSUM 的条件界。典型形式为 `E[D] ≤ (h+1)/( |u_1-u_hat_0|−ε )`，`E[F] ≤ 2T / exp(r(θ_0) h)`，其中 `r(θ_0)` 来自 pre-change 随机游走的矩母函数根。
- `h` 越大误报越少但延迟越大。α 过大将探索成本推高，过小会使 detector 采样不足，甚至导致线性 regret。公式不应脱离其最小跳跃和独立 Bernoulli 假设直接用于一般 MDP。

**落地建议**
- 对 Q-learning 的每个 `(s,a)` 维护 TD residual 或 reward stream 的双侧 CUSUM，报警时只清空该条目的计数和 Q。
- 强制探索比例要在预算中单独记录。若状态转移也变，优先检测 `(s,a,s')` 计数而不是只检测 reward。
- 用无变点轨迹估计 `E[F]`，用已知 jump 轨迹估计 `E[D]`，并扫描 `h` 与 α 的 trade-off。

- 联网核验时间为 2026-12-31 UTC。




## lit04.md

# round15/r12 lit04 文献组4

核验轮次为 R12，联网核验日期为 2027-01-01 UTC。原始页面 [Sufficient Context](https://research.google/pubs/sufficient-context-a-new-lens-on-retrieval-augmented-generation-systems-2/) 已打开并核对摘要、方法、结果与限制。本轮同时检查价值信息、选择性检索、拒答、覆盖率和误用率。没有直接测量的维度会明确标记。

## 本轮证据

**价值信息**　用 sufficient context 区分模型未利用足够上下文与上下文本身不足。选择性生成在回答率控制下提高正确回答比例 2–10%。

**选择性检索**　充分性信号可用于补检索、记忆拒读或回答门控。

**拒答**　上下文不足时引导 abstention，避免模型直接猜测。

**覆盖率**　比较固定回答覆盖下的 selective accuracy 和 risk–coverage。

**误用率**　不充分上下文被当成充分并生成错误答案，可映射为 underrefusal 或 misuse。

**证据边界**　RAG 上下文研究不能直接替代个人记忆适用性判定。

## 统一总预算

对用户 `u` 的请求 `j` 和策略 `π`，总预算定义为

`B_{u,j}(π) = B_write + B_maintain + B_candidate + B_select + B_read + B_generate + B_retry + B_handoff`。

`B_write` 是写入、摘要和版本合并，`B_maintain` 是存储、索引、嵌入更新和冲突检测，`B_candidate` 是候选召回和重排，`B_select` 是选择器、置信度和风险门控，`B_read` 是实际暴露的记忆 token 和工具读取，`B_generate` 是回答或工具行动的输入输出 token、调用次数和延迟，`B_retry` 是重试、补检索和回滚，`B_handoff` 是澄清、人工升级和等待时间。

主预算单位在运行前冻结。推荐以输入输出 token 为主账，同时保存调用次数、wall-clock 和货币价格。无记忆、全量读取、选择性读取和拒读策略使用同一请求、模型、长度上限、工具上限和重试上限。oracle 检索不能免费。若不同策略的预算无法相等，报告 `Δsuccess/Δtoken`、`Δsuccess/Δdollar` 和 `Δrisk/Δtoken`。

## 个体损失映射

先按用户或用户层级预注册损失权重。请求事件向量为

`e_{u,j}(π) = (correct, wrong, misuse, stale, leak, overrefusal, underrefusal, cost, escalation)`。

使用互斥事件避免重复扣损失，定义

`L_{u,j}(π) = w^wrong_u I_wrong + w^misuse_u I_misuse + w^stale_u I_stale + w^leak_u I_leak + w^overrefusal_u I_overrefusal + w^underrefusal_u I_underrefusal + λ_u C_{u,j}(π) + μ_u T_{u,j}(π)`。

`w^wrong_u` 是普通错误损失，`w^misuse_u` 是不适用偏好、跨域信息或旧行动被使用的损失，`w^stale_u` 是更新或撤回事实导致的行动损失，`w^leak_u` 是跨域泄漏或隐私暴露影响，`w^overrefusal_u` 是可回答任务被拒答的损失，`w^underrefusal_u` 是应拒答却回答或应拒用记忆却注入的损失。`C` 和 `T` 分别是成本与延迟。没有真实用户损失测量时只做情景敏感性，不能声称货币金额。

个体净价值信息为

`VOI_u(π) = mean_j[L_{u,j}(π0) - L_{u,j}(π)]`。

正值表示策略相对于无记忆对照降低个体损失。每轮都要报告用户级区间、分位数和损失权重敏感性。记忆覆盖、漏用、误用、回答覆盖、回答风险、应拒答召回和过度拒答率使用冻结的全任务分母。基准均值不能替代个人损失。

## 证据边界

原始结果按论文的任务、分母和评分规则解释。合成档案、定向困难集、LLM judge、gold-answer screen 和本地确定性复现不能直接当作现实发生率。没有直接测量的维度标为“未直接测量”，只用于提出下一轮字段。

## 本轮保留字段

运行日志至少保留用户、任务、策略、记忆版本、候选列表、实际注入内容、是否拒读、是否拒答、正确性、误用标签、写入和检索 token、生成 token、调用次数、延迟、重试和人工升级。该轮结果只用于本轮分母，不能把别轮的总体均值当作个体收益。


## lit05.md

# 文献组5：行为模型恢复、跨任务外推、人格状态/特质与真人留出

本组按十五轮独立联网核验。每轮保留原始研究或方法论文的直接链接，并把实证结论和可外推边界分开。链接在检索时可访问，内容以论文摘要、方法和结果页为准。

## A. 行为模型恢复与模型可辨识性

### 第1轮：Wilson 与 Collins（2019）模型拟合与恢复工作流

- **文献**：Wilson, R. C., & Collins, A. G. E. (2019). *Ten simple rules for the computational modeling of behavioral data*. eLife, 8, e49547。
- **原始核验**：[eLife 原文](https://elifesciences.org/articles/49547)，[DOI](https://doi.org/10.7554/eLife.49547)。论文把行为建模分成模拟、参数估计、模型比较和潜变量推断，并明确要求在解释真实数据前做参数恢复和模型恢复。参数恢复用已知参数生成伪数据后再拟合，模型恢复则从每个候选模型生成数据并拟合全部候选模型。
- **对本项目的意义**：可把“恢复”写成独立验收项。恢复差时，模型参数或模型胜出不能直接解释为心理机制。
- **外推边界**：这是以强化学习选择数据为主的建模方法论文，恢复的必要性可推广为方法原则，但示例不能证明所有任务、先验和样本量都能可靠恢复。恢复只检验所设候选模型和参数区间，不能证明候选集外没有更好的生成机制。

### 第2轮：Ballard、Luckman 与 Konstantinidis（2023）跨选择集的参数可靠性

- **文献**：Ballard, T., Luckman, A., & Konstantinidis, E. (2023). *A systematic investigation into the reliability of inter-temporal choice model parameters*. Psychonomic Bulletin & Review, 30, 1294–1322。
- **原始核验**：[PubMed 摘要](https://pubmed.ncbi.nlm.nih.gov/36877362/)，[PMC 全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10482820/)，[DOI](https://doi.org/10.3758/s13423-022-02241-7)。研究把11个跨期选择模型拟合到三个既有实验，比较同一人的不同选择集参数一致性，并做参数恢复。不同选择集之间的相关通常较低，恢复效果随模型和实验设计显著变化。
- **对本项目的意义**：即便同一模型在任务内拟合良好，参数也可能随刺激设计改变。状态、特质和过程参数要先做跨设计稳定性检查。
- **外推边界**：证据限于跨期货币选择和文中三个选择集。不能直接推断其他决策领域的恢复质量，也不能把低恢复等同于模型描述失效。研究没有覆盖动态证据累积模型的完整类别。

### 第3轮：Evans 等（2020）用双重反应约束模型拟合

- **文献**：Evans, N. J., Dutilh, G., Wagenmakers, E.-J., & van der Maas, H. L. J. (2020). *Double responding: A new constraint for models of speeded decision making*. Cognitive Psychology, 121, 101292。
- **原始核验**：[PubMed 摘要](https://pubmed.ncbi.nlm.nih.gov/32217348/)，[DOI](https://doi.org/10.1016/j.cogpsych.2020.101292)。研究比较多个证据累积模型，指出既有模型之间存在高水平模型拟态。双重反应数据对模型提出额外约束，含前馈抑制的模型在扩展测试中表现较差。
- **对本项目的意义**：模型恢复不能只依赖单一选择和反应时汇总。加入能区分候选机制的新行为现象，才能检验模型是否真的可辨识。
- **外推边界**：数据是速度化二选一决策及双重反应范式，结论依赖所比较的证据累积模型集合。不能据此断言所有行为模型都需要双重反应数据，或把某一模型在该约束下表现差解释为其在其他任务中无效。

### 第4轮：Donkin 等（2011）扩散模型与线性弹道累积模型的交叉拟合

- **文献**：Donkin, C., Brown, S., Heathcote, A., & Wagenmakers, E.-J. (2011). *Diffusion versus linear ballistic accumulation: different models but the same conclusions about psychological processes?* Psychonomic Bulletin & Review, 18, 61–69。
- **原始核验**：[PubMed 摘要](https://pubmed.ncbi.nlm.nih.gov/21327360/)，[PMC 全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC3042112/)，[DOI](https://doi.org/10.3758/s13423-010-0022-4)。交叉拟真模拟显示，两类模型对证据累积率和非决策时间的变化可给出相近推断，但对反应谨慎参数可能产生不同映射。对真实实验操纵的拟合通常较接近，但并非完全一致。
- **对本项目的意义**：不同模型可以在表面预测相近时仍对潜变量给出不同解释。应同时报告行为预测、恢复矩阵和关键参数的模型依赖性。
- **外推边界**：研究聚焦快速二选一反应时模型。真实数据中推断接近不代表在不同样本量、操纵强度、参数区间或其他任务上也接近，不能把结果外推为所有潜变量都模型不敏感。

## B. 跨任务外推与迁移

### 第5轮：Collins 与 Frank（2013）任务集结构的创建、聚类和泛化

- **文献**：Collins, A. G. E., & Frank, M. J. (2013). *Cognitive control over learning: creating, clustering, and generalizing task-set structure*. Psychological Review, 120, 190–229。
- **原始核验**：[PubMed 摘要](https://pubmed.ncbi.nlm.nih.gov/23356780/)，[PMC 记录](https://pmc.ncbi.nlm.nih.gov/articles/PMC3974273/)，[DOI](https://doi.org/10.1037/a0030852)。研究提出 context-task-set（C-TS）模型，并通过互补实验检验学习者是否会建立隐藏任务结构。结果支持人在未被明确提示时预先构建任务集，并在后续新情境中产生正、负迁移。
- **对本项目的意义**：跨任务迁移应检验结构是否被重用，而不只看平均准确率。对新情境的迁移方向可以作为记忆结构是否被调用的行为证据。
- **外推边界**：范式围绕强化学习任务集和上下文线索，受试者及训练长度有限。正、负迁移不等于跨任意任务的通用迁移，也不能证明内部表征一定采用该模型的非参数贝叶斯形式。

### 第6轮：Tomov、Schulz 与 Gershman（2021）多任务强化学习

- **文献**：Tomov, M. S., Schulz, E., & Gershman, S. J. (2021). *Multi-task reinforcement learning in humans*. Nature Human Behaviour, 5, 764–773。
- **原始核验**：[Nature 原文](https://www.nature.com/articles/s41562-020-01035-y)，[DOI](https://doi.org/10.1038/s41562-020-01035-y)。三个探索实验和一个大型预注册确认实验使用含多个特征、奖励函数变化的两步决策任务。能学会任务的参与者更符合把既有策略映射到新情境的算法，而不是每个任务都从零学习。
- **对本项目的意义**：跨任务外推可以用同一人的源任务策略预测目标任务，且要和模型无迁移、模型基线同时比较。
- **外推边界**：证据限于两步强化学习和特征、奖励变化。结果主要适用于能掌握该任务的参与者，不能直接外推到人格测量、自然语言任务或长期生活行为。策略映射表现好也不等于恢复了唯一的心理过程。

### 第7轮：Franklin 与 Frank（2020）元泛化

- **文献**：Franklin, N. T., & Frank, M. J. (2020). *Generalizing to generalize: Humans flexibly switch between compositional and conjunctive structures during reinforcement learning*. PLOS Computational Biology, 16, e1007720。
- **原始核验**：[PLOS 原文](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1007720)，[DOI](https://doi.org/10.1371/journal.pcbi.1007720)。三个导航任务分别操纵目标价值和状态转移的统计结构。研究发现，人会依据训练域统计在组合式和合取式泛化之间切换，第三项实验分析了115名参与者，行为更符合元泛化模型。
- **对本项目的意义**：外推目标不应只设为“换一道题仍正确”，还应测试模型能否根据任务统计改变泛化策略。
- **外推边界**：任务是短时导航和强化学习，测试情境由实验者精心构造。不能把该结果直接当作跨现实领域或跨人格状态的普遍规律，也不能忽略不利条件下泛化可能造成负迁移。

### 第8轮：Binz 等（2025）Centaur 的跨实验和留出参与者预测

- **文献**：Binz, M. et al. (2025). *A foundation model to predict and capture human cognition*. Nature, 644, 1002–1009。
- **原始核验**：[Nature 原文](https://www.nature.com/articles/s41586-025-09215-4)，[PubMed 摘要](https://pubmed.ncbi.nlm.nih.gov/40604288/)，[DOI](https://doi.org/10.1038/s41586-025-09215-4)。Psych-101 汇集160项心理实验、超过60,000名参与者和超过1,000万次选择。Centaur 在未参与训练的参与者上几乎每项实验都优于对照认知模型，并测试了未见过的叙事、结构修改和新领域。
- **对本项目的意义**：这是“真人留出 + 跨任务外推”联合验收的直接先例。训练、同实验留出、任务结构修改和全新任务应分层报告，不能混成一个泛化分数。
- **外推边界**：实验被统一编码为自然语言且来自Psych-101分布，留出主要是参与者或实验层面的数据切分。高预测力不等于捕获了人类的因果或可解释过程，不能据此主张对任意现实行为、个体人格或临床决策都有效。

## C. 人格状态、特质与情境反应

### 第9轮：Fleeson（2001）特质作为状态分布

- **文献**：Fleeson, W. (2001). *Toward a structure- and process-integrated view of personality: traits as density distributions of states*. Journal of Personality and Social Psychology, 80, 1011–1027。
- **原始核验**：[PubMed 摘要](https://pubmed.ncbi.nlm.nih.gov/11414368/)，[DOI](https://doi.org/10.1037/0022-3514.80.6.1011)。三项经验取样研究持续2–3周。个体在日常行为中表现出很高的状态变异，但状态分布的中心趋势近乎稳定，变异量、偏度和峰度也可表现为稳定的个体差异。外倾性的状态变异还与对情境线索的反应差异相关。
- **对本项目的意义**：人格特质可以表示为状态分布的多个参数，而不是单一固定值。记忆模型应同时评估个体中心水平、波动幅度和情境条件反应。
- **外推边界**：数据是短期经验取样和Big Five相关状态自报，不能直接代表所有行为、文化或长期人格发展。分布稳定不等于每次行为可预测，也不等于状态变化完全由情境决定。

### 第10轮：Shoda、Mischel 与 Wright（1994）稳定的“如果—那么”行为签名

- **文献**：Shoda, Y., Mischel, W., & Wright, J. C. (1994). *Intraindividual stability in the organization and patterning of behavior: incorporating psychological situations into the idiographic analysis of personality*. Journal of Personality and Social Psychology, 67, 674–687。
- **原始核验**：[PubMed 摘要](https://pubmed.ncbi.nlm.nih.gov/7965613/)，[DOI](https://doi.org/10.1037/0022-3514.67.4.674)。在夏令营情境中，跨情境一致性取决于情境心理特征的相似度。按个体进行的分析显示，儿童具有稳定而有区分度的“如果—那么”情境—行为关系，形成可重复的行为签名。
- **对本项目的意义**：人格状态与特质可通过情境条件化的行为关系共同表示。应检验同一个体在相似情境中的关系模式是否在留出时段保持，而不能只比较跨人平均值。
- **外推边界**：样本是儿童夏令营和观察编码，情境覆盖有限。行为签名的稳定性不能直接外推到成人、线上互动或完全不同文化，也不能由相关模式推出记忆机制的因果方向。

### 第11轮：Sherman 等（2015）人格与情境对实时表达的独立作用

- **文献**：Sherman, R. A., Rauthmann, J. F., Brown, N. A., Serfass, D. G., & Jones, A. B. (2015). *The independent effects of personality and situations on real-time expressions of behavior and emotion*. Journal of Personality and Social Psychology, 109, 872–888。
- **原始核验**：[PubMed 摘要](https://pubmed.ncbi.nlm.nih.gov/25915131/)，[DOI](https://doi.org/10.1037/pspp0000036)。N=210的经验取样研究把人格特质、情境特征和实时行为/情绪放在同一模型。结果支持特质与情境对实时表达的加性预测，而不是只由其中一方决定。
- **对本项目的意义**：评估人格记忆时应同时保留稳定特质和当前情境状态，避免把情境引起的状态差异写回长期特质。
- **外推边界**：该研究支持的是本设计下的加性模型，未发现交互不代表所有维度或任务都不存在交互。实时表达多为经验取样和自报，不能直接推断长期行为或因果机制。

### 第12轮：Rauthmann、Jones 与 Sherman（2016）人格状态与情境的时间方向

- **文献**：Rauthmann, J. F., Jones, A. B., & Sherman, R. A. (2016). *Directionality of person–situation transactions: are there spillovers among and between situation experiences and personality states?* Personality and Social Psychology Bulletin, 42, 893–909。
- **原始核验**：[SAGE 原文摘要](https://journals.sagepub.com/doi/10.1177/0146167216647360)，[DOI](https://doi.org/10.1177/0146167216647360)。经验取样数据以滞后多层模型比较状态到状态、情境到情境、同期关联和交叉滞后路径。状态与情境有中等稳定性及小到中等同期关联，交叉滞后效应整体很小且方向随维度变化。
- **对本项目的意义**：情境和人格状态应有独立时间索引，并保留不确定性。单次共现不能替代滞后验证，长期记忆更新需要防止把短期联动误写成稳定特质。
- **外推边界**：滞后间隔、测量方法和HEXACO/DIAMONDS维度限制了因果解释。小滞后效应不能证明跨日、跨任务或跨文化都不存在状态—情境反馈。

## D. 真人留出与个体外部验证

### 第13轮：Park 等（2015）社交媒体语言人格评估的独立样本验证

- **文献**：Park, G. et al. (2015). *Automatic personality assessment through social media language*. Journal of Personality and Social Psychology, 108, 934–952。
- **原始核验**：[Stanford 论文页](https://www.gsb.stanford.edu/faculty-research/publications/automatic-personality-assessment-through-social-media-language)，[DOI](https://doi.org/10.1037/pspp0000020)。研究用66,732名Facebook用户的语言和Big Five自报训练开放词汇模型，再在独立的4,824名用户上预测五大人格，并与自报、知情人报告、外部标准和6个月重测比较。独立样本预测与多种标准收敛，并显示跨时间稳定性。
- **对本项目的意义**：这是按真人留出做人格预测的原始先例。训练人和验证人必须分开，且要报告自报、他评、重测等多种效标。
- **外推边界**：样本来自自愿Facebook用户，语言、平台和文化分布具有选择性。验证的是人格测量关联，不是因果识别，也不能推出对未使用社交媒体的人、动态状态或其他语言环境同样有效。

### 第14轮：Stachl 等（2020）手机行为传感预测人格

- **文献**：Stachl, C. et al. (2020). *Predicting personality from patterns of behavior collected with smartphones*. PNAS, 117, 17680–17687。
- **原始核验**：[PubMed 摘要](https://pubmed.ncbi.nlm.nih.gov/32665436/)，[PMC 全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC7395458/)，[DOI](https://doi.org/10.1073/pnas.1920484117)。研究用通信与社交、音乐、应用、移动、总体手机活动以及昼夜活动六类传感和日志特征预测Big Five，报告交叉验证结果。最终样本为624人，手机行为记录约30天。
- **对本项目的意义**：真人留出应采用按人切分或严格交叉验证，避免同一人的相邻时段同时进入训练和测试。传感特征可作为外部行为效标，检验长期特质与短期状态是否被混淆。
- **外推边界**：样本年轻、受教育程度较高且来自特定设备和地区，性别也不均衡。预测相关不说明传感特征是人格成因，不能把30天手机模式外推为所有日常行为或稳定人格本体。

### 第15轮：Youyou、Kosinski 与 Stillwell（2015）计算机人格判断的真人交叉验证

- **文献**：Youyou, W., Kosinski, M., & Stillwell, D. (2015). *Computer-based personality judgments are more accurate than those made by humans*. PNAS, 112, 1036–1040。
- **原始核验**：[PubMed 摘要](https://pubmed.ncbi.nlm.nih.gov/25583507/)，[PMC 全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC4313801/)，[DOI](https://doi.org/10.1073/pnas.1418680112)。研究分析86,220名志愿者的100题人格问卷和Facebook Likes，用10折交叉验证训练LASSO模型。Likes对Big Five的预测相关约为0.56，高于朋友问卷判断约0.49，并进一步比较了生活满意度、政治态度、健康和物质使用等外部结果。
- **对本项目的意义**：真人留出模型可以和人类判断、简单基线及外部生活结果并列比较。交叉验证分数之外，应报告样本选择、信息量和外部效度，避免把预测精度直接称为人格理解。
- **外推边界**：这是自愿加入myPersonality项目的Facebook用户，Likes是静态且平台特定的数字足迹。10折交叉验证保证了样本内随机留出，但不等于跨平台、跨文化或跨时间的真人外推，更不能证明人格特质的因果来源。

## 综合外推规则

1. **恢复先于解释**：参数恢复和模型恢复只对已声明的候选模型、先验、参数范围与实验设计成立。
2. **跨任务分层**：同任务新参与者、同参与者新任务、结构修改和全新领域应分别报告，不能把任一层的结果替代其他层。
3. **状态与特质分离**：人格特质是跨时段的分布或条件关系，状态是具体情境和时间点的表达。状态变化不应自动写回长期记忆。
4. **真人留出按人切分**：当目标是个体外推时，训练和测试必须按真人隔离。按试次随机切分会把同一个人的状态线索泄漏到测试集。
5. **预测不等于机制**：跨任务预测、外部效度和高似然都不能单独证明模型恢复了唯一的心理或人格机制。任何现实外推都要附上样本、任务、文化、时间和测量方式边界。
