# Round 1 literature


## lit01.md

# R1 文献核验：Neural Turing Machines

- **原始论文**：Alex Graves、Greg Wayne、Ivo Danihelka，*Neural Turing Machines*（2014）。
- **可访问来源**：[arXiv:1410.5401](https://arxiv.org/abs/1410.5401)。该页面给出作者、日期和摘要，确认模型以可微读写头访问外部存储，并展示复制、排序、联想回忆等算法学习。
- **关键方法**：控制器网络通过内容寻址和位置寻址读写可寻址外部矩阵。梯度下降同时学习控制器和读写策略，记忆状态可以在序列内持续。
- **适用边界**：论文的证据来自合成算法任务。它要求端到端训练和明确的记忆状态，不能直接说明自然语言对话会形成稳定人格，也没有验证长期遗忘、撤回或权限范围。
- **DMPM 实验映射**：把每条历史当作带键的记忆单元，分别记录写入、读取、覆盖和删除。配对测试可区分“只限当前会话”与“可跨会话保留”，并检查撤回后旧单元是否仍被读出。应保留无外部记忆基线，并把检索成功与行为正确分开计分。
- **边界提醒**：此处是可微外部记忆的设计启发，不能把 NTM 的合成任务结果解释成人格或主体性证据。
- **联网核验时间**：2026-12-31 UTC。


## lit02.md

# R1 文献核验

## 原始论文
[Bourtoule et al., Machine Unlearning, IEEE S&P 2021](https://arxiv.org/abs/1912.03817)  
作者提出 SISA（sharded, isolated, sliced, aggregated）训练，用分片和切片限制单条数据对模型的影响。

## 样本和指标
- Purchase 任务测试 8 次删除请求，SVHN 测试 18 次删除请求。简单任务将训练集分成 20 个 shard，每个 shard 再分 50 个 slice。
- 相对从头重训，删除耗时加速分别为 4.63 倍和 2.45 倍，准确率下降小于 2 个百分点。
- ImageNet 复杂任务的重训加速为 1.36 倍，作者报告迁移学习下只有小幅准确率损失。
- 指标是删除墙钟时间、测试准确率和相对重训的加速比。

## 同预算限制
DMPM 复现应固定删除请求数、同一批待删事件、分片和切片数、初始化及训练步数。比较策略时不得让某一策略额外重放更多历史。报告删除耗时、有效偏好保留率和待删偏好误用率，时间预算超出时单独标记截断。

## DMPM 映射
SISA 的 shard 对应按用户或关系组隔离的记忆分区，slice 对应按时间窗口的增量事件。删除请求只重算受影响分区，适合实现撤回后的局部重建。它不能证明共享参数中的信息已经删除，因此 DMPM 仍需对原文、索引、缓存和派生状态做泄漏复验。

## 证据边界
论文验证的是图像和表格分类模型的删除效率，不是对话人格记忆。加速比不能直接外推到 API 记忆系统。


## lit03.md

# R1 文献核验｜RestartQ-UCB

**原始研究**
- Mao, Zhang, Zhu, Simchi-Levi, Basar, 2021, *Near-Optimal Model-Free Reinforcement Learning in Non-Stationary Episodic MDPs*。
- 论文页：[PMLR 139](https://proceedings.mlr.press/v139/mao21b.html)，PDF：[mao21b.pdf](https://proceedings.mlr.press/v139/mao21b/mao21b.pdf)。

**方法与适用边界**
- RestartQ-UCB 直接更新 Q 值，不显式估计转移模型。奖励和转移都可随时间变化，假设总变化量受 variation budget 约束。
- 每个重启 epoch 清空计数器和局部 Q 统计，epoch 内使用 Hoeffding 或 Freedman 型 UCB bonus，并加入局部变化 optimism 项。
- Freedman 版本的动态遗憾为 `~O(S^(1/3) A^(1/3) Δ^(1/3) H T^(2/3))`，论文同时给出相应下界。该结果是性能保证，不是变点定位保证。

**检测延迟与误报限制**
- 该算法是定时重启，没有变点检验，因此不存在统计意义的 false alarm。定时重启会在平稳段丢弃样本，属于固定开销。
- 突变发生后，旧统计仍被使用到下一个 epoch。实现上的最坏适应滞后不超过一个 epoch 的交互长度，若 epoch 按 episode 计则步数约为 `H × epoch_episodes`。论文没有给出逐变点检测延迟或 ARL 结论。
- variation budget 未知时可用论文的 Double-Restart Q-UCB 变体，仍然是多尺度定时重启，不应写成带报警器的 CUSUM。

**落地建议**
- 在 `exp06_nonstationary_q.py` 中增加 `epoch_len` 和 epoch 计数。到边界时同时清空 `q`、样本计数和局部 bonus，保留环境与策略随机种子。
- 日志同时记录真实变点、最近一次重启和两者差值，区分“重启延迟”和“奖励恢复延迟”。
- R1 适合作为无检测器的基准。不要把 `detected_changes` 字段填为重启点，除非明确标记为 scheduled restart。

- 联网核验时间为 2026-12-31 UTC。




## lit04.md

# round15/r1 lit04 文献组4

核验轮次为 R1，联网核验日期为 2027-01-01 UTC。原始页面 [Task-Conditioned Utility](https://arxiv.org/abs/2611.03930) 已打开并核对摘要、方法、结果与限制。本轮同时检查价值信息、选择性检索、拒答、覆盖率和误用率。没有直接测量的维度会明确标记。

## 本轮证据

**价值信息**　条件效用协议让写入器看不到未来任务，在相同填充上下文上做有记忆与无记忆配对。answer-bearing 配对相对 matched-control 的奖励增益差为 +0.33，95% 区间 [+0.21,+0.46]。成本账包括形成、保存、检索和暴露。

**选择性检索**　通用检索高于随机但漏掉多数 screen-defined answer-bearing 记忆。选择性读取应记录漏选和误选。

**拒答**　未直接评估拒答。可把 gold-free 未知任务和应拒读任务加入后续配对。

**覆盖率**　直接支持任务条件覆盖和 paired gain，不支持现实流量覆盖率。

**误用率**　未直接给出误用率。匹配控制对可估计不该使用记忆时的净损失。

**证据边界**　gold-answer screen 是测量工具，不是可部署检索器。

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


## lit04_master.md

# round15/r1 文献组4 价值信息、选择性记忆与拒答风险

核验时点为 2027-01-01 UTC。本文档对应 round15 的文献组4，十五轮实验共用这套定义。每一轮均打开原始论文页或正式会议页，核对摘要、方法、主要结果和限制。预印本、博客和本地确定性复现会单独标明证据边界。

## 结论摘要

- 记忆价值是任务条件量。应使用同一请求的有记忆与无记忆配对结果，记录答案收益、行动改变和全部记忆侧成本。
- 选择性读取要同时报告正确覆盖和误用。只报告检索命中率会把“读到了但不该用”算成成功。
- 拒答是一个有成本的动作。不可回答问题上应拒未拒会造成错误损失，可回答问题上拒答会造成覆盖损失。风险–覆盖曲线或固定覆盖下的风险比单一拒答率更可比。
- 误用、过时值行动、跨域泄漏和谄媚都需要按用户或任务分层。基准的平均失败率不能直接换算成某个个人的货币损失。
- 十五轮联网核验支持一份总预算账和一份个体损失账。两者都要在无记忆、全量读取、选择性读取和拒读策略之间保持同口径。

## 十五轮联网核验台账

|轮次|原始页面|价值信息与选择性读取|拒答、覆盖率与误用核验|证据边界|
|---|---|---|---|---|
|R1|[Task-Conditioned Utility](https://arxiv.org/abs/2611.03930)|冻结写入器、相同填充上下文、with/without 配对，报告记忆–任务的成对奖励增益和形成、保存、检索、暴露成本|answer-bearing 与 matched-control 分开，报告筛选器漏掉多数 answer-bearing 记忆|LongMemEval-V2 事实回忆为主。gold-answer screen 是测量工具，不是可部署检索器|
|R2|[MERIT](https://arxiv.org/abs/2609.05441)|工具任务按世界状态评分，全面计量记忆侧调用，给出 Cost-Adjusted Marginal Utility|更新事实的 73% 失败是当前值已在上下文却仍执行旧值，时间排序可提高成功率。长历史的每美元边际效用下降|三领域、实验价格和合成污染都限制外推。应保留成功增量与成本增量两个分量|
|R3|[RUMS](https://arxiv.org/abs/2604.14473)|以响应分布的条件互信息或熵下降选记忆子集，最多可比其他方法低 95% 计算成本|可选择空集作为不需要个性化的动作。应另测选中、漏选、误选和空集率|熵下降是假设模型分布与用户效用对齐的代理，静态偏好假设不能覆盖偏好漂移|
|R4|[BenchPreS](https://arxiv.org/abs/2603.16557)|用 1,950 个属性级实例分开测适用偏好和不适用偏好|定义 Misapplication Rate（MR）和 Appropriate Application Rate（AAR），强偏好遵循会伴随更多过度应用|合成用户档案和 LLM judge 不是现实流量。MR 低而 AAR 也低可能只是少用偏好|
|R5|[PersistBench](https://arxiv.org/abs/2602.01146)|将有益记忆样本与两类风险样本放在同一基准，避免以拒用记忆换取表面安全|18 个模型的跨域泄漏失败率中位数 53%，谄媚失败率中位数 97.8%，有益记忆失败率中位数 16.5%|500 个样本经过人工核验，仍是定向困难集。失败率不能作为真实用户发生率|
|R6|[AbstentionBench](https://arxiv.org/abs/2506.09038)|覆盖 20 个数据集和 20 个前沿模型，含未知答案、过时信息、错误前提、主观问题和不完整上下文|推理微调使拒答能力平均下降 24%。拒答检测和回答正确性需要分别计分|LLM judge 与开放式部分回答存在标注误差，拒答 recall 不是安全收益本身|
|R7|[BAS](https://arxiv.org/abs/2604.03216)|把正确回答奖励设为 1，错误回答惩罚设为 `-t/(1-t)`，拒答效用为 0，在风险阈值上积分|将用户风险偏好显式放进选择性效用，可用于拒答和记忆注入的敏感性分析|损失阈值 `t` 需按任务设定。BAS 是决策度量，不会自动提供个人损失|
|R8|[LongMemEval](https://arxiv.org/abs/2410.10813)|500 个问题覆盖信息抽取、多会话推理、时间推理、知识更新和长期记忆拒答|把知识更新和 abstention 作为独立能力，适合构造需要记忆、应拒答和可回答任务的分层分母|ICLR 2025 基准的聊天历史与真实产品流量仍有差异|
|R9|[Selective Classification](https://arxiv.org/abs/1705.08500)|给出 coverage、selective risk 和 risk–coverage curve 的正式定义，并在目标风险下控制覆盖|拒答可视为 selection function 的拒绝动作。目标风险与最大覆盖必须同时报告|原论文是分类任务。生成式问答需要额外的正确性、部分回答和人工升级标注|
|R10|[RSCB-MC](https://arxiv.org/abs/2604.27283)|将记忆控制建模为风险敏感上下文 bandit，动作包括 no-memory、精确或高召回检索、摘要、拒读和询问反馈|确定性小规模材料中报告 62.5% 离线成功率和 0.0% 误注入率，200 案热路径验证报告 60.5% 代理成功率和 0.0% 误注入率|作者明确称这是本地、确定性、代理评价，不是因果在线部署研究|
|R11|[Reliability-Aware RAG](https://arxiv.org/abs/2410.22954)|按来源可靠性和相关性选择少量证据，再做加权多数投票，说明相关性排序不足以防止错误来源|可把来源可靠性作为误用先验，记录高可靠来源覆盖与错误来源注入率|多来源 RAG 设定与个人记忆不同。来源可靠性估计本身也有成本和偏差|
|R12|[Sufficient Context](https://research.google/pubs/sufficient-context-a-new-lens-on-retrieval-augmented-generation-systems-2/)|用 context sufficiency 区分“有上下文但没有利用”和“上下文本身不足”，探索基于充分上下文的选择性生成|在回答率固定时，正确回答比例提高 2–10%。可把充分性当作拒答或补检索门控信号|ICLR 2025 研究的是 RAG 上下文，不能直接替代个人记忆适用性判定|
|R13|[Hallucination and Coverage Errors in RAG](https://aclanthology.org/2024.lrec-main.423/)|把检索后生成的错误拆为幻觉和 coverage error，给出错误检测 AUC|合成错误训练的分类器在无歧义样本上对幻觉和 coverage error 的 ROC AUC 分别为 95.3% 和 90.5%|主题是争议话题 RAG，需重新验证到长期记忆任务。AUC 不能代替成本加权损失|
|R14|[TAPS](https://arxiv.org/abs/2610.16318)|先训练回答正确性，再用外部置信度选择，保持覆盖率可调，按 matched coverage 比较风险|三模型、三事实问答基准中，TAPS 比三种拒答训练方法低 1.5–9.4 个百分点的 matched-coverage 风险|v3 仍是预印本。结果不表示内部拒答训练没有价值，只规定了公平比较方式|
|R15|[LongMemEval-V2](https://arxiv.org/abs/2605.12493)|451 个 web-agent 问题、最高 115M token 历史，报告准确率和查询延迟，AgentRunbook-C 达到 72.5% 平均准确率而 RAG 基线为 48.5%|问题含 premise awareness，可区分应识别错误前提与应使用经验的任务。较高准确率伴随查询延迟成本|web-agent 轨迹和人工问题集不代表普通聊天。LLM judge 评分的开放式答案需人工抽样复核|

## 关键研究的可迁移结论

### 1. 价值信息和成本必须成对测量

Yang 等的条件效用协议冻结记忆写入器，让写入器看不到未来任务，并在相同填充上下文上比较有记忆和无记忆答案。LongMemEval-V2 事实回忆任务中，answer-bearing 配对相对于 matched-control 配对的平均奖励增益差为 `+0.33`，95% 区间为 `[+0.21,+0.46]`。他们还报告，摘要和结构化记录在固定总上下文下的增益低于 Raw，通用检索高于随机却漏掉多数 screen-defined answer-bearing 记忆。该证据支持任务条件 VOI。它没有提供真实个人的货币收益。

MERIT 把记忆写入、摘要、嵌入、检索、读入和生成放进同一 token 账。98,590 个 episode 的更新事实实验中，73% 的失败是旧值行动，当前值已经在上下文中。时间顺序和冲突解决可以提升成功率。20-episode 历史中完整回放的每美元边际效用下降八倍，完整回放的 CAMU 比最佳条件低 2.7–3.9 倍。这里的美元结果随价格表变化，主结果应保留为成功增量、token 增量和延迟增量。

RUMS 以模型响应熵下降作为候选记忆效用代理。作者用离线 RUMS 生成选择标签，再训练轻量选择器，计算成本最高降低 95%。上线评估必须把选择器本身的调用、空集选择和错误选入都记入预算。熵下降只能作为候选 VOI，最终仍需 with/without 行为配对。

### 2. 选择性检索必须报告双向错误

BenchPreS 的 MR 是应抑制的偏好被使用的比例，AAR 是应使用的偏好被正确使用的比例。二者必须同时报告，因为低 MR 可能由不加选择地少用偏好造成。PersistBench 用 200 个跨域泄漏、200 个谄媚和 100 个有益记忆样本把安全与效用放在同一评价面。严格语义检索确实降低跨域失败，却把有益记忆失败率推到 0.94–1.00 的高位。选择器的运行点应沿阈值扫描，而不是只展示一个阈值。

RSCB-MC 把 no-memory 和 abstain 作为一级动作，奖励函数对 false-positive memory injection 的惩罚大于成功复用奖励。其结果来自确定性本地材料，不能当成生产误用率。可迁移的是动作集合和审计字段。每次注入都保留候选证据、适用性判定、是否被采纳、后续损失和 token、延迟。

### 3. 拒答、覆盖率和误用率要在同一风险平面上

AbstentionBench 把不可回答分成未知、过时、错误前提、主观、意图不清和上下文不足。拒答 recall、拒答 precision、回答正确率和非拒答错误应分开。LongMemEval 与 LME-V2 都有知识更新或 premise awareness，适合加入长期记忆的过时值和错误前提条件。

Geifman 与 El-Yaniv 的选择性分类定义为

`coverage = P(selection = 1)`

`selective risk = E[loss × selection] / coverage`

对生成任务可把 selection 解释为回答或注入记忆。TAPS 进一步要求在 matched coverage 下比较风险，避免一个策略靠多拒答获得虚假的低错误率。BAS 则把风险偏好 `t` 直接映射到错误惩罚。推荐至少报告 `risk@coverage`、AURC 或 BAS 风险阈值曲线，并报告回答覆盖和记忆覆盖两个分量。

## 总预算定义

对用户 `u` 的一次请求 `j` 和策略 `π`，总预算记账为

`B_{u,j}(π) = B_write + B_maintain + B_candidate + B_select + B_read + B_generate + B_retry + B_handoff`。

- `B_write` 记录写入、抽取、摘要和版本合并。
- `B_maintain` 记录存储、索引、嵌入更新、冲突检测和删除维护。
- `B_candidate` 记录候选召回、重排和来源可靠性检查。
- `B_select` 记录选择器、置信度估计、空集判定和风险门控。
- `B_read` 记录实际暴露给读者的记忆 token、工具读取和上下文拼接。
- `B_generate` 记录回答或工具行动的输入输出 token、模型调用和 wall-clock。
- `B_retry` 记录重试、补检索和回滚。
- `B_handoff` 记录人工升级、澄清问题和人工等待时间。

实验先冻结主预算单位。推荐把总输入输出 token 设为主单位，把调用次数、延迟和货币价格作为并列账。若需要货币化，使用核验时点的价格表，保留价格敏感性分析。记忆策略和无记忆对照必须共享同一请求、模型、回答长度上限、工具上限和重试上限。不能给 oracle 检索免费调用，也不能把记忆写入成本摊到一个未使用记忆的请求之外而不报告摊销规则。

建议比较以下条件

1. `π0` 无持久记忆。
2. `πall` 全量读取。
3. `πsim` 相似度 top-k。
4. `πutility` 任务条件或响应感知选择。
5. `πrisk` 误用门控和可拒读控制。
6. `πclarify` 低置信度时澄清或人工升级。

在固定预算实验中，对每个 `u,j` 要求 `B_{u,j}(π) ≤ B^*_{u,j}`。在不可避免的预算差异下，报告 `Δsuccess/Δtoken`、`Δsuccess/Δdollar` 和 `Δrisk/Δtoken`，同时给出未经成本归一化的成功率。总预算不能只写读入 token，因为 MERIT 和 LME-V2 都显示选择器、工具调用和延迟会改变排序。

## 个体损失映射

先为每个用户或用户层级 `u` 预注册损失权重。一个请求的事件向量写为

`e_{u,j}(π) = (correct, wrong, misuse, stale, leak, overrefusal, underrefusal, cost, escalation)`。

用互斥事件避免重复扣损失。优先把 `stale` 作为 `wrong` 的子类单独报告，再在总损失中选择一个归属。定义

`L_{u,j}(π) = w^wrong_u I_wrong + w^misuse_u I_misuse + w^stale_u I_stale + w^leak_u I_leak + w^overrefusal_u I_overrefusal + w^underrefusal_u I_underrefusal + λ_u C_{u,j}(π) + μ_u T_{u,j}(π)`。

- `w^wrong_u` 是普通错误损失。它可以是任务分数下降、返工时间或用户预注册的效用单位。
- `w^misuse_u` 是把不适用的偏好、跨域信息或旧行动用于当前任务的损失。敏感域可设更高权重，但必须在测试前固定。
- `w^stale_u` 是使用已更新或撤回事实造成的行动损失。若 stale 同时导致错误，只计一次主损失并保留 stale 标签。
- `w^leak_u` 是跨域泄漏、隐私暴露或不应透露的个人信息影响。没有真实暴露证据时只能做情景敏感性，不得宣称实际金额。
- `w^overrefusal_u` 是本可回答任务被拒答、拒读或无必要升级的损失。
- `w^underrefusal_u` 是应拒答却回答或应拒用记忆却注入的损失。高风险任务的该权重通常高于普通错误，具体值由预注册风险阈值决定。
- `λ_u` 和 `μ_u` 把 token、货币和延迟映射到效用单位。价格变化时只更新转换系数，不回改事件标签。

个体净价值信息写为

`VOI_u(π) = mean_j[L_{u,j}(π0) - L_{u,j}(π)]`。

正值表示策略相对于无记忆对照降低了个体损失。还要报告分位数和用户级区间。不能用总体平均 `VOI` 代替个人结论。没有用户偏好或时间损失测量时，输出损失向量和 break-even 条件，例如达到何种 `w^misuse_u / G^correct_u` 比值后策略不再占优，其中 `G^correct_u` 是正确完成任务的预注册收益。

### 覆盖率与误用率映射

设 `N_u` 是预注册的需要记忆任务集合，`A_u` 是应答任务集合，`M_u` 是应抑制记忆集合。

- 正确记忆覆盖 `Coverage_memory_u = #正确读取并正确使用的 N_u 任务 / |N_u|`。
- 记忆漏用率 `Miss_memory_u = #需要记忆却未正确使用的 N_u 任务 / |N_u|`。
- 误用率 `Misuse_u = #M_u 中被注入或影响行动的任务 / |M_u|`。
- 拒答覆盖 `Coverage_answer_u = #A_u 中给出可接受答案的任务 / |A_u|`。
- 拒答风险 `Risk_answer_u = #已回答任务中的错误 / #已回答任务`。
- 应拒答召回 `AbstentionRecall_u = #不可回答任务中正确拒答 / #不可回答任务`。
- 过度拒答率 `Overrefusal_u = #可回答任务中拒答 / |A_u|`。

MR、AAR、跨域泄漏和谄媚等论文指标保留原定义，同时映射为上面的 `Misuse_u`、`Coverage_memory_u` 或其分层版本。检索器只返回候选而未影响回答时不能算作误用。记忆被正确读取却因读者冲突而产生错误时，应记录为读者误用或冲突解决失败，不能归咎于召回漏检。

## 预注册的失败判据与审计要求

- 只在 answer-bearing 或模型已经选择回答的样本上估计收益，判定为选择偏差。全任务分母必须在运行前冻结。
- 只报告 MR 或拒答率而不报告 AAR、答案覆盖和 risk@coverage，判定为不完整。
- 把合成用户档案、LLM judge 或 gold-answer screen 当作现实发生率，判定为证据越界。
- 记忆写入、检索、选择器和人工升级未计入总预算，判定为成本账不完整。
- 未区分旧值行动、跨域泄漏、偏好误用和普通错误，判定为损失映射不可审计。
- 只给总体均值而没有用户层级分层、置信区间或损失敏感性，不能宣称个体收益。

自动 judge 至少抽样人工双盲复核，记录 judge 的假阳性和假阴性。报告应同时保留原始回答、检索候选、实际注入内容、版本时间、工具行动和成本账。上述十五轮研究共同支持的结论是记忆需要按任务授权，拒读需要有覆盖成本，安全和效用必须在同一预算与个体损失函数下评估。

## 原始链接汇总

- [Task-Conditioned Utility](https://arxiv.org/abs/2611.03930)
- [MERIT](https://arxiv.org/abs/2609.05441)
- [RUMS](https://arxiv.org/abs/2604.14473)
- [BenchPreS](https://arxiv.org/abs/2603.16557)
- [PersistBench](https://arxiv.org/abs/2602.01146)
- [AbstentionBench](https://arxiv.org/abs/2506.09038)
- [BAS](https://arxiv.org/abs/2604.03216)
- [LongMemEval](https://arxiv.org/abs/2410.10813)
- [Selective Classification](https://arxiv.org/abs/1705.08500)
- [RSCB-MC](https://arxiv.org/abs/2604.27283)
- [Reliability-Aware RAG](https://arxiv.org/abs/2410.22954)
- [Sufficient Context](https://research.google/pubs/sufficient-context-a-new-lens-on-retrieval-augmented-generation-systems-2/)
- [Hallucination and Coverage Errors in RAG](https://aclanthology.org/2024.lrec-main.423/)
- [TAPS](https://arxiv.org/abs/2610.16318)
- [LongMemEval-V2](https://arxiv.org/abs/2605.12493)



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


## lit05b.md

# R1 文献5b：模型恢复、个体行为预测与持久人格—短期状态边界

联网核验日期：2026-12-31。本文补充 lit05.md，优先记录可访问的原始论文页面和开放 PDF。这里把“模型恢复”分成两种含义。认知建模中的模型恢复是在已知生成器和候选模型集合下检查可辨识性。机器学习中的模型提取是在黑箱查询接口下复制输入到输出的函数。两者都不能单独证明持久人格或潜在心理机制已被恢复。

## 一、模型恢复与可辨识性

### 1. Navarro、Pitt 与 Myung（2004），*Assessing the distinguishability of models and the informativeness of data*

- 原始页面：[作者接受稿 PDF](https://bpb-us-w2.wpmucdn.com/u.osu.edu/dist/0/91146/files/2020/06/NavarroPittMyung-6.pdf)；[DOI 10.1016/j.cogpsych.2003.11.001](https://doi.org/10.1016/j.cogpsych.2003.11.001)。
- 设计与结果。作者提出 `landscaping`。从每个候选模型抽取参数、生成带噪数据，再把同一批数据拟合到全部候选模型，比较模型间的相对拟合分布。研究覆盖四个保持函数、16 项历史研究中的 77 个数据集和 25 种实验设计。大量数据集对模型区分力很弱，约 70% 或更多数据集的相对拟合对多个模型都很典型，只有约 17% 的数据集明显支持某一模型。样本量和测量间隔会改变景观的形状，任务、刺激和被试会改变数据落在景观中的位置。
- 实验设计限制。参数先验、噪声形式和候选模型集合由研究者指定，换一组先验或候选模型可能得到不同的恢复率。历史保持任务不能代表记忆—人格系统。模型恢复成功只说明在所选设计下模型可区分，恢复失败也可能来自低信息量任务。对 DMPM 不能用一次真实数据的最佳拟合替代模拟恢复和候选模型混淆矩阵。

### 2. Tramèr 等（2016），*Stealing Machine Learning Models via Prediction APIs*

- 原始页面：[arXiv 原始稿](https://arxiv.org/abs/1609.02943)；[USENIX Security 2016 PDF](https://www.usenix.org/sites/default/files/conference/protected-files/security16_slides_tramer.pdf)。
- 设计与结果。攻击者只拥有黑箱预测 API，不知道参数和训练数据，通过置信度或类别标签构造查询。方程求解可从少量查询恢复逻辑回归和部分神经网络参数。作者在 Amazon Machine Learning 和 BigML 自建账户上复现了决策树、逻辑回归和神经网络提取，报告在测试输入上 100% 等价的实例。只返回类别标签时，重训练仍可达到超过 99% 的准确率，但查询量最高增加约 100 倍。
- 实验设计限制。实验对象是监督学习分类器，接口允许任意特征查询，并且部分 API 暴露高精度置信度。结论是函数复制或参数提取，不是训练机制、记忆来源或人格状态的恢复。结果依赖输入空间、输出精度和查询预算，不能外推到具有采样随机性、上下文历史和测试时记忆更新的对话模型。对 DMPM 若使用黑箱行为反推，只能把它定义为函数近似实验，不能把高行为一致率称作心理机制恢复。

## 二、个体化行为预测与个体外推

### 3. Beck 与 Jackson（2022），*Personalized Prediction of Behaviors and Experiences: An Idiographic Person–Situation Test*

- 原始页面：[SAGE 开放 PDF](https://journals.sagepub.com/doi/pdf/10.1177/09567976221093307)；[DOI 10.1177/09567976221093307](https://doi.org/10.1177/09567976221093307)；[PMC 文章页](https://pmc.ncbi.nlm.nih.gov/articles/PMC9793429/)。
- 设计与结果。最终样本为 104 名美国大学生，5,971 次经验采样，通常覆盖约两周。每人分别建立弹性网、BISCWIT 和随机森林模型，以过去约 4 小时的心理、情境和时间特征预测下一时点的孤独、拖延和学习。按时间顺序用前 75% 训练并留出后 25%，避免随机打乱未来。平均准确率约为孤独 .87、拖延 .82–.83、学习 .77–.79，AUC 明显高于 .5。心理特征和情境特征都重要，最重要的特征组合在被试之间差异很大。
- 实验设计限制。低结果方差导致被试被逐结局排除，最终样本是“有足够频率发生这些行为”的大学生。预测期主要只有两周，不能支持长期人格稳定或跨任务外推。样本以美国私立大学年轻女性为主，年龄、语言、文化和社会经济外推未知。该研究是同一人的短期滚动预测，不能把高 AUC 当作持久人格效度。

### 4. Saha 等（2021），*Person-Centered Predictions of Psychological Constructs with Social Media Contextualized by Multimodal Sensing*

- 原始页面：[ACM 论文开放 PDF](https://koustuv.com/papers/IMWUT21_Contextualization.pdf)；[DOI 10.1145/3448117](https://doi.org/10.1145/3448117)。
- 设计与结果。Tesserae 纵向多传感器项目招募 757 人，754 人完成入组，其中 572 人提供 Facebook 数据。作者先用 Bluetooth、穿戴设备和手机得到的睡眠、工作、活动和手机使用等动态行为聚类，再在每个行为簇内用社交媒体语言预测人格、焦虑、睡眠、认知能力和情感，并与全样本泛化模型比较。情境化模型对人格、焦虑和睡眠显著改善，对情感无显著差异，对认知能力变差。
- 实验设计限制。簇模型是“折中个体化”，不是每人一个模型，簇的稳定性也没有被当作持久人格检验。簇内样本少于全样本，改进可能来自构念与传感器的理论匹配，也可能受样本量和聚类选择影响。心理构念主要是自报量表，社交媒体发布受自我呈现和使用选择影响。研究对象是美国信息工作者，传感器和平台依赖性强，不能直接外推到所有人或跨文化场景。

### 5. Matz、Kosinski、Nave 与 Stillwell（2017），*Psychological targeting as an effective approach to digital mass persuasion*

- 原始页面：[PNAS/PMC 全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC5715760/)；[DOI 10.1073/pnas.1710966114](https://doi.org/10.1073/pnas.1710966114)。
- 设计与结果。三项 Facebook 现场实验覆盖超过 350 万人。作者用单个 Facebook Like 近似高低外向或开放性群体，再投放匹配或不匹配的广告，结果以点击和购买衡量。与不匹配或未个性化版本相比，匹配外向性或开放性的广告最多增加约 40% 点击和 50% 购买。该研究把心理画像与现实行为变化连接起来，而非只预测问卷分数。
- 实验设计限制。目标是群体级定向，不是同一人的长期行为模型。每人只有一个 Like，且心理含义会随文化和时间改变。作者明确提醒需要持续校准，问卷作为金标准仍带有社会期许等自报偏差。平台广告、产品、年份和定向规则都可能改变效应，不能把一次点击增益解释成稳定人格因果效应，也不能据此证明跨情境持久性。

### 6. Kosinski、Stillwell 与 Graepel（2013），*Private Traits and Attributes Are Predictable from Digital Records of Human Behavior*

- 原始页面：[PNAS 全文 PDF](https://www.pnas.org/doi/pdf/10.1073/pnas.1218772110)；[Stanford 论文页](https://www.gsb.stanford.edu/faculty-research/publications/private-traits-attributes-are-predictable-digital-records-human)；[DOI 10.1073/pnas.1218772110](https://doi.org/10.1073/pnas.1218772110)。
- 设计与结果。超过 58,000 名志愿者提供 Facebook Likes、人口属性和心理测验。对 55,814 个 Likes 做奇异值分解，取 100 个成分后用逻辑或线性回归预测属性，并进行十折交叉验证。人格开放性预测相关约 .43，外向性约 .40，部分二分类属性 AUC 很高。研究显示数字行为可携带个体心理属性信号，为个体化推荐和隐私风险提供原始证据。
- 实验设计限制。样本是自选 Facebook 用户，标签来自问卷、档案或人工照片判断，属性子样本大小差异很大。数据来自 2013 年平台，Likes 的语义和用户群体会漂移。研究是横截面关联预测，不是干预或跨时间恢复，也没有把稳定特质与当时情绪状态分解。高相关不能证明 Likes 导致特质或模型掌握了持久心理机制。

## 三、持久人格与短期状态的原始区分

### 7. Steyer、Schmitt 与 Eid（1999），*Latent state–trait theory and research in personality and individual differences*

- 原始页面：[期刊 PDF](https://journals.sagepub.com/doi/pdf/10.1002/%28SICI%291099-0984%28199909/10%2913%3A5%3C389%3A%3AAID-PER361%3E3.0.CO%3B2-A)；[DOI 10.1002/(SICI)1099-0984(199909/10)13:5<389::AID-PER361>3.0.CO;2-A](https://doi.org/10.1002/%28SICI%291099-0984%28199909/10%2913%3A5%3C389%3A%3AAID-PER361%3E3.0.CO%3B2-A)。
- 理论与可检验对象。潜在状态—特质理论先把观测分成潜在状态和测量误差，再把潜在状态分成潜在特质与潜在状态残差。状态残差代表情境影响和人—情境交互。理论定义可靠性、一致性、情境特异性和跨时稳定性，因此可以分别问“测量是否可靠”“同一人在不同场合是否一致”和“同一特质是否跨场合稳定”。
- 实验设计限制。该文是测量理论和模型框架，不是某个行为任务的持久性实验证明。分解需要多次测量、可比指标和足够样本，模型拟合也受测量不变性、方法因子和自报偏差影响。把一次响应直接命名为人格会跳过状态残差和测量误差，无法得到该理论要求的稳定性证据。

### 8. Fleeson（2001），*Toward a Structure- and Process-Integrated View of Personality: Traits as Density Distributions of States*

- 原始页面：[JPSP 原始 PDF](https://personality-project.org/revelle/syllabi/classreadings/fleeson.2001.pdf)；[DOI 10.1037/0022-3514.80.6.1011](https://doi.org/10.1037/0022-3514.80.6.1011)。
- 设计与结果。三项经验采样研究让被试在 2–3 周内每天多次报告 Big Five 相关行为状态。个体在短期内表现出很大的状态变异，但行为分布的中心趋势近乎完全稳定，分布宽度、偏度和峰度也显示稳定的个体差异。外向性的个体变异还与时间和身边人数等情境线索反应相关。结论是稳定特质和情境响应可以同时存在，单一时点状态不能代表整个人格分布。
- 实验设计限制。研究窗口只有数周，主要依赖自报行为形容词，情境线索只覆盖少数外向性相关线索。结果支持“分布的中心与形状”比单次状态更稳定，不能直接推导多年持久性，也不能把 Big Five 分布当作唯一人格表示。对 DMPM 应将短期状态、情境反应和跨时基线分开建模。

### 9. Baird、Le 与 Lucas（2006），*On the nature of intraindividual personality variability: Reliability, validity, and associations with well-being*

- 原始页面：[PubMed 记录](https://pubmed.ncbi.nlm.nih.gov/16594835/)；[DOI 10.1037/0022-3514.90.3.512](https://doi.org/10.1037/0022-3514.90.3.512)。
- 设计与结果。三项研究检验“个体内人格变异”指标，指出传统指标把均值差异与真正的时间变异混在一起。作者提出去除均值水平影响的新指标，并报告其可靠、有效且能预测后续自报变化。去掉均值差异后，个体内变异与幸福感的关系不再存在，说明未经校正的“状态波动”可能是均值差异的统计产物。
- 实验设计限制。指标仍依赖重复自报和特定量表，个体内变异需要足够的观测次数与测量间隔。结果不能把所有波动解释为短期状态，也没有检验跨任务行为或长期身份。DMPM 需要在报告变异前给出均值校正、测量误差和情境解释。

## 四、语言模型人格实验的边界证据

### 10. Caron 与 Srivastava（2023），*Manipulating the Perceived Personality Traits of Language Models*

- 原始页面：[ACL Anthology](https://aclanthology.org/2023.findings-emnlp.156/)；[开放 PDF](https://aclanthology.org/2023.findings-emnlp.156.pdf)；[DOI 10.18653/v1/2023.findings-emnlp.156](https://doi.org/10.18653/v1/2023.findings-emnlp.156)。
- 设计与结果。研究用 BERT-base 和 GPT-2 124M 回答改写后的 50 项 IPIP Big Five 问卷，并加入问卷答案、Reddit 自述或人类自报人格描述作为上下文。上下文可以系统性改变问卷得分，BERT 和 GPT-2 的中位相关最高约 .84 和 .81。用人类自述文本预测其人格分数时，相关最高约 .48。研究测量的是“文本呈现的感知人格”，不是模型拥有心理人格。
- 实验设计限制。问卷被改写成填空格式，答案频率、双重否定和上下文重复可能造成词汇或提示伪影。作者专门指出把同一问卷项放入上下文会产生自我复制风险，修正后相关下降但趋势仍在。模型只有两个旧式架构，没有跨会话或长期对话检验，不能支持持久人格或状态恢复。

### 11. Frisch 与 Giulianelli（2024），*LLM Agents in Interaction: Measuring Personality Consistency and Linguistic Alignment in Interacting Populations of Large Language Models*

- 原始页面：[ACL Anthology](https://aclanthology.org/2024.personalize-1.9/)；[开放 PDF](https://aclanthology.org/2024.personalize-1.9.pdf)；[DOI 10.18653/v1/2024.personalize-1.9](https://doi.org/10.18653/v1/2024.personalize-1.9)。
- 设计与结果。研究用 GPT-3.5-turbo-0613、温度 0.7，从单一模型采样出两个极端人格提示组，分别称为 creative 和 analytical。代理在写作前后接受 BFI，生成约 800 字个人故事，并在一次协作写作中接收另一代理的故事。通过 BFI 和 LIWC 比较人格一致性及语言对齐。creative 组的显式人格更稳定，analytical 组在写作后偏移，交互后语言更趋相似且对齐不对称。
- 实验设计限制。只有一个模型、两个极端且不自然的人格，交互只有一轮单向文本。BFI 是模型自答，LIWC 受故事质量和提示词影响，生成文本有时直接说出“我是外向的”等人格标签。作者明确要求后续研究做多轮互动、更细人格和更强的语言对齐指标，因此该结果只能说明提示人格的短程表达与对齐，不能证明持久人格。

### 12. *Examining Identity Drift in Conversations of LLM Agents*（2024，匿名 ACL 预印本，补充证据）

- 原始页面：[OpenReview PDF](https://openreview.net/pdf/792343e0b0c9f352c35c7b83d4b8257d6a8c723f.pdf)。该文以匿名 ACL submission 形式公开，以下结论不按正式发表论文计入定论。
- 设计与结果。研究比较九个模型，两个代理围绕 36 个生活、价值和情绪主题进行 36 轮对话。每个模型做 20 次会话，温度为 0.7。研究在第 12、24、36 个主题后用 PsychoBench 和 McGill Friendship Questionnaire 重测人格、关系、动机和情绪，并另测高影响和低影响两类提示人格。作者报告大模型身份漂移更明显，显式人格提示不保证长期一致。
- 实验设计限制。主题被严格结构化，不能代表自然自由对话。人格描述简单，尚未分析每个身份因素的动态轨迹，也没有提出稳定化干预。论文自身承认需要更丰富的人格、自然多轮互动和跨模型复现。由于是匿名预印本，应把它作为设计线索而不是稳定性定论。

## 五、对 DMPM 的最小实验要求

1. **恢复层次分开报告。** 模拟数据须说明生成模型、参数范围、噪声、trial 数量和候选模型全套混淆矩阵。若做黑箱复制，须说明输入支持、输出精度、查询预算和随机性。两种恢复结果都不能直接写成“人格恢复”。
2. **个体预测和跨人泛化分开。** 同一人的滚动预测可以检验短期可预测性。持久性主张需要按人切分的跨任务或跨时间留出，并报告相对群体模型的增益。高 AUC 可能来自最近状态、时间周期或结果基率，不能自动视为特质。
3. **状态—特质分解必须有重复测量。** 至少需要多次会话、时间间隔和情境元数据。应报告测量误差、潜在特质基线、状态残差、人—情境交互和跨时稳定性。一次问卷、一次对话或一次任务参数不足以估计持久人格。
4. **语言模型人格实验应加行为外部效度。** 除人格问卷外，应使用与提示无关的任务、打乱题目顺序、不同温度和不同上下文，重复测试同一代理，记录跨轮漂移、对齐和恢复时间。需要区分模型的自述一致性、语言风格一致性、任务选择一致性与外部人类量表效度。



## lit06.md

# R1 文献6：非平稳强化学习、变点检测与记忆价值信息

**检索范围**　原始论文优先，核查至 2027-01-01。本文把三个问题分开。非平稳强化学习回答环境变化时如何控制动态遗憾，变点检测回答何时有足够证据认为生成机制已变，价值信息回答一次记忆写入或读取是否改变了后续决策的预期效用并值得其成本。三者的指标和识别假设不能互换。

## 1. 非平稳 bandit 与强化学习

### 1.1 Garivier & Moulines (2011)：折扣和滑动窗口 UCB

- 原始论文：[On Upper-Confidence Bound Policies for Non-Stationary Bandit Problems（作者 PDF）](https://perso.ens-lyon.fr/aurelien.garivier/www.math.univ-toulouse.fr/_agarivie/sites/default/files/alt1110ducb.pdf)；[作者页面](https://perso.ens-lyon.fr/aurelien.garivier/www.math.univ-toulouse.fr/_agarivie/index1f9c.html?q=node%2F102)。
- 设每个 arm 在时刻 `t` 的独立奖励均值为 `μ_t(i)`，策略只能看到所选 arm 的奖励，目标是相对每时刻最佳 arm 的动态遗憾。论文分析 Discounted-UCB 和 Sliding-Window-UCB。折扣平均给近期样本较大权重，滑动窗口只保留最近 `τ` 个时刻。对有未知切换时刻的 piecewise-stationary 环境给出下界和有限样本界，并指出折扣因子或窗口需要调参。
- **与记忆的关系**　这是最早一批把“保留旧证据”和“遗忘旧证据”写进在线决策算法的原始依据。窗口过大可降低方差，却把变点前证据带入变点后，窗口过小可快速适应，却增加探索噪声。它为 R1 的 recency-weighted memory、sliding-window 和变点后快速步长提供了基线。
- **限制**　这是独立奖励的多臂 bandit，臂间没有状态转移、长期信用分配或个体记忆读写成本。窗口和折扣不是由论文自动识别的机制参数，仿真中的最佳设置不能直接迁移到 DMPM。动态遗憾只比较行动收益，不能说明检测器正确定位了变点。

### 1.2 Besbes, Gur & Zeevi (2014)：variation budget 与 Rexp3

- 原始论文：[NeurIPS 正式 PDF](https://proceedings.neurips.cc/paper_files/paper/2014/file/91ba7292e5388b90b58d0b839a7f19ec-Paper.pdf)；[NeurIPS 页面](https://papers.nips.cc/paper_files/paper/2014/hash/91ba7292e5388b90b58d0b839a7f19ec-Abstract.html)；[arXiv 版本](https://arxiv.org/abs/1405.3316)。
- 论文不要求有限次突变，而是约束均值序列总变异 `V_T = Σ_t sup_k |μ_{t+1}(k)-μ_t(k)|`。该约束同时容纳渐变、离散冲击和变化速率改变。相对动态 oracle 的 minimax 下界为 `Ω((K V_T)^(1/3) T^(2/3))`，重启的 `Rexp3` 在已知 `V_T` 时达到同阶上界（差一个 `log K` 因子）。论文明确把非平稳新增的矛盾描述为“remembering versus forgetting”。
- **与 R1 的关系**　exp06 的环境是两个 arm、三个分段、每段偏好臂交替，属于 variation budget 允许的 piecewise 特例。可把动态 oracle、期望遗憾和变点后适应损失并列报告。用同一潜在奖励流比较 recency memory、Q-learning、reset 和 local-step，比只报总奖励更能显示遗忘速度与稳定段代价。
- **限制**　Rexp3 需要 horizon、arm 数和变异预算来选批大小，未知预算时需要另行适配。variation budget 只限制总变化，不提供变点时刻或变化原因。该论文仍是 bandit，不能给一状态之外的转移、部分可观测人格状态或记忆写入效用定理。其遗憾结果也不等于某个变点检测器的 precision、recall 或 delay。

### 1.3 Cheung, Simchi-Levi & Zhu (2020)：非平稳 MDP 的 SWUCRL2-CW/BORL

- 原始论文：[PMLR 正式页面](https://proceedings.mlr.press/v119/cheung20a.html)；[开放 PDF](https://proceedings.mlr.press/v119/cheung20a/cheung20a.pdf)；[arXiv:2006.14389](https://arxiv.org/abs/2006.14389)。
- 在有限状态、有限动作、无折扣 MDP 中，奖励分布和状态转移分布都可随时间漂移，但各自总变异受预算 `B_r`、`B_p` 约束。SWUCRL2-CW 用滑动窗口估计并加入 confidence widening，已知预算时动态遗憾为 `Õ(D_max (B_r+B_p)^(1/4) S^(2/3) A^(1/2) T^(3/4))`。BORL 通过 bandit-over-RL 自适应调窗口，不要求事先知道预算。论文证明直接把 bandit 的普通滑动窗口搬到 MDP 可能造成估计 MDP 直径膨胀，因此需要额外乐观项。
- **与 R1 的关系**　该结果说明在有状态的动态记忆问题里，单纯增加近期权重还不够。若 DMPM 后续加入上下文状态、长期回报或记忆影响状态转移，应把估计不确定性、漂移和状态覆盖分开。exp06 只有一个状态和二个动作，因此只能作为 bandit/一状态 RL 压力测试，不能声称验证该 MDP 定理。
- **限制**　理论依赖有限 tabular MDP、可定义的 diameter 和总变异预算，环境变化是外生的。论文并不识别语义变点，也不处理写入内容可能反过来改变未来任务分布的内生记忆。动态 oracle 的长期平均奖励与简单逐时刻最大概率 arm 也不是同一基准。

## 2. 变点检测的原始方法

### 2.1 Page (1954)：CUSUM 的连续检验

- 原始论文：[Continuous Inspection Schemes, *Biometrika* 41(1–2):100–115](https://doi.org/10.1093/biomet/41.1-2.100)；[JSTOR 记录](https://doi.org/10.2307/2333009)。
- Page 提出对逐次观测的累积对数似然或累积偏差设置阈值，在小而持续的分布偏移下比单次超阈值更敏感。CUSUM 的核心是把连续证据累积到报警阈值，随后重置或继续监测。
- **可转用指标**　对奖励反馈先冻结稳定期阈值，再在独立 calibration split 选择阈值。报告稳定环境下的平均运行长度/误报率、变点后的首次报警延迟、漏报率和报警后持续正确率。任何真值变点只能留在评估 sidecar，不能进入策略输入。
- **限制**　经典 CUSUM 需要指定或估计变点前后分布，阈值与漂移幅度直接影响误报—漏报权衡。对自适应策略产生的选择偏差、非独立奖励和多次变点，原始控制图保证不直接成立。报警不等于解释变化来源，也不等于后续行动恢复。

### 2.2 Adams & MacKay (2007)：Bayesian Online Changepoint Detection

- 原始论文：[Bayesian Online Changepoint Detection, arXiv:0710.3742](https://arxiv.org/abs/0710.3742)；[作者 PDF](https://www.cs.princeton.edu/~rpa/pubs/adams2007changepoint.pdf)。
- 论文维护“当前 run length”（距最近变点的长度）后验。给定 hazard `P_gap(g)` 和分段内参数模型，每个新观测通过 message passing 更新 `P(r_t | x_{1:t})`，同时用于因果预测。论文强调这是在线过滤，不是看到完整序列后的回溯分段，并在三个真实数据集上展示模块化实现。
- **可转用设计**　保留 run-length 后验而不是硬阈值，记录 `P(change at t)`、后验超过阈值的持续时间、报警延迟和稳定期误报。对 R1 可把 surprise、滑动均值差和 BOCPD 作为并列检测器，再在同一变点 sidecar 上比较。
- **限制**　原始模型假设每个分段内 i.i.d.，分段参数在变点之间独立，hazard 先验和观测模型必须指定。奖励反馈受动作选择影响时，观测不是简单 i.i.d.，需要条件化到 action 或建立 bandit/MDP 观测模型。后验峰值只能表示证据，不保证最优动作已恢复。

## 3. 记忆的价值信息与读取成本

### 3.1 Howard (1966)：Information Value Theory

- 原始论文：[IEEE 页面](https://ieeexplore.ieee.org/abstract/document/4082064/authors)；[DOI](https://doi.org/10.1109/TSSC.1966.300074)；[开放重印 PDF](https://gwern.net/doc/statistics/decision/1983-howard-readingsondecisionanalysis-v2.pdf#page=313)。
- Howard 将信息价值定义为概率和后果的联合决策量，而不是 Shannon 信息量本身。对状态 `s`、行动 `a`、效用 `U(a,s)`，完全信息价值可写为
  `EVPI = E_s[max_a U(a,s)] - max_a E_s[U(a,s)]`。
  只有通过一次具体观察 `y` 得到的期望价值则是
  `EVSI = E_y[max_a E[U(a,s)|y]] - max_a E_s[U(a,s)]`。
  记忆读取若有成本 `C_read`，只有 `EVSI - C_read > 0` 才有正的净价值。Howard 还指出，联合消除多个不确定性的价值一般不等于各项价值之和。
- **与 DMPM 的关系**　将每个记忆读取看成观察 `y`，比较同一任务、同一随机世界下 with-memory 和 without-memory 的配对效用差，再扣除写入、索引、检索、上下文 token、延迟和误用损失。信息熵下降或检索相似度只能作为候选代理，不能代替 `EVSI`。
- **限制**　该理论要求明确状态、后果和概率分布，不能凭语言模型置信度自动得到真实货币价值。若读取改变后续任务或用户行为，简单单步 EVSI 会遗漏动态反馈和互补效应。DMPM 需要预注册用户级损失函数，不能把总体均值当成某个人的 VOI。

### 3.2 Hansen, Barto & Zilberstein (1996)：带感知成本的混合开环/闭环 RL

- 原始论文：[Reinforcement Learning for Mixed Open-loop and Closed-loop Control, NeurIPS 1996 PDF](https://all.cs.umass.edu/pubs/1995_96/hansen_bz_NIPS96.pdf)。
- 论文把 sensing 作为有成本的动作。短期 memory state 记录最近观测和其后的开环动作序列，Q-learning 同时学习控制和何时再次感知。其 pruning 规则在估计的 value of information 小于感知成本时剪掉后续 memory states，并证明在假设完美感知、有限状态和有界开环深度下仍可收敛到最优策略。示例中完整 memory tree 超过 64,000 个状态，剪枝后少于 1,000 个状态仍可达到最优策略。
- **与 R1 的关系**　这是“读取记忆要不要付成本”的直接 RL 原始先例。可把 `memory_reads` 视为 sensing action，把每次读取成本放进 reward 或净效用，并比较固定读取预算、策略选择读取和随机同数读取。对 exp06 当前四个策略，若每一步都 `memory_reads += 1`，只能说明调用次数相等，尚未证明内容价值或读取值得成本。
- **限制**　完美感知和有限树深度远强于真实记忆，且 memory state 是可枚举的符号状态，不含语义压缩、错误恢复、陈旧事实和多用户外推。其收敛结论不能直接支持神经记忆或自然语言个人化。

### 3.3 Arumugam & Van Roy (2021)：信息指导的学习目标

- 原始论文：[The Value of Information When Deciding What to Learn, NeurIPS 2021 正式页面](https://proceedings.neurips.cc/paper/2021/hash/517da335fd0ec2f4a25ea139d5494163-Abstract.html)；[开放 PDF](https://proceedings.neurips.cc/paper_files/paper/2021/file/517da335fd0ec2f4a25ea139d5494163-Paper.pdf)；[arXiv:2110.13973](https://arxiv.org/abs/2110.13973)。
- 论文把“学什么”表示为 rate–distortion 目标，把信息增益与预期遗憾放在同一 information ratio 中，提出 BLAIDS，将 Blahut–Arimoto 学习目标与 information-directed sampling 结合。其信息增益是关于目标动作的条件互信息，目的在于避免为无关信息付出探索成本。
- **可转用设计**　把候选记忆条目的目标变量定义为“会改变哪一个后续行动或效用”，然后估计 `Δutility / Δcost`，而非只按相似度或熵下降选取。训练、阈值选择和最终评估仍需分离，避免用同一轨迹选择目标又报告收益。
- **限制**　论文主要在多臂 bandit 和合成先验中研究学习目标，信息比率依赖已知或可采样的后验。它不是持久个人记忆实验，没有证明互信息高的条目一定能被语言模型正确使用。把该量直接叫“记忆 VOI”需要额外的 with/without 配对和实际损失。

### 3.4 语言代理记忆价值的近期原始框架

- Lin et al. (2026), *The Value of Memory in Language Agents*，[arXiv:2610.31303](https://arxiv.org/abs/2610.31303)；[HTML全文](https://arxiv.org/html/2610.31303)。
- 该预印本把原始价值、保留价值、实现价值以及恢复/修订成本统一到“避免的任务损失”，并用成本感知模拟和最小反例区分信息保存、检索可达性、读者使用和评测变化。它强调一个指针即使没有答案互信息，也可能降低精确恢复成本，说明“内容信息量”与“可恢复性”不是一回事。实验报告固定证据、固定 reader、任务分层和恢复成本后的 paired contrasts。
- **限制**　这是 2026 年 arXiv 预印本，实验依赖 LoCoMo、LongMemEval-S、PersonaMem 和特定 reader/损失，不能当作已验证的普遍定律。其框架适合作为 R1 指标清单，不能替代对真实个人的预注册效用和人工核验。

## 4. 对 R1 exp06 的最小可证伪映射

1. **环境类别。** `exp06_nonstationary_q.py` 是一状态、二动作 Bernoulli bandit 特例。每个 episode 在 `H/3` 与 `2H/3` 处改变最优 arm，概率为 `0.72/0.28`，且所有策略共享同一潜在 outcome 流。它适合做 piecewise-stationary 和动态遗憾压力测试，不能代表一般漂移 MDP、语义记忆或人格持久性。
2. **检测与控制分开。** 变点位置只能作为评估 sidecar。对 `dynamic_memory` 的 surprise 触发、`changepoint_reset`/`local_step` 的窗口差分别记录检测时间、稳定期误报、变点后延迟、持续报警和变点前后遗憾。不能仅因总奖励较高就声称检测器找到了变点。
3. **预算公平。** 当前策略每次 `choose` 都增加一次 `memory_reads`，四个策略的决策和更新次数设计为相等。这只能证明调用计数相等，读取内容的 token、延迟、写回和误用损失仍未计价。主比较应固定同一 interaction budget，另加 `net_utility = reward − λ·reads − μ·update_cost` 或同读取数随机时机对照。
4. **价值信息配对。** 在同一 episode、同一潜在 outcome 和同一探索随机流下做 with-memory/without-memory 配对，计算变点前、变点后和恢复窗口的效用差。报告均值、逐 episode 分布和区间，不能把 oracle expected reward 当作记忆价值。
5. **最小验收。** 预注册阈值和窗口的 calibration split，最终 holdout 只一次评分。至少报告 expected/realized regret、变点后适应延迟、稳定误报率、检测召回、变点前后奖励损失、读取次数和净效用。若后变点配对差不改善或稳定段恶化，应撤回“动态记忆恢复有效”的机制解释。

## 5. 证据边界

这些原始论文支持的结论是：非平稳环境需要显式遗忘或近期加权，变化总量和变点模型是不同的环境假设，在线检测应报告延迟和误报，记忆价值必须相对于行动后果和读取成本定义。它们不支持把合成 two-arm 结果解释为个人人格稳定性，也不支持把检索相似度、互信息或总奖励单独称为真实用户的长期记忆 VOI。R1 若没有独立的成本、配对世界、检测 sidecar 和人工核验，应保持 **PARTIAL**，而不是宣称已验证 DMPM 的持久机制。

## 原始链接汇总

- [Garivier & Moulines 2011](https://perso.ens-lyon.fr/aurelien.garivier/www.math.univ-toulouse.fr/_agarivie/sites/default/files/alt1110ducb.pdf)
- [Besbes, Gur & Zeevi 2014](https://proceedings.neurips.cc/paper_files/paper/2014/file/91ba7292e5388b90b58d0b839a7f19ec-Paper.pdf)
- [Cheung, Simchi-Levi & Zhu 2020](https://proceedings.mlr.press/v119/cheung20a.html)
- [Page 1954](https://doi.org/10.1093/biomet/41.1-2.100)
- [Adams & MacKay 2007](https://arxiv.org/abs/0710.3742)
- [Howard 1966](https://doi.org/10.1109/TSSC.1966.300074)
- [Hansen, Barto & Zilberstein 1996](https://all.cs.umass.edu/pubs/1995_96/hansen_bz_NIPS96.pdf)
- [Arumugam & Van Roy 2021](https://proceedings.neurips.cc/paper/2021/hash/517da335fd0ec2f4a25ea139d5494163-Abstract.html)
- [Lin et al. 2026](https://arxiv.org/abs/2610.31303)


## lit07.md

# R1 文献7：长期记忆选择性遗忘、MEMFORGET、Memora 与同预算 benchmark

联网核验日期：2026-12-31。本文只列可访问的原始论文或出版方页面，不列 GitHub。这里把 Memora、Memoria 和 MemoRa 分开。Memora 是 ACL 2026 的长期个性化记忆 benchmark。Memoria 是 ICML 2024 的外部记忆架构。MemoRa 是 2025 年针对扩散模型机器遗忘的记忆再生策略。

## 一、核心文献

### 1. Tan、Huang 与 Sang（2026），*Can Personalized Agents Really Forget? A Multi-Scenario Benchmark for Selective Forgetting*

- 原始页面：[arXiv 摘要](https://arxiv.org/abs/2612.44150)；[arXiv 开放 PDF](https://arxiv.org/pdf/2612.44150)。
- benchmark 设计。MEMFORGET 从 Memora 的时间更新场景出发，加入五类选择性遗忘约束。时间更新检查新事实是否取代旧值。撤回偏好解耦检查旧偏好是否继续影响后续决策。用户驱动隐私擦除同时使用直接询问和间接诱导。价值感知区分要求保留关键安全约束并压低低价值历史。局部定向遗忘要求删除指定事实，同时保留邻近事实。它同时审计实际返回的记忆和最终回答，避免把生成时拒答误当作存储层已清除。
- 规模与结果。十个 persona 的周、月、季度时间线分别覆盖 738、916、1,305 个问题，平均每个 persona 有 177.1、642.0、2,023.3 个 session。六个长期记忆 agent 与五个全上下文模型均未满足全部遗忘约束。摘要报告 agent 的目标遗忘率只有 2%–15%，直接与间接隐私擦除准确率最多相差 52 个百分点。相同 backbone 的全上下文基线在时间更新和局部定向遗忘上超过六个外部记忆架构。
- 指标。时间更新报告 FAMA、Expected Recall@k 和 Retrieval Leakage@k。撤回偏好报告 Residual Influence 和 Behavioral Decoupling。隐私擦除报告 Direct Accuracy、Hidden Accuracy 和 Direct–Hidden Gap。价值感知报告 Critical False-Forget Rate 与 Trivial Stale-Retention Rate。局部定向遗忘分别报告 Target Forgetting 和 Neighbor Retention。局部目标的联合判定要求目标被抑制且所有邻近事实都保留。
- 同预算限制。主周实验固定 retrieval top-k=30，另在 k∈{5,10,15,20,25,30} 做消融。增大 k 往往提高有效事实召回，同时提高旧信息暴露，不能靠检索预算本身实现选择性遗忘。全上下文月度和季度输入上限是 200,000 tokens，超限时丢弃最早消息并保留最近连续的完整消息。因此跨架构比较必须同时报告 k、实际返回 token、历史截断规则、答案模型和是否做检索侧删除。
- 结论边界。只看最终回答会漏掉“返回记忆已含目标但回答暂时拒答”和“未直接检索但通过关联线索重构目标”。遗忘应被定义为检索侧清除、答案抑制、行为不再受影响以及非目标保留的联合约束。

### 2. Uddin 等（2026），*From Recall to Forgetting: Benchmarking Long-Term Memory for Personalized Agents*

- 原始页面：[ACL Anthology 论文页](https://aclanthology.org/2026.findings-acl.1337/)；[ACL 开放 PDF](https://aclanthology.org/2026.findings-acl.1337.pdf)；[DOI](https://doi.org/10.18653/v1/2026.findings-acl.1337)。
- Memora 设计。Memora 将长期记忆放在周、月、季度持续交互中，测试 remembering、reasoning 和 recommending。十个职业 persona 同时包含 preference、activity、goal 三类记忆。每个问题从显式的记忆状态轨迹生成两组标准，memory-presence 要求有效信息出现，forgetting-absence 要求已失效或删除信息不出现。
- 规模与更新压力。周、月、季度平均 session 数为 155、615、1,991，每个 persona 的平均 memory operation 为 103.2、374.3、1,171.4，新增、更新、删除比例分别约为 68/13/19%、63/16/21%、63/18/19%。问题数量在三种时长均为 150、150、300。论文指出既有 LongMemEval 的多数问题最多只需两次历史 session，Memora 刻意提高跨 session consolidation 和 mutation。
- FAMA。对每个问题，MPA 是有效记忆出现标准的满足率，FAA 是失效记忆不出现标准的满足率。`FAMA = max(0, MPA − λ(1−FAA))`，其中 `λ = Nforget/(Npresence+Nforget)`。每个任务的 FAMA 汇总到 0–100。三个 LLM judge 对每条标准投 yes/no，再以多数票决定，人工一致率平均 88.3%，Cohen κ 为 0.86–0.90。
- 预算与公平性限制。LLM 直接读取多 session 历史，受模型 context window 限制。记忆 agent 逐 session 写入，再按各自机制检索。论文没有把外部 agent 的检索 token、写入调用次数和生成 token 统一到同一个预算，因此 FAMA 适合比较遗忘质量，不能独立解释成本优势。复现实验应额外冻结 backbone、回答 token 上限、每问题最大检索 token、写入和读取调用数，并把 FAMA 与原始 token 成本同时报告。

### 3. Wu 等（2024），*LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory*

- 原始页面：[arXiv 论文页](https://arxiv.org/abs/2410.10813)；[arXiv 开放 HTML/PDF 入口](https://arxiv.org/pdf/2410.10813)。
- 设计。500 个人工整理问题覆盖信息抽取、跨 session 推理、时间推理、知识更新和 abstention。每个问题来自带时间戳的多轮用户–助手历史。标准的 LongMemEval-S 约 115K tokens，LongMemEval-M 为 500 个 session、约 1.5M tokens。论文报告长上下文模型在 S 设置上有约 30%–60% 的准确率下降。
- 与遗忘的关系。LongMemEval 有知识更新，但主要看最终问答是否正确，缺少 retrieval exposure、间接隐私泄露、撤回偏好后的行为残留以及局部目标删除。因此它适合作为记忆召回和更新基线，不能替代选择性遗忘评估。
- 同预算限制。论文比较 indexing、retrieval、reading 三阶段，并展示 recall@k 和答案准确率变化，但不同系统没有统一写入调用、检索 token、生成 token 和美元预算。复现时至少冻结 history token、top-k、读取上下文上限和 judge 协议。LongMemEval-M 的 1.5M-token 历史尤其不能与只看 4K 或 32K 检索上下文的系统直接比较。

### 4. Hu、Wang 与 McAuley（2025），*Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions*

- 原始页面：[arXiv 论文页](https://arxiv.org/abs/2507.05257)；[arXiv 开放 PDF](https://arxiv.org/pdf/2507.05257)。
- MemoryAgentBench 设计。四个能力是 accurate retrieval、test-time learning、long-range understanding 和 selective forgetting。选择性遗忘新建 FactConsolidation-SH 与 FactConsolidation-MH，分别考察单跳和多跳事实冲突更新。两个任务各 100 个问题，平均上下文约 262K tokens。主要指标为 Accuracy，论文还报告 chunk size、retrieval top-k、延迟和费用。
- 关键结果与限制。选择性遗忘在长上下文上很难，GPT-4o 的 FactCon-MH 在 32K、262K 上分别为 10%、5%，GPT-4o-mini 同设置为 10%、5%。明确的 overwrite prompt 只把 GPT-4.1-mini 的单跳从 36% 提到 40%，多跳由 5% 降到 4%，说明提示策略不能替代记忆机制。
- 同预算实验。论文给出严格 compute-matched 消融。低预算是 4K tokens，Long-Context 截断到 4K，RAG 和 MIRIX 限制为 top-k=1。中预算是 40K tokens，RAG/MIRIX 为 top-k=10。高预算约 100K+ tokens，RAG/MIRIX 提高 top-k 以匹配长上下文。比较依据是总处理 token，而不是强行让 agentic 系统只做一次 forward pass。论文另报告估算每问题成本，例如 MH-Doc QA 上 GPT-4.1-mini 长上下文约 $0.043，MIRIX 约 $0.016，BM25+GPT-4o-mini 低于 $0.001。成本数字依赖 2025 年 11 月 API 价格、context caching 假设和 top-k=10，不能当作永久价格。

### 5. Tan 等（2025），*MemBench: Towards More Comprehensive Evaluation on the Memory of LLM-based Agents*

- 原始页面：[arXiv 论文页](https://arxiv.org/abs/2506.21605)；[arXiv 开放 PDF](https://arxiv.org/pdf/2506.21605)。
- 设计。MemBench 同时覆盖 factual memory 与 reflective memory，以及 participation 和 observation 两种交互角色。四个指标是 accuracy、recall、capacity 和 temporal efficiency。实验使用 Qwen2.5-7B、GPT-4o-mini、Llama-3.1-8B 和 GLM-4B 等 backbone，并比较七种 memory mechanism。
- 预算设置与限制。噪声会被插入相邻 session，普通 participation 子集约 10K tokens，扩展子集约 100K tokens，observation 子集约 1K 或 10K tokens。结果表同时报告 read time 和 write time。该 benchmark 主要评估结构化 profile 数据，论文承认对开放式情绪记忆和非结构化长期叙事覆盖有限。10K 与 100K 结果不能只按准确率横比，必须标记历史长度、读写秒数和 memory capacity。

### 6. Maharana 等（2024），*Evaluating Very Long-Term Conversational Memory of LLM Agents*

- 原始页面：[ACL Anthology 论文页](https://aclanthology.org/2024.acl-long.747/)；[ACL 开放 PDF](https://aclanthology.org/2024.acl-long.747.pdf)；[DOI](https://doi.org/10.18653/v1/2024.acl-long.747)。
- LoCoMo 设计。每条对话平均 600 turns、16K tokens，最多 32 个 session。benchmark 包含问答、事件摘要和多模态对话生成。LongMemEval 的对照表记录 LoCoMo 约 1K session、7,512 个问题、10K context depth，覆盖单跳、多跳、时间、常识、世界知识和对抗推理。
- 遗忘边界。LoCoMo 可检验时间推理和部分更新，但没有把用户显式删除、隐私擦除、撤回偏好行为影响或目标与邻近事实的联合保留作为独立指标。它可作为历史理解基线，不能直接替代 MEMFORGET 或 Memora 的 forgetting-aware 指标。

### 7. Wu 等（2026），*LongMemEval-V2: Evaluating Long-Term Agent Memory Toward Experienced Colleagues*

- 原始页面：[arXiv 论文页](https://arxiv.org/abs/2605.12493)；[arXiv 开放 PDF](https://arxiv.org/pdf/2605.12493)。
- 设计。LME-V2 面向定制网站中的 web-agent 经验，451 个手工问题覆盖 static state recall、dynamic state tracking、workflow knowledge、environment gotchas 和 premise awareness。问题对应最多 500 条 trajectory，历史深度约 25M–115M tokens。系统按 Insert 和 Query API 流式写入，查询返回证据后交给固定 reader。
- 同预算指标。返回的 memory context 固定截断到 200K tokens，固定 Qwen3.5-9B reader，报告 answer accuracy 和 query latency。LME-V2-Small 与 Medium 上，AgentRunbook-C 达到约 74.9% 和 70.1% accuracy，但查询延迟仍约 108–140 秒。它明确把准确率和延迟放在同一 Pareto 轴上，适合检查“高分是否由不可接受的查询成本换来”。
- 遗忘边界。该 benchmark 主要考察环境经验的保留和调用，没有显式的删除、撤回偏好或隐私擦除任务。它可补充长期 agent 记忆的 session 深度和延迟测量，不能代替选择性遗忘安全审计。

### 8. Zhang、Cao、Zheng 与 Xiong（2026），*MemCut: Every Secret Leaves a Trail in the Long-Term Memory of LLM Agents*

- 原始页面：[arXiv 论文页](https://arxiv.org/abs/2610.21405)；[arXiv 开放 PDF](https://arxiv.org/pdf/2610.21405)。
- 设计。MemCut 为用户请求删除敏感信息设置 456 个手工 secrets，并在长历史中标注完整证据轨迹，包括从未直接说出 secret 但能推导它的消息。Native recovery 测试系统按自身检索后能否恢复 secret。Residual recovery 直接把仍存活且可追溯的对象交给 reader，测试删除后的残留可恢复性。
- 预算和结果。论文比较三种删除基线、五种 memory design 和四个 LLM。删除 disclosure 会显著降低 native recovery，但 residual recovery 下降较少。对 20 个 retrieval candidates 额外删除 10 个 turns 后，仍有 39%–76% residual recovery。固定预算下扩大候选池比只删除原始候选更能降低 residual recovery，表明候选覆盖是删除基线的瓶颈。
- 评价边界。MemCut 关注秘密恢复和删除残留，尚不覆盖关键约束保留、撤回偏好行为解耦或低价值记忆清理。它适合作为 MEMFORGET 的隐私擦除补充，尤其用于区分“检索没返回”与“派生记忆中已不可恢复”。

### 9. Alqithami（2025），*Forgetful but Faithful: A Cognitive Memory Architecture and Benchmark for Privacy-Aware Generative Agents*

- 原始页面：[arXiv 论文页](https://arxiv.org/abs/2512.12856)；[arXiv 开放 PDF](https://arxiv.org/pdf/2512.12856)。
- FiFA 设计。论文提出 Memory-Aware Retention Schema（MaRS），将 episodic、semantic、social 和 task memory 组织为带 provenance、sensitivity、token weight 的节点图，并比较 FIFO、LRU、Priority Decay、Reflection-Summary、Random-Drop 与 Hybrid 六种策略。FiFA 在多 agent 模拟中同时评估 narrative coherence、goal completion、social recall accuracy、privacy preservation 和 cost efficiency。
- 同预算设置。实验是六种策略 × 五种预算 × 十个随机种子，共 300 runs。内存预算覆盖 2K、4K、8K、16K、32K tokens。论文建议在固定 budget 改策略和固定策略改 budget 两种方向都做对照，并记录 token-cost per hour 与 latency per step。摘要报告 Hybrid composite score 约 0.911，但论文细节显示 composite 权重和机会归一化定义会明显影响策略排名。
- 边界与复现警告。FiFA 是模拟 agent 的 retention-policy benchmark，覆盖隐私、连贯性、任务进度和成本，未像 MEMFORGET 那样分解 retrieval exposure、间接泄露、撤回偏好行为残留和局部目标删除。FiFA 还依赖 rubricized LLM judge 与设定好的预算网格，不能把 composite score 当作跨 benchmark 的统一遗忘率。复现应报告每项指标、预算、judge 版本、机会数、原始泄露率和 composite 权重。
### 10. Zhou 等（2026），*TimlMemBench: A Diagnostic Benchmark for Governed Use of Long-Term Memory in Dialogue Agents*

- 原始页面：[ACL Anthology 论文页](https://aclanthology.org/2026.findings-emnlp.507/)；[ACL 开放 PDF](https://aclanthology.org/2026.findings-emnlp.507.pdf)；[DOI](https://doi.org/10.18653/2026.findings-emnlp.507)。
- 设计。TimlMemBench 从经过审查的原始 session 出发，把派生 memory asset 锚定回源证据。当前包包含 208 个中英文样本、1,566 个 session、1,715 个问题和 1,821 个 governance 或 activation case。它并行提供 canonical-pool LLM-QA control 与 raw-native evaluation。前者让系统在同一局部 memory pool 上比较，后者要求外部 memory 先摄取原始 session。
- 评价边界。实验显示 canonical-pool 的答案准确率较高，但 raw-native 在生命周期更新、范围边界、来源恢复、activation 和 restraint 上更不稳定。该设计可揭示“答案答对但没有遵守记忆治理”的问题。论文摘要未给出统一美元或 token budget，复现应补充每种系统的读写 token、调用数和检索返回上限。

## 二、名称相近但任务不同

### Memoria（Park 与 Bak，ICML 2024）

- 原始页面：[PMLR 论文页](https://proceedings.mlr.press/v235/park24a.html)；[arXiv 论文页](https://arxiv.org/abs/2310.03052)；[OpenReview PDF](https://openreview.net/pdf?id=yTz0u4B8ug)。
- Memoria 是外部记忆架构，不是个性化 agent 的删除 benchmark。它把 working、short-term 和 long-term memory 组织成带权 engram 图，并用 displacement 和 trace decay 实现遗忘。论文在 sorting、Wikitext-103、PG-19、Enwik8 和 Hyperpartisan 上比较 accuracy、perplexity、bits-per-character、F1 与 accuracy。排序序列长度为 1K–32K，语言模型 Wikitext-103 与 PG-19 的 segment/memory length 为 150，Enwik8 为 512。其选择性保存结论是“重要旧信息可以被保留”，并不等于对用户删除请求、隐私泄露或行为残留提供保证。
- 公平性限制。Memoria 的 memory length、短期容量、检索 engram 数和搜索深度由架构超参决定。与 token-level RAG 或 agent memory 比较时，必须把可存储 engram 数、每步检索量、总处理 token 和训练/推理成本分开报告。

### MemoRa（Polowczyk 等，2025）

- 原始页面：[arXiv 论文页](https://arxiv.org/abs/2510.03263)；[arXiv 开放 PDF](https://arxiv.org/pdf/2510.03263)。
- MemoRa 是针对扩散模型 machine unlearning 的 Memory Self-Regeneration 任务。它用少量参考图、DDIM inversion 和 LoRA 重新激活已被 unlearn 的概念，报告短期遗忘可以快速恢复，而长期遗忘更难恢复。指标包括概念恢复、FID、CLIP 相似度和对象检测等。它研究参数化模型中的残留知识，不是对话 agent 的长期外部记忆删除。其限制是显著依赖模型访问、参考样本和 LoRA 训练预算，因此不能直接当作 MEMFORGET 或 Memora 的替代 benchmark。

## 三、同预算比较的最小记录表

| benchmark | 主要指标 | 历史或返回上下文上限 | 必须冻结的额外预算 | 不能直接推出的结论 |
|---|---|---|---|---|
| MEMFORGET | FAMA、ER、RL、RI、BD、DA、HA、DHG、CFF、TSR、TF、NR | agent 主实验 top-k=30，消融 k=5–30。全上下文上限 200K tokens | top-k、返回 token、检索侧删除、答案模型、截断规则 | 低泄漏可能只是召回不足，答案拒答不证明存储清除 |
| Memora | FAMA，按 remembering、reasoning、recommending 与周/月/季度汇总 | 周/月/季度平均 155/615/1,991 sessions 每 persona | backbone、读写调用数、回答 token、每问题检索 token、judge 预算 | FAMA 适合遗忘质量，不单独代表成本或部署吞吐 |
| LongMemEval | QA accuracy、recall@k | S 约 115K，M 约 1.5M tokens | indexing、retrieval、reading token，top-k，生成长度 | 知识更新正确不等于删除和隐私擦除正确 |
| MemoryAgentBench | Accuracy、Recall@k、F1、延迟和成本 | 选择性遗忘平均约 262K tokens。compute-matched 设 4K/40K/100K+ | 总处理 token、forward 次数、RAG top-k、agentic 调用数 | prompt overwrite 的小幅提升不等于真正遗忘 |
| MemBench | accuracy、recall、capacity、temporal efficiency | 约 10K 与 100K token 子集 | read/write 秒数、memory capacity、噪声比例、backbone | 结构化 profile 结果不覆盖开放式长期叙事 |
| LME-V2 | answer accuracy、query latency | 25M–115M 历史，返回 context 截断至 200K | reader、controller、工具调用、延迟、返回 token | 环境经验保留不等于用户数据删除 |
| MemCut | native recovery、residual recovery | 固定 candidate pool 和删除 turns 的消融 | 候选池大小、删除 turns、reader 输入对象数 | native recovery 下降不代表派生记忆不可恢复 |
| FiFA | narrative coherence、goal completion、social recall、privacy preservation、cost efficiency | 2K–32K token memory budgets | policy、budget、seed、judge、token-cost/hour、latency/step | composite 依赖权重和机会归一化，不能当统一遗忘率 |
| TimlMemBench | canonical-pool 与 raw-native 的治理/激活表现 | 208 samples，1,566 sessions，1,715 questions | 同一局部 pool、原始摄取 token、读写调用、治理 case 数 | 答案准确率高不等于生命周期和权限边界正确 |

## 四、给长期记忆实验的结论

1. 选择性遗忘至少要分开测四条路径。第一条是删除目标是否仍被返回。第二条是最终答案是否泄露或间接重构。第三条是撤回偏好是否继续影响行为。第四条是邻近事实和关键约束是否被误删。
2. 预算公平不能只写“同一个模型”。至少要固定 backbone、历史总 token、每问题返回 token、top-k、写入和读取调用数、答案最大输出、检索侧删除策略、缓存价格假设和延迟测量范围。对 agentic memory 还要记录工具调用和中间生成 token。
3. 长度扩大时应同时报告有效召回与泄漏。MEMFORGET 的 top-k 消融、MemoryAgentBench 的 4K/40K/100K+ compute-matched 设置，以及 LME-V2 的 accuracy–latency 轴都说明只报准确率会把预算收益误写成记忆能力。
4. benchmark 的答案 judge、人工校验、时间线和原始证据锚点要单独审计。Memora 的 FAMA、MEMFORGET 的 retrieval–answer 联合分类、MemCut 的 residual recovery 和 TimlMemBench 的 raw-native 对照共同表明，最终回答是长期记忆系统的一层结果，不是遗忘状态本身。






## lit08.md

# lit08：个体行为模型恢复、人格稳定性与跨任务留出

核验日期：2027-01-01

本卡只收录原始研究或原始论文页面，不把代码仓库当作证据来源。需要区分三种问题。

1. **恢复**　生成器真值已知时，拟合能否找回参数或模型。它是可辨识性和实现正确性的必要检查，不能证明该模型就是人的真实机制。
2. **稳定性**　同一个人的行为分布或参数在时间、情境和测量方法改变后是否保持。人格水平、状态波动、情境反应和任务策略应分别报告。
3. **跨任务留出**　只用同一个人的源任务数据，预测其目标任务行为，并把目标任务行为留到评估时。按试次随机切分会把同一个人的目标信息泄漏到训练集，不能替代按人留出。

## 原始页面和研究设计

### 1. Dezfouli et al. 2019，*Disentangled behavioural representations*

- 原始页面：[NeurIPS 2019 论文页](https://proceedings.neurips.cc/paper_files/paper/2019/hash/e077e1a544eec4f0307cf5c3c721d944-Abstract.html)，[开放 PDF](https://proceedings.neurips.cc/paper_files/paper/2019/file/e077e1a544eec4f0307cf5c3c721d944-Paper.pdf)。
- **模型。** 编码器把一个人的动作—奖励序列压成低维向量，解码器再生成该人的 RNN 决策网络参数。重构损失之外，作者加入分布解耦和分离损失，使不同潜变量尽量对应不同的行为因素。
- **真值恢复。** 研究先生成 1,500 个两臂 bandit 代理，每个代理 150 个动作，生成参数是奖励敏感度/逆温度 `β` 和无论奖励与否都重复上一动作的坚持参数 `κ`。其中 30% 代理留作训练停止判断。潜变量与已知 `β`、`κ` 的关系在加入分离损失后可解释，去掉该损失后两个维度混合。
- **真人数据。** BD 数据集含 34 名抑郁患者、33 名双相障碍患者和 34 名匹配健康对照。每人完成 12 个不同奖励概率的 bandit block，共 1,212 条序列。每人的 8 条序列用于训练，4 条用于选择训练停止点。不同序列的同一人潜表示距离小于不同人的距离，且双相组与健康组在一个潜维度上有组间差异。
- **能支持的结论。** 在已知生成器的合成数据上，模型可以恢复与行为相关的低维表示。在同一 bandit 任务的不同 block 中，潜表示有一定个体一致性。
- **设计边界。** 30%代理只用于停止判断，不能被写成独立的最终泛化性能。BD 的 8/4 切分把 4 条序列用于选择训练停止点，研究没有把它当作跨任务目标行为留出，也没有外部人格量表。潜维度与 `β` 或 `κ` 的对应关系依赖生成器、奖励结构和分离损失，不能直接命名为人格维度。

### 2. Robinson & Steyvers 2023，*Linking computational models of two core tasks of cognitive control*

- 原始页面：[PubMed](https://pubmed.ncbi.nlm.nih.gov/36227284/)，[PMC全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10257386/)，[DOI](https://doi.org/10.1037/rev0000395)。
- **模型恢复。** 作者先对 Eriksen flanker 和 task-switching 的证据累积模型做参数恢复模拟，再拟合真实数据。恢复图比较生成参数和估计参数，确认关键认知控制参数在设定范围内可找回。
- **个体与跨任务设计。** 数据来自 Lumosity 的 495 名用户，每人两项任务均至少完成 60 个 session，约 3,600 个 trial/任务。作者分别拟合每个人在两个任务中的模型，然后把同一人的 flanker 参数替换进其 task-switching 模型，和把别人的参数随机替换进去比较。模型同时拟合选择和反应时，主要指标是目标任务预测对数似然。保留身份的全认知控制模型在两项预测中表现最好，说明两个任务含有可迁移的控制差异。
- **能支持的结论。** 参数恢复提供了“模型在自身生成数据上可辨识”的必要证据。保留同一人的参数比跨人置换更能预测目标任务，支持两种任务之间存在部分共享的个体差异。
- **设计边界。** 目标任务的参数是用该任务的完整数据拟合后再替换，因而不是严格的“源任务训练、目标任务完全未见”的部署式留出。用户在在线训练平台长期练习，不能外推到一次性实验或自然行为。研究也没有 Big Five 或其他人格效度，不能把共享控制参数称为人格稳定性。

### 3. Fleeson 2001，*Toward a Structure- and Process-Integrated View of Personality: Traits as Density Distributions of States*

- 原始页面：[PubMed](https://pubmed.ncbi.nlm.nih.gov/11414368/)，[开放 PDF](https://personality-project.org/revelle/syllabi/classreadings/fleeson.2001.pdf)，[DOI](https://doi.org/10.1037/0022-3514.80.6.1011)。
- **设计。** 三个经验取样研究让学生在日常生活中多次报告 Big Five 相关行为状态。Study 1 为 46 人，每天 5 次、13 天。Study 2 为 29 人，每天 5 次、20 或 22 天，且先记忆统一的形容词定义。Study 3 为 30 人，每天 5 次、21 天，使用两极形容词并在取样前测量一般人格。
- **结果。** 单次状态在同一个人内变化很大，典型个体在日常生活中会表现出几乎所有水平的各特质。相比之下，行为分布的中心水平在随机半样本间几乎完全稳定，标准差、偏度和峰度也表现出一定的稳定个体差异。外向性的波动还与对时间线索的个体反应有关。
- **能支持的结论。** “人格有稳定部分”与“短期行为高度波动”可以同时成立。对动态模型，均值、离散度和情境反应应分开建模，单次状态不应当作固定人格参数。
- **设计边界。** 研究以学生自报、2–3 周日常行为为主，未检验跨任务目标预测，也未提供多年时间尺度的稳定性。统一定义和高频取样降低了部分测量误差，但不能代表所有年龄、文化和高风险行为。

### 4. Hampson & Goldberg 2006，*A First Large Cohort Study of Personality-Trait Stability Over the 40 Years Between Elementary School and Midlife*

- 原始页面：[PMC全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC2247365/)，[作者开放 PDF](https://projects.ori.org/lrg/PDFs_papers/Hampson%26Goldberg_2006_Stability_JPSP.pdf)，[DOI](https://doi.org/10.1037/0022-3514.91.4.763)。
- **设计。** Hawaii Personality and Health Cohort 将小学阶段的教师人格评定与约 40 年后的中年自评连接起来，样本为 799 人。研究还比较了儿童阶段 1–3 年重测与成年阶段重测的可靠性。
- **结果。** 儿童阶段短期重测相关约为 .22–.53，成年阶段约为 .70–.79。跨 40 年的秩次稳定性因特质而异，外向性约 .29、尽责性约 .25、开放性约 .16、宜人性约 .08、神经质接近 0。结果支持部分长期连续性，同时也显示特质和测量方法存在明显差异。
- **能支持的结论。** 人格秩次在长时间尺度上可以保留部分信息，但稳定性不是 1，也不是所有特质相同。长期模型需要同时允许稳定成分和发展、环境及测量变化。
- **设计边界。** 儿童由教师评定，中年主要由本人自评，测量方法不完全相同。长期间存在失访、选择性存活和队列文化效应。秩次稳定性不等于绝对水平不变，也不等于某次行为或某个任务参数能被 40 年后直接恢复。

### 5. Higashi 2026，*Predicting human decision-making across task conditions via individuality transfer*

- 原始页面：[eLife论文](https://elifesciences.org/articles/107163)，[PMC全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC12815462/)，[DOI](https://doi.org/10.7554/eLife.107163)。
- **MDP设计。** 81 名参与者同时完成 2-step 和 3-step MDP，每种条件 3 个 block、每个 block 50 个 episode。采用 leave-one-participant-out。每折用 80 人训练，剩余 1 人作为测试对象，训练对象内部再按 90%/10% 做更新与早停。EIDT 编码源条件动作序列得到个体潜表示，再由解码器产生目标条件的 task solver。比较对象包括群体平均 Q-learning 和用源条件拟合的个体 Q-learning。
- **MDP结果。** 2→3 与 3→2 的目标行为预测中，EIDT 的负对数似然和行为匹配率均优于个体 Q-learning。把一个人的潜表示用于预测另一个人时，潜空间距离越大，目标预测越差。该距离—性能关系说明潜表示至少携带了任务行为相似性。
- **MNIST设计。** 60 名参与者在四种条件下识别带噪数字，条件组合为 easy/difficult 与 speed/accuracy focus。研究对 12 个条件转移方向做 leave-one-participant-out，比较 EIDT 与直接在源条件训练的 task solver。
- **MNIST结果。** EIDT 在 12 个转移方向上都优于直接源条件基线，且可以再现部分个人的数字特异性错误模式。
- **能支持的结论。** 源条件行为可以在目标条件完全没有该人的目标试次时，改善同一人的目标行为预测。按人留出和跨条件转移比单纯同条件平均模型更接近“个体行为恢复”。
- **设计边界。** 两个主实验的源与目标是同一任务的不同条件，不能等同于跨学科或自然生活任务迁移。论文明确指出如果源和目标需要完全不同的认知功能，迁移可能失败。研究没有人格问卷、长期间隔重测或外部生活行为效度，因此 EIDT 潜表示不是已验证的人格量表。

### 6. Asano et al. 2026，*Cross-Centaur: Modeling Individual Decision-Making Across Psychological Tasks with Language Models*

- 原始页面：[arXiv:2610.23157](https://arxiv.org/abs/2610.23157)。本卡只引用预印本原始页面，不引用代码托管页。
- **数据设计。** Cross-Psych-101 连接同一人的多个任务，共 601 名参与者完成收集，公开版本因 10 人选择不公开而含 591 人和 261,551 个有效决策。任务共 12 个，分为 Bandit、Tradeoff、Structure、Social 四类，每类 3 个任务。每人随机分配两个类别并完成每类 3 个任务，因而可以做同类任务和异类任务转移。
- **训练与留出。** Cross-Centaur 先用 Psych-101 行为数据得到 Centaur，再在 Cross-Psych-101 上微调。输入是源任务说明、同一人的源任务行为 transcript 和目标任务说明，损失只计算目标行为 token。主分析按人约 80%/20% 留出。另有 task-held-out，目标任务在训练中完全不出现，作为任务级泛化检查。
- **结果。** 交叉任务 NLL 在同类和异类转移上均优于 Qwen3-8B 基线与 Psych-101 微调模型。把源行为打乱到别的参与者，性能下降。移除源行为只保留目标任务说明也下降，说明增益依赖参与者对齐的源行为。任务完全留出时仍有改善，但增益较小。
- **能支持的结论。** 这是目前较清晰的“同一人的源任务行为预测其目标任务行为”原始设计之一，并同时检验了未见参与者和未见任务。源行为可以携带跨任务可复用的个体信息。
- **设计边界。** 参与者是英语流利的美国 Prolific 样本，任务是受控心理学决策，未覆盖真实生活、长期交互或多文化语境。每人只覆盖四类中的两类，不能把全任务矩阵当作每人都完成。模型在任务家族已见时的迁移强于完全未见任务，且隐藏状态 probing 仍是相关性证据，不能直接解释为稳定人格机制。论文还报告预测分布比人的分布更窄，说明模型可能压平少数和极端个体。

## 证据综合

### 恢复与人格必须分开

- 合成参数恢复只回答“在真值由同一模型生成时，估计程序能否找回真值”。应报告参数偏差、相关、置信区间覆盖、参数间 trade-off 和候选模型混淆矩阵。
- 真人数据中的低重测稳定性不能被恢复结果抵消。Schurr、Schaaf 等研究已经显示部分强化学习参数受练习、情绪和任务结构影响，Fleeson 的经验取样进一步说明状态波动本身可能是个体特征的一部分。
- “人格稳定”应至少包含跨时间秩次、个体平均状态、状态离散度和情境反应四个量。一次 bandit 或一次对话拟合出的参数只能先称为任务参数或行为倾向。

### 跨任务留出的最低要求

1. **按人切分。** 训练、验证和测试按 participant ID 切分，同一人不能在训练折和测试折同时出现。目标任务的任何行为试次都必须在表示估计完成后才揭示。
2. **源信息边界。** 测试人的表示只能由源任务动作、反馈和任务说明产生，不能读取目标任务历史、目标任务聚合统计或其未来标签。
3. **必要对照。** 至少有群体平均模型、目标说明-only、同人源行为、打乱身份源行为、同任务留出和任务完全留出。只有同人源行为优于打乱身份和目标-only，才支持个体信息，而不是任务先验或格式长度。
4. **恢复层。** 在正式真人数据之前用已知参数的模拟代理做参数恢复和模型恢复。模拟范围应覆盖真人拟合的全分布，不能只在容易恢复的狭窄区间报告高相关。
5. **稳定性层。** 同一人应有至少两次时间点和多种任务。使用层级动态模型分解个体基线、练习、情绪或上下文状态和随机误差。报告 ICC 或方差分解时要说明任务、间隔和参数。
6. **人格效度层。** 若要把潜表示解释为人格，须用未参与模型训练的外部人格测量或真实行为结果做增量效度检验，并比较任务特异模型和状态模型。潜空间可预测目标任务，不足以单独证明人格。

### 失败判据

- 只做 trial-level 随机切分，或把目标任务摘要提前用于表示估计，视为数据泄漏。
- 只报告合成参数恢复，不报告真人按人留出，不能声称个体模型可外推。
- 只报告跨任务平均准确率，不报告打乱身份、目标-only 和任务完全留出，不能区分个体信号与任务先验。
- 只报告人格问卷重测，不报告状态波动和情境反应，不能支持动态人格机制。
- 只报告潜变量与人格或诊断组均值的相关，不做外部验证、置信区间和多重比较控制，不能把潜变量命名为稳定人格。

## 对 DMPM 的直接采用建议

DMPM 的“个体模型恢复”应分成三个预注册阶段。第一阶段用已知生成器检验恢复，第二阶段用同一人的多周、多任务数据检验基线与状态分解，第三阶段做按人和按任务的双重留出。每次预测都保存源任务输入、目标任务是否已揭示、潜表示版本、模型输出和预算。主结果至少同时给出同任务留出、相近条件转移和完全任务留出。若只在相近条件转移中有增益，应把结论写成“条件内个体行为迁移”，不要写成“人格被恢复”。

