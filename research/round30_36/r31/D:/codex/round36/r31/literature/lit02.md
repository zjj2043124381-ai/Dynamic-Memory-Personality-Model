# R31 文献审查 02：外部逐人留出、行为与人格泛化、合法数据边界

- 轮次：R31
- 文献组：2/5
- 联网核验：2027-01-01 UTC
- 状态：**PARTIAL**
- 发布门：**BLOCKED**

本笔记只记录可追溯的外部文献和数据页证据，并把论文结果与 DMPM 本地结果分开。文献中的泛化数值不能直接写入 DMPM 结果表。当前 R31 本地实验使用固定未来的合成夹具，没有外部真人逐人留出。没有合法导入证明前，不导入受限数据，不重发布逐人文本或可回溯的元数据。

## 1. R31 本地证据边界

`D:\codex\round36\r31\experiments\exp01\exp01_strict_total_cost_r31.json` 报告了 32 个合成人员、`external_subjects=false`、`future_features_used=false`、`hardware_equal=false`、`wall_clock_equal=false`、`real_hardware_latency=false`、`raw_cost_comparable=false` 和 `rust_parity=false`。该结果属于同一合成实验线的连续压力轮次，不能算真人外部泛化或独立复制。

R31 的 exp04 只检验合成 SQLite 账本场景。该轮的测试通过不能推出物理擦除、跨平台持久化安全或 Rust 双实现一致。R31–R36 的统一持久化报告仍将 `rust_parity=false` 与 `physical_erasure=false` 保留为阻断项。

## 2. 一手来源核验

### 2.1 Centaur 与 Psych-101 支持行为预测的留出设计

原始来源：

- Binz et al., *A foundation model to predict and capture human cognition*, [Nature 页面](https://www.nature.com/articles/s41586-025-09215-4)。
- 预印本 [arXiv:2410.20268](https://arxiv.org/abs/2410.20268)。
- 作者公开的预印本全文 [arXiv HTML](https://ar5iv.labs.arxiv.org/html/2410.20268)。

论文摘要和正文说明 Psych-101 汇总 160 个心理实验，超过 60,000 名参与者和超过 10,000,000 次逐试选择。论文显式区分留出参与者和留出实验，并测试新 cover story、结构修改和新领域。它是“未见参与者行为预测”和“未见任务泛化”的直接方法参照。

对 DMPM 可复用的部分是严格按参与者分组的训练、校准和测试，以及另设已见参与者的时间前向测试。未见人测试不能接收该人的任何历史、身份、调参信息或派生摘要。已见人未来测试可以允许截止日前适应，但必须单独标为 `seen-person/future`，不能与 `new-person` 分数合并。

证据边界是 Psych-101 的逐人原始包、再分发许可和可重切分文件没有在本轮一手页面中得到可核验的自由下载证明。Centaur 的行为预测结果也不是长期自传记忆或人格形成证据。当前只能引用论文设计，不能将数据导入 DMPM。该路线保持 **BLOCKED**。

### 2.2 GLOBEM 支持跨人、跨年份和跨研究泛化，但原始数据受凭据控制

原始来源：

- 论文 [arXiv:2211.02733](https://arxiv.org/abs/2211.02733)。
- 官方代码和数据说明 [UW-EXP/GLOBEM](https://github.com/UW-EXP/GLOBEM)。
- 原始数据入口 [PhysioNet GLOBEM v1.1](https://physionet.org/content/globem/1.1/)。`License`、`DUA` 和训练入口分别见 [credentialing](https://physionet.org/settings/credentialing/)、[GLOBEM DUA](https://physionet.org/sign-dua/globem/1.1/) 与 [training](https://physionet.org/settings/training/)。
- 数据 DOI [10.13026/r9s1-s711](https://doi.org/10.13026/r9s1-s711)。

样本和结构来自论文与 PhysioNet 页面。四个数据集在 2018–2021 年采集，每年约 10 周，共 705 person-years 和 497 名独立参与者。四个数据集的参与者数为 155、218、137 和 195。数据包含手机和可穿戴特征、每周 EMA、pre/post survey 及参与者设备信息。PhysioNet 页面列出 `pid` 和日期索引的 SurveyData、FeatureData、ParticipantsInfoData，并说明只发布特征级数据来降低位置等敏感传感器的重识别风险。采集日期按周随机平移，但同一参与者内的时间顺序与星期信息保留。

论文和官方代码提供 leave-one-dataset-out 示例。论文还报告跨研究分布漂移，重叠用户的时间外任务相对容易。对于 DMPM，必须将跨研究、跨年份和按人留出分别报告。GLOBEM 的 `BFI10` 只在 pre 资料中测量，不能把它当作每个日期的真实人格状态。EMA 的情绪和压力标签也不能直接解释成持久人格。

许可核验结果很关键。GLOBEM GitHub 仓库的 Apache-2.0 说明适用于平台代码。PhysioNet 数据页标明原始文件是 credentialed resource，仅有完成凭据、CITI Data or Specimens Only Research training 并签署 PhysioNet Credentialed Health Data Use Agreement 1.5.0 的用户可以访问。该页面同时列出 PhysioNet Credentialed Health Data License 1.5.0。它不是无需申请即可自由再分发的开放数据集。当前工作树没有 DUA、凭据、访问日志或原始文件哈希，所以 GLOBEM 真人导入保持 **BLOCKED**。可先提交脱敏合成夹具、字段映射和导入接口。

### 2.3 CaSiNo 支持说话人级行为与自报人格元数据，但不是长期人格轨迹

原始来源：

- 论文页面 [ACL Anthology 2021.naacl-main.254](https://aclanthology.org/2021.naacl-main.254/)。
- 作者仓库 [kushalchawla/CaSiNo](https://github.com/kushalchawla/CaSiNo)，其 [LICENSE](https://github.com/kushalchawla/CaSiNo/blob/main/LICENSE) 页面显示 CC BY 4.0。
- ConvoKit 数据字典 [CaSiNo Corpus](https://www.convokit.cornell.edu/documentation/casino-corpus.html)。

作者仓库和 ConvoKit 说明 1,030 个谈判对话、846 名独立参与者和 14,297 条 utterances。每个说话人有自报人口统计、SVO 与 1–7 分 Big Five 分数。官方仓库还记录平均每段约 11.6 条 utterances，策略标注覆盖 396 个对话和 4,615 条 utterances。对话元数据包括偏好、谈判结果、满意度和 opponent likeness。

仓库页面显示 CC BY 4.0。使用时应保留作者、论文、许可证和来源链接，并逐项检查仓库中第三方文件和上游平台条款。公开仓库不等于可以重识别参与者。DMPM 只应在本地受控目录保存合法下载副本，GitHub 或交付包只放下载说明、版本、哈希、字段映射和聚合统计。

CaSiNo 的正确留出单位是 `speaker_id`，不是 `conversation_id`。同一说话人的所有对话、人格元数据、文本摘要和缓存必须进入同一 split。每段对话连接两个说话人。若按说话人构造训练图后出现 train/test 跨边，必须按连通分量切分，或删除跨边派生特征。若只随机切对话，会让同一个人的语言和人格元数据泄漏到测试。Big Five 是预调查单次自报分数，适合评估观察型人格元数据预测，不能证明人格随谈判发生了长期改变。当前项目尚未核验本地原始文件哈希和导入记录，因此 CaSiNo 路线为 **PARTIAL**。

### 2.4 Fleeson 说明状态、特质和情境反应不能合并成一个标签

原始来源：

- Fleeson, *Toward a Structure- and Process-Integrated View of Personality*, [DOI 10.1037/0022-3514.80.6.1011](https://doi.org/10.1037/0022-3514.80.6.1011)。
- 可读论文副本 [personality-project PDF](https://personality-project.org/revelle/syllabi/classreadings/fleeson.2001.pdf)。

该研究以三项 experience-sampling 研究观察日常状态，时间跨度约 2–3 周、每天多次。论文核心结论支持将一次状态、个人状态分布和情境反应性分开。它可以约束 DMPM 的标签设计，但不能证明数年记忆更新、临床机制或特定遗忘算法。

因此人格相关验收至少拆成三个终点。行为预测评估未来行为损失。状态识别评估当前状态。长期特质或状态分布评估跨时间的参数校准。单次行为准确率提高不能直接写成持久人格识别提高。

### 2.5 LongMemEval 是公开的长期记忆 benchmark，不是真人纵向人格数据

原始来源：

- 官方仓库 [xiaowu0162/LongMemEval](https://github.com/xiaowu0162/LongMemEval)，其 [LICENSE](https://github.com/xiaowu0162/LongMemEval/blob/main/LICENSE) 页面显示 MIT。
- 官方 README [LongMemEval README](https://github.com/xiaowu0162/LongMemEval/blob/main/README.md)。
- 清理版数据卡 [Hugging Face longmemeval-cleaned](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned)。
- 论文预印本 [arXiv:2410.10813](https://arxiv.org/abs/2410.10813)。

官方 README 说明 500 个问题，覆盖信息提取、多会话推理、知识更新、时间推理和 abstention 五类能力。数据格式为 500 个 evaluation instances，每个实例含 `question_id`、`question_type`、`question_date`、`haystack_session_ids`、带 `has_answer` 的证据 turn 和 `answer_session_ids`。S 版本约 115k tokens、约 40 个历史 session。M 版本约 500 个 session。oracle 文件只保留证据 session，不能与完整 haystack 分数合并。官方 README 还说明 retrieval 评价会跳过 30 个 abstention instances，因为这些问题没有真实证据位置。

官方仓库代码页面和 cleaned HF 数据卡均显示 MIT。README 的 custom-history 说明 filler sessions 来自 ShareGPT 和 UltraChat，另有基于背景事实的模拟用户 session。MIT 标识不能自动替代 ShareGPT、UltraChat 或其他上游材料的条款。重新分发前应保留来源清单、版本和哈希，并检查每个上游资产。当前 DMPM 可使用受控本地副本或小型脱敏 fixture，但不能将 LongMemEval 分数称为真人行为或人格泛化。该路线保持 **PARTIAL**。

LongMemEval 的防泄漏规则必须显式写入 manifest。`answer`、`answer_session_ids`、turn-level `has_answer`、oracle 文件和评测 judge 输出只能在最终评估阶段打开。策略调参只能使用训练问题的历史，不能把同一 `question_id` 的 session 分散到 train/test。应分别报告完整 haystack、oracle retrieval 和 abstention，不得用 oracle 结果替代完整历史结果。

## 3. 外部逐人留出协议

### 3.1 人员隔离

- 先建立全局 `person_key`，把原始 ID、说话人 ID、pid 和所有派生缓存归并到同一分组。
- train、calibration、test 三组的人员集合完全不交。哈希后的 ID 只能用于日志，映射表留在受控目录。
- CaSiNo 以说话人图的连通分量切分。单纯按对话随机切分不合格。
- GLOBEM 以 `pid` 全局切分。若一个人跨 DS1–DS4 出现，不能把不同数据集当成独立测试人。
- Psych-101 同时保留 held-out participant 和 held-out experiment 两种设计。两者分开计分。
- LongMemEval 以 `question_id` 分组，问题相关的证据、filler、缓存和调参结果都不能跨 split。

### 3.2 时间前向隔离

- 对已经出现在训练的人另设 `cutoff_time`。写入、阈值选择、归一化和估值训练只能读 cutoff 前记录。
- 测试人的完整历史只能在最终评估打开。若允许测试时适应，另报适应前和适应后，不能把适应收益冒充新人的泛化。
- GLOBEM 官方提供 participant-normalized 和 discretized 特征。若这些统计量由全周期数据计算，直接用于 cutoff 前预测可能包含未来信息。审计时应重新按 cutoff 计算，或将该列标为不可用于前向任务。
- BFI-10、post survey、谈判 outcome 和 satisfaction 属于标签或后验信息。除非预注册为输入，否则不能进入人格预测特征。

### 3.3 环境和研究留出

- 训练集内完成阈值和超参选择后，再打开一个完整 study-year 作为 external environment。
- 外部环境中若出现训练人员，优先按人员全局隔离，不能用 study 隔离掩盖身份重叠。
- GLOBEM 的 DS1–DS4 可以支持 leave-one-dataset-out。跨研究结果应与同人时间前向结果分开。
- CaSiNo 的谈判任务是单一闭域场景。它可以检验说话人级行为迁移和元数据泄漏，不能证明跨情境长期人格稳定。

## 4. 泄漏检查表

| 泄漏面 | 必须检查 | 失败判据 |
|---|---|---|
| 身份 | 训练、调参、测试的全局人员集合 | 同一人或其哈希别名跨集合 |
| 对话配对 | CaSiNo 两位说话人的连通分量 | 一段跨 split 对话的文本或结果进入派生特征 |
| 未来时间 | cutoff 后记录、post survey、future label | 归一化、缓存或标签读取 cutoff 后数据 |
| 人格标签 | CaSiNo Big Five、GLOBEM BFI-10 | 把单次自报分数当作每个时间点真值 |
| GLOBEM 归一化 | participant median、5–95 quantile、33/66 quantile | 统计量使用了测试期或未来日期 |
| LongMemEval gold | answer、answer_session_ids、has_answer、oracle | 调参或检索器读取证据标注 |
| 近重复文本 | 相同模板、同一对话摘要、镜像缓存 | 近重复跨 train/test 且未记录处理 |
| 选择和阈值 | seed、超参、成本权重和阈值 | 用最终 test 结果反复选策略 |
| 持久缓存 | 摘要、向量、索引、WAL、快照 | 删除测试对象后仍可恢复其内容 |

## 5. 统一评价与成本合同

行为预测至少报告逐人 log-loss 或 NLL、平均损失、最差 10% 人员、CVaR、受损人数比例和 95% 的按人 bootstrap 区间。人格元数据另报每个 Big Five 维度的 MAE、校准和跨时间稳定性。不要把行为预测、状态识别和特质识别压成一个平均分。

所有策略使用同一事件顺序、seed 集、总读取/写入/估值/序列化预算和调参次数。读取、候选扫描、重排、缓存命中和未命中、检测更新、恢复探针、写入、fsync、序列化和等待都计入预算。若只做 charged-cost padding，必须同时声明 wall-clock 和硬件成本仍未证明相等。

标签只由冻结的未来窗口生成。读取增量、信任增量、写入增量、误遗忘和误恢复都应在测试窗口打开前冻结。最终测试不能反复调阈值。报告全读、no-read、随机同预算、动态 Q、动作窗口、情境窗口和 DMPM 动态门的同一成本口径。

## 6. 数据使用矩阵

| 资源 | 规模和目标 | 公开状态与许可 | 适合的 split | 当前 DMPM 状态 |
|---|---|---|---|---|
| Psych-101 / Centaur | 160 个实验，60,000+ 人，10,000,000+ choices，行为预测 | 论文可核验。逐人原始包和再分发许可尚未核验 | held-out participant、held-out experiment | **BLOCKED** |
| GLOBEM | 705 person-years，497 unique users，四年手机/可穿戴行为与 EMA | PhysioNet credentialed access，DUA、CITI training 和 credential required。代码仓库 Apache-2.0 不等于数据开放 | pid、study-year、时间前向 | **BLOCKED** |
| CaSiNo | 1,030 dialogues，846 speakers，14,297 utterances，自报 SVO/Big Five | 作者仓库显示 CC BY 4.0。仍需保留署名并检查第三方和隐私边界 | speaker graph、conversation component、行为与人格终点分离 | **PARTIAL** |
| Fleeson | 数周、多次状态报告，人格状态分布研究 | 论文与 PDF 可读。不是可导入的 DMPM 人员数据包 | state、trait、context response 分层 | 仅方法参照 |
| LongMemEval | 500 questions，S 约 115k tokens，M 约 500 sessions | 官方代码和 cleaned HF 卡显示 MIT。ShareGPT/UltraChat filler 的上游条款仍需检查 | question-level，oracle 与 haystack 分离 | **PARTIAL** |

## 7. R31 结论和升级条件

R31 的合成结果不能证明真实外部逐人泛化，也不能证明行为预测提升会转化为人格预测提升。CaSiNo 可在合法本地副本上先做 speaker-level leakage audit。GLOBEM 在取得 PhysioNet 凭据、签署 DUA、完成训练并保存版本与文件哈希前保持 BLOCKED。LongMemEval 可作为记忆读写、知识更新和 abstention 的受控 benchmark，但必须保留 gold evidence 隔离和上游 filler 许可记录。Psych-101 只能作为论文级行为泛化参照。

只有以下证据全部具备，状态才可离开 PARTIAL/BLOCKED：

1. 合法访问记录、版本、哈希和数据使用条款。
2. 按人员、时间和研究环境冻结的 train/calibration/test manifest。
3. 预处理和归一化无未来泄漏的审计日志。
4. 按人损失、最差个体、CVaR、覆盖率和同时置信区间。
5. 同一总预算下的强基线和独立 replay。
6. 删除后摘要、向量、缓存、WAL、快照和参数残留的恢复测试。
7. Python 与实际 Rust 可执行实现的状态和哈希对照。

在上述证据完成前，任何“真人人格泛化”“跨人长期记忆胜过强基线”或“持久删除已验证”的表述都不成立。




