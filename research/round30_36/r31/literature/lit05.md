# R31 文献 5/5：人格与行为外部泛化、状态—特质、多模态和模型恢复

- 轮次：R31
- 证据状态：`PARTIAL`
- 发布门：`BLOCKED`
- 联网核验：2027-01-01 UTC

本文件只整理可追溯的一手研究和公开数据页。文献中的预测结果不能写成 DMPM 的结果。R31 本地实验使用合成事件或固定公开档案，缺少真实纵向人格量表、独立被试队列、真实硬件计时和可证明的持久删除，因此本轮保持 `PARTIAL/BLOCKED`。

## 1. 本轮本地证据边界

R31 exp01 是 32 个合成人员、每人 96 个事件的成本与在线适应压力测试。exp02 使用固定 CaSiNo 档案做说话人泄漏审计，exp06 比较 stable、reversal 和 transient-noise 的恢复探针。没有新参与者队列，不能称为真人外部泛化。

这些输出可以检查事件账本、同一合成序列上的策略差异、固定档案的说话人隔离或恢复探针。它们不能证明真实人格形成、跨人因果泛化、跨设备泛化，也不能证明删除后模型参数、摘要、缓存、WAL 和快照没有残留。

## 2. 人格与行为的外部泛化

### Centaur 和 Psych-101

Binz et al., *A foundation model to predict and capture human cognition*，原始论文见 [Nature](https://www.nature.com/articles/s41586-025-09215-4)，预印本见 [arXiv:2410.20268](https://arxiv.org/abs/2410.20268)。Psych-101 汇集 160 个心理实验、60,092 名参与者、10,681,650 次逐试选择。作者将参与者按实验分为训练和留出，报告了留出参与者、未见 cover story、结构修改和新领域的行为预测。

样本边界必须保留。这里的终点是心理实验中的逐试行为，不是人格量表，也不是长期自传记忆。模型的跨实验优势不能直接证明 DMPM 的人格机制。可迁移设计是 `held-out-person`、`held-out-experiment` 和 `seen-person/future` 分开报告。测试人的历史、派生摘要、归一化统计和阈值不能进入新人的调参过程。

### GLOBEM 的跨数据集警示

Xu et al., *GLOBEM: Cross-Dataset Generalization of Longitudinal Human Behavior Modeling*，原始论文见 [IMWUT PDF](https://homes.cs.washington.edu/~althoff/docs/globem_imwut.pdf)，数据集论文见 [arXiv:2211.02733](https://arxiv.org/abs/2211.02733)，代码见 [UW-EXP/GLOBEM](https://github.com/UW-EXP/GLOBEM)。四个 institute-year 数据集覆盖 705 person-years 和 497 名独立用户。论文报告跨数据集时许多方法接近多数类基线，用户差异和群体差异是主要困难。

GLOBEM 数据入口是 [PhysioNet GLOBEM v1.1](https://physionet.org/content/globem/1.1/)。该资源需要 credentialed access、培训和数据使用协议。代码仓库的 Apache-2.0 不能替代数据许可。DMPM 若未保存凭据、DUA、版本、哈希和访问日志，不得导入 GLOBEM 原始文件。可先用字段映射和合成夹具测试接口。

### CaSiNo 的说话人级行为夹具

Chawla et al., *CaSiNo: A Corpus of Campsite Negotiation Dialogues for Automatic Negotiation Systems*，见 [ACL Anthology](https://aclanthology.org/2021.naacl-main.254/) 和 [作者仓库](https://github.com/kushalchawla/CaSiNo)。数据包含 1,030 段谈判对话、846 名说话人和 14,297 条发言。说话人带自报 SVO、Big Five、人口统计和谈判结果元数据。仓库显示 [CC BY 4.0](https://github.com/kushalchawla/CaSiNo/blob/main/LICENSE)，但第三方文件、平台条款和重识别风险仍需审计。

CaSiNo 的正确切分单位是说话人图的连通分量。按对话随机切分会把同一说话人的语言风格、人格元数据或摘要泄漏到测试。Big Five 是一次自报分数，适合观察型元数据预测，不能证明谈判期间的人格变化或长期特质稳定性。当前档案若仅有一组固定对话，结论仍是观察性逐人留出。

### 被推断人格和传统人格量表的差异

*Inferred vs traditional personality assessment* 的综述和再分析见 [arXiv:2103.09632](https://arxiv.org/abs/2103.09632)。作者指出，数字文本模型推断的特质在时间稳定性、维度结构和外部效标关系上可能不同于自报量表，跨训练域性能会下降。该结果支持把行为预测、状态识别、表观人格和自报特质分别计分，不能把预测标签当作量表真值。

### 样本边界汇总

|来源|样本边界|终点|不可外推项|
|---|---|---|---|
|Centaur/Psych-101|160 个实验，60,092 名参与者，10,681,650 次选择|逐试行为|不能当作人格量表或长期自传记忆|
|GLOBEM|705 person-years，497 名用户，四个 institute-year 数据集|手机/可穿戴行为与 EMA|不能绕过 PhysioNet 凭据、DUA 和训练要求|
|CaSiNo|1,030 段对话，846 名说话人，14,297 条发言|谈判行为、一次自报 SVO/Big Five|闭域观察数据不能证明纵向人格变化|
|Fleeson|三项研究，2–3 周、每天多次状态报告|Big-Five 相关行为状态分布|短期状态采样不能证明持久记忆机制|
|ChaLearn 与 Kampman|约 10,000 个片段，超过 3,000 个 YouTube 视频|观察者评定的表观 Big Five|表观人格标签不能替代自评或跨设备人格特质|
## 3. 状态、特质与情境反应不能合并

Fleeson, *Toward a Structure- and Process-Integrated View of Personality*，原始论文见 [DOI](https://doi.org/10.1037/0022-3514.80.6.1011)，可读版本见 [PDF](https://personality-project.org/revelle/syllabi/classreadings/fleeson.2001.pdf)。三项 experience-sampling 研究在日常生活中连续 2–3 周、每天多次测量 Big-Five 相关行为状态。论文显示单次状态的个体内变异很高，而个人状态分布的中心趋势和部分变异参数具有稳定个体差异。

Fleeson and Gallagher, *The implications of Big Five standing for the distribution of trait manifestation in behavior*，见 [DOI](https://doi.org/10.1037/a0016909)，综合 15 项 experience-sampling 研究，每项通常 12–63 人，合计接近 500 人和约 20,000 次报告。该综述的样本是短期密集状态报告，不是数年持久记忆系统。

DMPM 的标签合同应至少拆成三层。第一层是未来事件的行为预测。第二层是当前时点状态或情境反应。第三层是跨时间的个人状态分布或特质量表。一次行为预测改进不能自动写成持久人格识别改进。按人留出时，状态均值、标准差、情境反应系数和量表可靠度都应在训练截止点重新估计。

## 4. 多模态人格研究的样本和标签边界

ChaLearn LAP First Impressions 的官方数据页见 [ChaLearn](https://chalearnlap.cvc.uab.es/dataset/24/description/)，挑战论文见 [Ponce-López et al. 2016](https://vponcelo.github.io/doc/ECCVW2016_LAP.pdf)。数据包含约 10,000 个约 15 秒视频片段，来源是超过 3,000 个英语 YouTube 视频，并按约 3:1:1 划分训练、验证和测试。标签是 Mechanical Turk 观察者对视频中可见的 Big Five 表观人格判断，不能当作被摄者自评特质。YouTube 来源和挑战再分发条款必须在本地导入前重新核验。

Kampman et al., *Investigating Audio, Visual, and Text Fusion Methods for End-to-End Automatic Personality Prediction*，见 [ACL 2018](https://aclanthology.org/P18-2096/)。该研究用同一短视频基准比较音频、视觉和转写文本，三模态融合比单一模态更好。它支持做 text-only、audio-only、video-only 和融合消融，却不能说明融合表示等于真实人格本体。短片段的观察者标签还混入外观、语音、语言、场景和录制条件。

多模态留出至少需要两种切法。其一是按人整组留出，保证同一人的音频、视频和文本不跨集合。其二是按数据集或任务留出，测试设备、文化、场景和压缩变化。每个模态必须记录缺失机制、采样时长、设备、转写版本和预处理哈希。任何把同一视频切成训练和测试片段的做法都不能支持逐人泛化。

## 5. 参数恢复与模型恢复先于机制解释

Wilson and Collins, *Ten simple rules for the computational modeling of behavioral data*，见 [eLife](https://elifesciences.org/articles/49547) 和 [DOI](https://doi.org/10.7554/eLife.49547)。原始研究要求先用已知参数生成数据，再拟合并比较真值与估计值。多个候选模型还应互相生成、互相拟合，输出模型恢复混淆矩阵和按先验反演的生成模型概率。恢复能力取决于参数区间、噪声、试次数、拟合器和比较准则。

DMPM 的最小恢复矩阵应覆盖全读、无读、随机同预算、动态门、奖励 Q、变点 Q、动作窗口和情境窗口。每个模型在与真实拟合范围相符的参数网格上生成独立序列。报告参数偏差、模型混淆矩阵、不可区分区间和按人最差恢复结果。如果两个机制在当前事件长度和噪声下不可恢复，外部预测略优不能支持其中一个机制的心理解释。

模型恢复还要与真实外部留出分开。前者检验模拟器和拟合器能否辨认已知生成机制，后者检验新人与新域上的预测。两者都通过才可讨论结构性解释。只做训练集内拟合、只比较平均损失或只给一个最优 seed 都不足以升级证据。

## 6. 统一的 DMPM 外部验证协议

1. 预先冻结 `person_key`、来源、时间、模态、事件版本、撤回状态和 split。新人的任何历史和派生缓存都不得进入训练或阈值选择。
2. 至少设 `held-out-person`、`held-out-dataset`、`held-out-task`、`future-window` 和 `reversal` 五种条件。测试时适应单独标注，不能与新人的零适应分数合并。
3. 将读取、候选扫描、排序、估值、写入、序列化、队列等待、恢复探针和删除检查计入同一预算。charged-cost padding 不能替代 wall-clock 和硬件计时。
4. 逐人报告 log-loss 或 NLL、MAE、覆盖率、最差 10% 人员、CVaR、误遗忘、误恢复、错过恢复窗口和恢复延迟。人格量表按维度报告，不能合并成一个平均标签。
5. 多模态消融必须使用同一人员集合、事件顺序、seed、预处理、调参次数和总预算。音视频文本标签与自报量表分开报告。
6. 公开数据先记录许可、版本、哈希、凭据和本地路径。受限数据缺少 DUA 或训练证明时保持 `BLOCKED`。上游再分发条款不清时只保存字段映射和聚合结果。
7. 运行后对摘要、embedding、索引、缓存、WAL、快照和参数做重启恢复和残留探针。Python 规范化摘要不等于 Rust 双实现或物理擦除证据。

## 7. 结论

一手研究支持按人、按数据集和按任务的外部留出，也支持把人格拆成状态、个人状态分布、情境反应和特质量表。多模态融合可以增加预测信号，但标签经常是表观人格，且容易携带场景与设备偏差。参数恢复和模型恢复是把预测差异解释为记忆机制之前的前置条件。

这些研究没有证明 R31 的合成动态门已跨人泛化，也没有证明 CaSiNo 观察型留出等于纵向人格验证，更没有证明逻辑撤回实现了持久删除。R31 保持 `PARTIAL/BLOCKED`，直到真实外部参与者、独立状态与特质标签、同预算硬件证据、模型恢复矩阵、逐人尾部风险和持久化残留审计全部补齐。



