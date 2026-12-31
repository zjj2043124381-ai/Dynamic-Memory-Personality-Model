# R6 文献核验：动态记忆、风险敏感学习与 test-time learning

状态：PARTIAL。本文献核验只支持实验设计和可证伪命题，不支持人格因果、意识或真人泛化结论。

## 1. Titans 与测试时可写记忆

Behrouz、Zhong、Mirrokni 的 Titans 论文将神经长期记忆与短期注意力分开，并让记忆模块在测试时学习历史上下文。论文报告其在语言、常识、基因组和时间序列任务上相对若干 Transformer/线性循环基线的优势，同时强调长上下文扩展。原始来源：https://arxiv.org/abs/2501.00663

对 DMPM 的可检验借鉴

- 把稳定习惯、情境经验、近期证据分成独立状态，禁止把一次读取同时当作写入和恢复。
- 记录每次更新的梯度/增量、门控、来源和版本，区分测试时学习与检索。
- 用同键冲突、环境转移、撤回后派生残留和长序列稳定性四类压力测试。
- 比较固定容量、固定读取预算下的 full-read、online-Q、窗口和动态策略。

失败判据

- 测试时更新在 held-out 人员或时间段反而提高错误记忆参与率。
- 撤回后摘要、工具状态或参数代理仍可恢复目标信息。
- 只在同一生成器有效，跨生成器不重拟合即反转。

## 2. Gated DeltaNet 与门控写回

NVIDIA 的 Gated DeltaNet 提供了公开实现。其核心启发是用衰减门和定向 delta replacement 控制状态写入，而非每个事件等量覆盖。官方实现与论文链接：https://github.com/NVlabs/GatedDeltaNet ，https://arxiv.org/abs/2412.06464

DMPM 实验要求

- 将写入门拆为 retain、downweight、freeze、delete、restore-probe、temporary-restore、durable-restore。
- 将门控信号限制为当前可见上下文和已到达反馈，禁止读取 oracle 的真实变点或未来标签。
- 记录门控校准、冷却时间、恢复持续时长和邻居记忆保留率。

## 3. 风险敏感 RL 与 CVaR

Ni、Liu、Lai 的 ICML 2024 工作给出 CVaR reward-free RL 框架。其 CVaR-RF-UCRL 以风险容忍度 tau 为参数，并给出样本复杂度上界。原始来源：https://proceedings.mlr.press/v235/ni24c.html

DMPM 不应只报告均值损失。应同时报告

- mean loss 和 mean net value
- CVaR_0.05、CVaR_0.10、CVaR_0.20
- 最差 10% 个体、受损人数和服务覆盖率
- 读取成本、误遗忘损失、误恢复损失和恢复机会召回率

可证伪命题

- 风险限损只有在严格 participant×time×generator 留出后仍保持优势，才可称稳健。
- 若 risk-CVaR 只降低最差损失，却显著降低服务覆盖率，不能称净收益。
- 强基线必须有同预算、同调参预算、同随机事件和相同读取时序。

## 4. LongMemEval 的评测拆分

LongMemEval 评估信息抽取、多会话推理、时间推理、知识更新和 abstention，并把系统拆成 indexing、retrieval、reading 三阶段。论文使用 500 个问题，报告长期交互下的性能下降。原始来源：https://arxiv.org/abs/2410.10813

对 DMPM 的直接修正

- 读取估值不能替代索引和检索估值。
- 知识更新必须与撤回和邻居保留分开评估。
- abstention 是独立动作，不能把停读误报成遗忘成功。
- 每个指标都要按人、时间、来源和生成器留出。

## 5. 最终六轮可证伪实验命题

1. 在同预算和同随机事件下，动态策略相对 full-read 的优势必须在四生成器留一测试中保持，且均值、CVaR、最差个体和覆盖率不能互相冲突。
2. 读取估值、信任估值、写入估值和恢复估值分别训练，联合估值不能只在同一生成器的协议反事实上校准。
3. `probe_restore` 必须优于直接 durable restore，且误恢复率、恢复后新知识损失和恢复持续时间均有预先阈值。
4. 撤回必须在检索库、派生摘要、工具轨迹和参数代理四条路径全部通过后才可从 BLOCKED 升级。
5. 行为预测改善不能直接升级为持久人格识别。必须通过 person×task×source×time 留出、cross-fit mimicry、surface/style/content 负对照和跨生成器复核。
6. 多智能体协作只能在有固定模型/提示/版本、原始回执、调度交错、judge transcript 和真实成本账本时讨论真实协作。合成投票仍是 PARTIAL。

## 6. 当前证据边界

- Titans、Gated DeltaNet 和 LongMemEval 支持架构与评测设计参考。
- CVaR 文献支持风险敏感目标和最差个体指标，不证明 DMPM 策略优越。
- 本项目当前合成结果显示 full-read、online-Q、无记忆和风险策略各自在不同生成器占优。动态暂停/恢复在多轮实验中经常失败。
- CaSiNo 只能做观察型对话分组留出，不能支持真人纵向、因果撤回或人格形成结论。
- 所有真人、因果、真实API并发、Rust双实现和持久人格结论继续保持 PARTIAL/BLOCKED。

