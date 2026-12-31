# R6-LIT02 记忆遗忘、恢复、来源监控与价值导向记忆

状态：PARTIAL。本文是文献与实验设计交接，不构成真人因果或人格机制证据。

## 核实的原始研究与综述

1. De Beuf, Moldoveanu & Otgaar (2026), systematic review/meta-analysis on intentional forgetting and false memories, DOI `10.1080/20445911.2025.2601687`. 27篇研究的方向不一致，44%显示遗忘增加错误记忆，26%显示减少，29%无关系，合并效应不支持“遗忘必然减少或增加错误记忆”。这要求DMPM把遗忘方向作为可检验条件，不把永久删除当成普遍优越。
   - https://doi.org/10.1080/20445911.2025.2601687
   - https://cris.maastrichtuniversity.nl/ws/portalfiles/portal/294246649/Zhang-2025-the-relationship-between-intentional-forgetting.pdf

2. Mattar & Daw (2018), Prioritized memory access, Nature Neuroscience, DOI `10.1038/s41593-018-0232-z`. 记忆调用可按未来任务价值排序。对DMPM应把读取估值和信任估值分开，记录读取后真实增量收益，而不是只用预测分数。
   - https://doi.org/10.1038/s41593-018-0232-z

3. Value-directed remembering综述（Behavioral Sciences 2025, 15, 1113）与价值导向编码研究。高价值项目的优势可来自自动编码、策略性选择和识别判断偏差，不能把“被优先调用”直接等同于“更可靠”。
   - https://www.mdpi.com/2076-328X/15/8/1113
   - https://link.springer.com/content/pdf/10.3758/s13421-024-01550-7.pdf

4. Filiz & Dobbins等价值与来源记忆研究。价值信息会与熟悉度/再认判断交互，低价值项目可能出现更保守判断。DMPM需要单独测 `source_gain`、`familiarity_bias` 和 `truth/source confusion`。
   - https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0322632
   - https://pmc.ncbi.nlm.nih.gov/articles/PMC11362491/

5. Context reactivation研究，JNeurosci 2024, DOI `10.1523/JNEUROSCI.2096-23.2024`。任务无关的情境变化可触发长期记忆重新进入工作记忆。相似但错误的情境也能提高错误再认，说明恢复需要情境匹配和来源核验。
   - https://pmc.ncbi.nlm.nih.gov/articles/PMC11376331/
   - https://www.sciencedirect.com/science/article/pii/S001002772200275X

6. Retrieval-induced forgetting 与抑制/来源监控研究。检索一个项目可能损害相关邻居项目，影响可能持久，也可能随情境恢复而改变。DMPM不能只报告目标记忆命中率，必须报告邻居保留和新知识学习。
   - https://doi.org/10.1037/0096-3445.131.1.116
   - https://pubmed.ncbi.nlm.nih.gov/42060405/

## 最终建议的四个标签

每个事件在每次决策后记录以下可反事实计算的标签：

- `read_gain`：读取该记忆相对同预算不读取的真实下游收益
- `source_gain`：读取来源和版本后，相对只读内容对真伪/来源判别的增益
- `collateral_cost`：读取、抑制或恢复导致相关邻居和新信息学习的损失
- `false_restore_cost`：错误恢复造成的行为损失、错误写回、人格参数漂移和后续污染

附加审计指标：`recovery_opportunity_recall`、`false_restore_rate`、`neighbor_retention`、`new_learning_utility`、`withdrawal_leakage`、`recompute_cost`、`delay_to_recovery`、`duration_mismatch`。

## 最终实验协议

1. 动作集合固定为 `probe_restore`、`temporary_restore`、`durable_restore`、`suppress`、`delete`。探针只返回来源/一致性/不确定性摘要，不能改变长期权重。
2. 在生成器、参与者、时间、来源四重留出上冻结阈值。测试集不得选择成本权重或恢复持续时间。所有策略共享逐人逐时随机数和同一读取预算。
3. 采用 `value × reliability × context_shift` 正交操纵，另加短暂噪声、真正变点、撤回后派生缓存和来源冲突。将环境变化与用户/人格变化分开生成。
4. 每个恢复动作记录持续时长、冷却期、后续学习损失和邻居保留。没有这些字段时结果只能是 `PARTIAL`。
5. 比较无记忆、近期反馈、长时记忆、等预算全读、在线Q、动作窗口、情境窗口、CVaR风险策略和DMPM策略。报告均值、CVaR 0.05/0.10/0.20、最差10%、受损人数、服务覆盖率和读取成本。
6. 若没有真人纵向同意数据、真实撤回请求、模型回执和外部留出，标记 `synthetic_only/PARTIAL`。缺少撤回级联、缓存/摘要/工具/参数四通路审计时标记 `BLOCKED`。

## 可证伪预测

- 遗忘不会在所有情境减少错误记忆。其方向取决于来源可靠性、相似情境和邻居关联。该预测直接对应2026元分析的混合结果。
- 只按预测收益选记忆会高估价值。加入来源核验和 `false_restore_cost` 后，risk-sensitive策略应减少最差个体损失，但可能降低覆盖率。
- 恢复探针若不改变长期权重，应在高不确定性、低读取预算下优于直接持久恢复。若仍不优于无记忆或全读，说明估值标签与动作目标不一致。
- 价值优先调用提高命中率时，来源混淆和熟悉度偏差可能同步上升。必须报告 source gain 和 false recall，而不能只报告 log-loss。

## 证据边界

这些研究支持“记忆调用具有价值、遗忘可能保护也可能损害学习、恢复必须受情境和来源约束”的实验假设。它们不证明DMPM已形成真人人格、意识或神经等价物。DMPM当前真人纵向、因果撤回、真实参数更新和生产并发证据继续标为 `BLOCKED`，合成结果继续标为 `PARTIAL`。

