# Protocol and Test Plan

本文件记录下一轮可复现协议和测试草案。它不代表实验已经运行，也不把设计性结果写成验收通过。缺少逐人事件账本、冻结输入、运行环境、预算和哈希时，状态保持 `BLOCKED`。

## 1. 严格 (2^3) 机制消融

因素为 `read_access`、`trust_weight`、`write_back`，共 8 个条件。不要复用 `simulation.py` 旧 `FACTORIAL` 三位，它们有不同语义。

需要锁定状态表示、调参预算、读取/核查/写回次数、成本、随机流和 split manifest。按 person、event_root、source_cluster、time、media 留出。建议文件和命令如下。

```text
dmpm/factorial_protocol.py
tests/test_factorial_protocol.py
python -B -m unittest tests.test_factorial_protocol
```

失败门包括条件缺失或重复、预算不等、seed 重叠、未来字段、事件根跨分区和 split hash 不一致。

## 2. 16 条件和四时间层

四个二元因素为习惯稳定/反转、环境稳定/反转、反馈短/长延迟、来源高/低可靠性。时间层为 early、change、late、recovery，共 64 个结果单元。

```text
dmpm/condition_grid.py
tests/test_condition_grid.py
python -B -m unittest tests.test_condition_grid
```

每格保存 condition_id、time_layer、seed、预算、输入和输出哈希、逐人结果及运行环境。缺格、重复 seed 或尾部门失败时保持 BLOCKED。

## 3. 估值网络标签

建议分别预测增量读取价值、误遗忘损害、误恢复损害和服务概率。

- 增量价值扣除读取、核查、写回成本和后续学习影响
- 误遗忘包括错失有用记忆、学习损失和恢复延迟
- 误恢复包括当前误判、后续污染、机会成本和持续时间
- 服务概率表示个体达到效用门且不超过损害上限的概率

标签只能使用决策时间之后固定窗口的同人、同事件根、同随机流反事实。建议测试。

```text
dmpm/value_labels.py
tests/test_value_labels.py
tests/test_service_head.py
python -B -m unittest tests.test_value_labels tests.test_service_head
```

应报告 Brier、ECE、可靠性曲线、Q25、最差个体和 CVaR95。

## 4. 同预算强基线

比较全读、始终恢复、旧三机制、动态 Q、动作窗口和情境窗口。所有方法共享状态表示、读取/核查/写回预算、调参候选数、随机流和人级留出。

```text
tests/test_baseline_budget.py
python -B -m unittest tests.test_baseline_budget
```

读取成本为零时，任何优势不能解释为节省读取成本。窗口长度只能在训练集冻结。

## 5. 事件谱系与撤回

不可变账本建议至少包含 event_id、person_id、event_root、source_id、version、parent_id、valid_from、valid_to、revoked、superseded、derivation_hash、feedback_delay 和 created_at。

```text
dmpm/event_ledger.py
tests/test_event_ledger_schema.py
tests/test_feedback_delay.py
tests/test_runtime_retraction.py
python -B -m unittest tests.test_event_ledger_schema tests.test_feedback_delay tests.test_runtime_retraction
```

撤回后检查 0、1、3、10 轮的派生摘要、候选缓存和向量索引。合法无依赖邻居应保留，重复撤回必须幂等。缺真实持久化和运行时原件时不能宣称部署安全。

## 6. 多智能体五臂设计

A 独立判断，B 共享无来源摘要，C 共享带来源版本证据，D 加撤回传播，E 顺序共识。每案六个代理先独立判断再共享，记录真值、六人错误向量、成本、分歧熵和撤回后 0/1/3/10 轮残留。

主指标为同案至少 4/6 代理共同错误概率。统计按案例、来源簇和时间层聚类重抽。

```text
tests/test_multiagent_joint_error.py
tests/test_retraction_residual.py
python -B -m unittest tests.test_multiagent_joint_error tests.test_retraction_residual
```

## 7. 行为预测和人格识别

行为预测与持久人格识别分别验收。人格识别必须使用跨时间、情境和媒介的独立锚点。日记、书籍和音视频先进行事件去重和改写簇标注，禁止同一事件跨训练和留出。

README 和主页应明确 synthetic、预设选择行为、无诊断、无意识证据和无多模态人格推断。

## 8. 复现门

```text
tests/test_repro_gate.py
python -B -m unittest tests.test_repro_gate
```

必须冻结代码提交、运行时、依赖、输入许可和哈希、seed ledger、预算、标准命令、双实现哈希和 24 格原件。隔离只读副本运行两次，结果需在预设容差内一致。任一材料缺失保持 BLOCKED。
