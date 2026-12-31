# R6 audit05 多智能体协议、相关错误与撤回限制审阅

状态：`PARTIAL`

## 核查范围

本审阅复核了以下隔离实验目录

- `r4/exp05` 固定 6 个代理、5 级相关错误、judge transcript 和四种协调模式
- `r4/exp10` 固定 6 个代理、600 个 item、30 个 source、5 种调度交错
- `r5/exp05` 固定协议、20 种确定性交错、1,800 条 judge transcript
- `r5/exp10` 固定协议、稳定 digest seed、最差代理指标和撤回指标

四个目录的测试均在各自工作目录中运行通过

- r4/exp05 `3/3`
- r4/exp10 `4/4`
- r5/exp05 `3/3`
- r5/exp10 `4/4`

## 结果核对

r4/exp10 的 150 个网格单元中，独立多数平均准确率约 `0.9341`，always-debate 约 `0.8843`，disagreement gate 约 `0.9017`，provenance gate 约 `0.9147`。always-debate 的协议成本为 3 个单位，独立多数为 0。合成撤回中 append-only 的撤回泄漏率为 `0.1367`，versioned provenance 为 `0.0383`，versioned retraction 为 `0`，但 lost-update 仍为 `0.02`。

r5/exp05 在 20 种交错下的平均准确率为独立多数 `0.9328`、always-debate `0.8865`、disagreement gate `0.9042`、provenance gate `0.9135`、stale-read guard `0.9157`。append-only 撤回泄漏率 `0.1383`，versioned provenance `0.0300`，cascade retraction `0.0033`。这些指标是合成协议值，不能当作真实模型协作或生产删除保证。

r5/exp10 使用稳定 digest seed，加入了 `worst_agent_accuracy` 和 `mean_agent_accuracy`，并复核救回、有害翻转、撤回泄漏、派生残留、丢失更新和成本字段。测试与结果文件可回读，但仍然是 `synthetic_only`。

## 证据边界

1. 代理输出是固定协议生成的标量或固定 transcript，不是六个真实模型的原始回执。
2. `cost_units` 是协议单位，不是 token、延迟或 API 账单。
3. scheduler trace 与 interleaving 是确定性重放，不是共享存储上的真实并发。
4. judge transcript 没有模型 ID、response ID、服务端时间、真实 token 用量或账单记录。
5. provenance、stale-read、lost-update 和撤回泄漏由合成夹具构造，不能外推到真实缓存、摘要、工具轨迹或参数回流。
6. 未有真人纵向数据、跨任务真人留出或人格因果干预，因此人格、意识和真实多智能体协作结论继续 `BLOCKED`。
7. 以上结果最多支持比较协议在合成压力下的相对行为，整体状态为 `PARTIAL`。

## 最小后续验证

真实验证必须固定六个模型版本与提示，保存原始回执和 response ID，记录服务端时间、token、延迟及账单。共享记忆需要版本化 DAG、读版本、写版本、撤回请求、派生缓存和参数快照。至少运行 20 种真实交错，并做 item/source 留出。缺少其中任一项时，不升级为 `PASS`。

## 哈希

- r4/exp05 results.json SHA256 `F40FF715293B91E03A3BC2D53A8DC59BA5E31D0C4E87D5CC43826C4653057F70`
- r4/exp10 results.json SHA256 `F40FF715293B91E03A3BC2D53A8DC59BA5E31D0C4E87D5CC43826C4653057F70`
- r5/exp05 results.json SHA256 `F40FF715293B91E03A3BC2D53A8DC59BA5E31D0C4E87D5CC43826C4653057F70`
- r5/exp10 results.json SHA256 `F40FF715293B91E03A3BC2D53A8DC59BA5E31D0C4E87D5CC43826C4653057F70`

本报告不修改主仓库，也不删除任何输入或原始数据。


