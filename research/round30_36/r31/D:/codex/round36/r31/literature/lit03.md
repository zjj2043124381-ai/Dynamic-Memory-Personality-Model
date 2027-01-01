# R31 文献 3/5：机器遗忘、持久化状态与恢复边界

- 轮次：R31
- 主题：机器遗忘、事件账本、派生索引、WAL/崩溃恢复和可审计擦除
- 文献核验：2027-01-01 UTC，以下链接指向论文、官方基准或作者/出版社原始页面
- 证据状态：`PARTIAL`
- 发布门：`BLOCKED`

本笔记把“读取器不再使用记录”“持久化副本被清除”和“统计探针检测不到残留”分开。R31 的本地持久化夹具只覆盖合成 SQLite 文件和软件级状态哈希。它不是模型参数遗忘、物理介质安全擦除或 Rust/Python 双实现证据。

## 1. 原始研究与可迁移方法

### SISA 的删除友好结构

Bourtoule 等提出 SISA（Sharded, Isolated, Sliced and Aggregated），通过分片和切片限制单条训练样本的影响范围，并将删除成本与受影响分片关联。论文原始页为 [https://arxiv.org/abs/1912.03817](https://arxiv.org/abs/1912.03817)。论文在 Purchase、SVHN 等任务报告删除加速，但结果依赖任务、分片方案和重训实现。

对 DMPM 的迁移是按 `person_id`、`source_id` 或时间片隔离事件，撤回后只重放受影响切片，再对未受影响状态做完整性校验。SISA 不能证明事件摘要、embedding、WAL、缓存或模型内部表示已被擦除，也不能把其图像任务速度外推为人格记忆的效用结论。

### MUSE 的六维验收

MUSE 基准原始论文为 [https://arxiv.org/abs/2407.06460](https://arxiv.org/abs/2407.06460)，官方基准页为 [https://muse-bench.github.io/](https://muse-bench.github.io/)。它分别检查逐字记忆、知识记忆、隐私泄漏、保留集效用、删除请求可扩展性和连续删除可持续性。对 DMPM，应将这六项落到事件直接回忆、关联事实、成员推断、保留人物损失、批量撤回耗时和连续撤回后的长期漂移。

MUSE 是模型级基准。它没有替代进程内对象、SQLite/WAL、索引、快照和异步队列扫描。因此本轮只能采用多层残留审计。

### ARIES 的持久化恢复原则

ARIES 论文原始 DOI 为 [https://doi.org/10.1145/128765.128770](https://doi.org/10.1145/128765.128770)，可读原始 PDF 由 Berkeley 课程镜像提供：[Aries2.pdf](https://people.eecs.berkeley.edu/~brewer/cs262/Aries2.pdf)。写前日志要求相关日志稳定写入后才允许数据页更新，重启时按 analysis、redo、undo 处理已提交和未提交事务。DMPM 事件账本应记录 `lsn`、版本、提交点、撤回点和恢复后的 `ledger_hash`。

ARIES 不说明模型语义正确，也不自动清除外部索引和缓存。恢复结果若无法区分完全提交与完全未提交，或目标事件在重启后重新可读，发布门仍为 `BLOCKED`。

### 表示残留与主动探针

“Are We Truly Forgetting?” 的原始页为 [https://arxiv.org/abs/2503.06991](https://arxiv.org/abs/2503.06991)，表示即使输出接近重训模型，内部表示也可能保留目标数据。相关鲁棒验证工作见 [https://arxiv.org/abs/2504.14798](https://arxiv.org/abs/2504.14798)。DMPM 需要直接 canary、语义改写、关联问答、成员推断、表示距离和重启后查询六类探针。

## 2. 本轮夹具和证据边界

R31 的 `exp04` 场景是“eight concurrent processes write independent events”。R31–R36 共享报告显示每轮 5 个测试通过，且 `all_checks=true`，但所有轮次仍保留 `rust_parity=false` 与 `physical_erasure=false`。这意味着当前证据只支持软件夹具内的逻辑撤回或事务行为，不能写成 durable erasure。

建议将本轮输出字段固定为：`round, person_id_hash, source_id_hash, root_id_hash, event_id_hash, before_state_hash, after_state_hash, lsn, crash_point, recovered_ledger_hash, derived_rebuild_hash, residual_probe, rust_parity, physical_erasure, status`。私人原文不应进入日志，审计只保留加盐哈希和计数。

## 3. 可复现实验协议

1. **冻结**：记录删除请求、输入清单哈希、运行时哈希和依赖锁文件，暂停同一来源的后台写入。
2. **逻辑撤回**：先写 WAL 撤回记录，再提交新版本指针，读取器拒绝目标事件，但保留审计 ID 和哈希。
3. **派生重建**：从不含目标事件的 canonical ledger 重建摘要、向量、倒排索引和缓存。只改访问标志不算派生清除。
4. **崩溃注入**：在 WAL 前、WAL 后、指针提交前、索引更新后、临时文件替换前和旧文件删除前终止进程。
5. **重启扫描**：重启、重索引、从 checkpoint 恢复后重复六类残留探针。
6. **释放判定**：只有主记录、派生对象、缓存、WAL、快照和探针都通过，才可标 `ERASED`。其余保留 `PARTIAL` 或 `BLOCKED`。

## 4. 负对照与保留集

每次删除都要有同规模未撤回 matched retain set 和从未见过的 negative set。报告目标事件逐字/语义回忆率、成员推断 AUC、表示相似度、保留集预测损失、删除耗时、存储开销和连续撤回后的漂移。不能因目标事件暂时答不出就宣布遗忘。

## 5. 结论

文献支持可审计的分片、六维遗忘指标、WAL 恢复和表示探针。它们没有证明 DMPM 已完成持久化擦除，也没有证明动态记忆在人格任务上优于强基线。R31 继续保持 `PARTIAL/BLOCKED`，直到有独立 Rust 实现、真实 kill-and-restart、平台级取证扫描和外部逐人验证。

## 参考链接

- [SISA Machine Unlearning](https://arxiv.org/abs/1912.03817)
- [MUSE](https://arxiv.org/abs/2407.06460) · [MUSE 官方基准](https://muse-bench.github.io/)
- [ARIES DOI](https://doi.org/10.1145/128765.128770) · [ARIES PDF mirror](https://people.eecs.berkeley.edu/~brewer/cs262/Aries2.pdf)
- [Residual knowledge evaluation](https://arxiv.org/abs/2503.06991) · [Robust unlearning verification](https://arxiv.org/abs/2504.14798)

