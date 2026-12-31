# Round 18 review bundle


## review01.md

# R18 review01 — hidden switch / negative control

Status: `PARTIAL`; release gate: `BLOCKED`.

## Artifact checked

The pressure result is `exp03_hidden_switch_contract_results.json`. The result remains synthetic or proxy-based and inherits the R16/R17 boundary that no experiment here proves a human personality mechanism.

## Contract audit

same_prefix=true, hidden_switch_is_unobserved=true, detector_updates_equal=false, recovery_checks_equal=false, serialization_bytes_equal=false. This is a continuation pressure variant, not an independent replication of the entire research program.

## Interpretation

The negative-control prefix is promising, but unequal detector/recovery/serialization work prevents a causal cost claim. Keep the latent switch inaccessible and add a second implementation hash. The strong-baseline comparison is only informative after all arms expose the same measured decision, archive-payload, write, tuning, detector, recovery, serialization, cache, and service budgets. The policy must receive only prefix observations. Any latent switch, future reward, future person label, or post-run diagnostic must be excluded from the policy input.

## Required acceptance before release

- Freeze an immutable person-level future ledger and record runtime, seed, budget, and generator hashes.
- Emit a per-arm cost ledger with actual scan units, bytes, calls, queue/timeout events, and recovery probes.
- Compare full-read, no-read, random same-budget, reward-Q, change-point-Q, and the dynamic gate on paired people.
- Report mean paired effect, worst-person and CVaR loss, false recovery, missed recovery, detection delay, coverage, and simultaneous confidence bounds.
- Run a byte-identical independent replay and retain negative controls for future leakage, cache residue, and retraction.

## Unresolved boundary

The round may guide the next design, but it cannot be promoted to a success claim. Missing real person-level intervention data, real storage-erasure/Rust parity, and a strictly equal measured cost contract remain `BLOCKED`; all claims remain `PARTIAL`.


## review02.md

# R18 审查 02：修复 R16 同预算控制并核对重放

## 状态

修复后的结果仍为 `PARTIAL`，发布门仍为 `BLOCKED`。本轮没有把修复后的合成结果当作真人证据，也没有抹掉 R16 的错误结果。

## 修复内容

R16/R17 的 `exp02_counterfactual` 在建立 `full_read` 和 `same_budget_random` 的 `read_slots` 后，没有把槽位转换成 `use`。因此两个固定控制的实际读取数为零，原比较无效。R18 新建 `exp02_counterfactual_r18.py`，显式执行 `use = i in read_slots`，为每个逐人结果记录 `read_schedule` 和 `replay_byte_sha256`，并增加测试验证固定控制各读取 8 次、无记忆控制读取 0 次、随机控制和全读控制的槽位不同。

## 核验结果

- R18 exp02 专项测试 7 项通过。
- `full_read.mean_reads = 8.0`。
- `same_budget_random.mean_reads = 8.0`。
- `dynamic_gate.mean_reads = 7.989583333333333`，仍受门控触发条件影响。
- `no_memory.mean_reads = 0.0`。
- 相同 seed 重放时 `ledger_sha256` 和 `replay_byte_sha256` 稳定。
- 策略只读取当前前缀和固定槽位。`reversal`、`transient` 与潜在反转时点只保留为事后标签，未进入动作选择。

## 仍未解决的问题

1. 该修复只解决控制臂不执行读取的问题，没有证明 archive payload 扫描、写回、调参和延迟成本相等。
2. 结果仍使用合成潜在结果，没有真人干预或持久人格验证。
3. `read_loss` 与 `no_read_loss` 是事后反事实标签，必须继续与策略状态隔离。当前测试证明删除结果字段不会改变读取排程，但需要在后续双实现重放中再次验证。
4. 反转、双反转和暂态噪声仍是预先指定的生成器条件。真实变点的检测延迟、误报和恢复持续时间尚未用外部数据验证。

## R19 接续条件

在进入下一轮前，应把 R18 的修复复制到同预算强基线实验，统一记录逐人 read/write/tune/scan budget，增加环境转移条件和最差个体/CVaR 联合区间。任何旧结果若仍显示固定控制读取为零，必须标为 `BLOCKED`，不能被新的汇总覆盖。



## review03.md

# R18 review03：修复读数、隐藏变点和三头校准

状态：`PARTIAL`，放行门：`BLOCKED`。

## R18 核查

### exp02 读数修复

R18 的 counterfactual summary 已修正策略计数：dynamic gate 平均读取约 7.99 次，full-read 为 8 次，no-memory 为 0 次，same-budget-random 为 8 次。计数异常比 R16/R17 有所改善。结果仍显示 dynamic 净损失约 0.25329，高于 full-read 约 0.25162、no-memory 约 0.25148 和 random 约 0.25304。dynamic 的误恢复约 366 次，错失恢复约 2,497 次，不能宣称修复后取得净收益。

需要继续检查的是：full-read 与 no-memory 的损失非常接近，说明记忆内容对该生成机制的增量可能很小，或读取后预测器未实际使用历史。测试应同时断言读取会改变可观测状态，并报告读取前后的预测差值，而不只检查 `reads` 计数。

### exp03 hidden-switch cost contract

hidden-switch negative-control 记录了同前缀和不可读取切换时刻，满足观察性检查，但严格成本仍未相等：`detector_updates_equal=false`、`recovery_checks_equal=false`、`serialization_bytes_equal=false`、`strict_total_cost_comparable=false`。dynamic 的净损失约 0.24367，略低于 reward-Q 约 0.24381，但 full-read 约 0.23160 明显更低，且 dynamic 总成本约 0.01423 高于 full-read 约 0.00310。该微小优势不能作为胜出证据。

### exp08 个性化与 coverage

R18 personalization 脚本已经把 payload scan 作为软件代理成本，记录同预算读槽位、按条件 payload 单位、每人差值、动态相对 no-read 的 coverage、最差人差值和 P95。这个方向比只比较读取次数更完整，但仍是合成冻结账本。coverage 必须定义为“动态策略净损失严格小于对照的逐人比例”，并同时报告其 Wilson/分层 bootstrap 区间。不得把 coverage 当成服务覆盖率，也不能把事后看到冻结未来的 recovery_steps 当作在线可用信号。

## 三头估值判断

R18 修复了读数合同与隐藏切换检查，尚未完成三头估值校准：

- read、trust、write 三头必须有独立标签哈希，且标签由同一逐人 future ledger 产生。
- 不确定性区间需在验证人群冻结，在未见测试人群一次性评估。若 coverage=0 或没有区间宽度，校准结果只能是 PARTIAL。
- 误遗忘与误恢复要分解为错误激活、持续过长、过晚恢复和错失有用机会。恢复长度不能由事后未来标签设定。
- 最差个体、CVaR90/95、受损人数、服务覆盖和按 stable/reversal/transient 分层的同时置信界必须在每个策略中一致输出。

## R19 必须完成的检查

1. 对 full-read/no-memory 加预测影响断言，证明读取确实改变状态，并保持同一未来账本。
2. 对 hidden-switch 结果加入总成本逐项相等或显式拒绝比较的测试。任何 detector、recovery probe、serialization 差异都保留 `BLOCKED`。
3. 给三头输出校准曲线、区间覆盖、区间宽度和未见个体的 per-person error。coverage=0 时禁止写成成功。
4. 预先固定通过条件：dynamic 同时不劣于 full-read、reward-Q、change-point-Q、random、no-memory 的平均损失和 CVaR，且读取/写入/探针总成本相等。只优于其中一项不能通过。
5. 继续保留合成边界。没有真人逐人反事实、真实存储擦除和第二语言/Rust 重放时，项目总体仍为 `PARTIAL/BLOCKED`。

## 结论

R18 让读数修复与 hidden-switch 检查更可见，但并未证明动态个性化策略胜出。当前最重要的工作是验证“记忆被读取后是否真正改变决策”，再进行三头校准和尾部风险验收。


## review04.md

# R18 review04 — stable replay, independent implementation, and concurrent provenance

Status: `PARTIAL`

Release gate: `BLOCKED`

## R17 changes checked

R17 changed the strong-baseline replay seed from Python's salted `hash(policy)` to `POLICIES.index(policy)`. I ran the R17 multi-reversal replay in two fresh processes with `PYTHONHASHSEED=1` and `PYTHONHASHSEED=2`. The resulting `sha256_a` values were identical. This closes the specific cross-process hash instability found in R16.

R17 also adds multi-reversal synthetic futures, a total-cost contract with detector/recovery/serialization overhead, and a larger counterfactual ledger. All results remain synthetic and explicitly `PARTIAL/BLOCKED`.

## Remaining blockers

1. **The dual replay is still one implementation duplicated.** R17 `hash_a` and `hash_b` both serialize the same Python object with the same `json.dumps` options and hash it with SHA-256. Matching hashes therefore only show internal consistency. They do not test a different parser, serializer, runtime, integer representation, or deletion implementation. A separately written canonicalizer or Rust executable is still required.

2. **No concurrent writer or merge protocol.** R17 still runs a single process over tuples. There is no `agent_id`, `judgment_id`, compare-and-swap token, lock order, deterministic tie rule, conflict record, or lost-update test. Sources, versions and withdrawals are generated or replayed sequentially. A multi-agent claim cannot be inferred from this.

3. **Potential outcomes remain in the policy-visible object.** R17 exp02 stores both arm outcomes in `Event.potential`. The current policy code does not intentionally inspect the other arm, but it receives the full event object through the replay function. `future_features_used=false` is metadata, not an isolation guarantee. A restricted policy interface and an out-of-process environment are needed to prove no future branch access.

4. **Source and event withdrawal are not tested together.** Main `withdrawal_closure` still revokes all descendants and all events sharing a source ID. R17 adds no unrelated same-source event root, version conflict, or post-withdrawal derived-summary test. The experiment must report event-level residue and source-wide over-deletion separately.

5. **The total-cost contract is a proxy.** R17 exp03 adds detector updates, recovery probes and serialization-byte proxies, but the units are chosen constants. It does not measure wall-clock, memory bandwidth, cache invalidation, or durable-store deletion. The contract correctly remains blocked.

6. **No Rust or durable-store evidence.** The Python-only replay cannot establish cross-language equivalence, crash recovery, cache residue, or actual erasure. This remains `BLOCKED`.

7. **Counterfactual schemas are still mixed.** The main optional `service_ok` field is still validated as a required boolean, and R17 does not split observed-only and paired-future records. No new validation covers this interface mismatch.

## R18 acceptance tests required

- Run the same canonical ledger through two independently written implementations and compare event-level outputs, not only a final hash.
- Give each policy a restricted observation object containing only cue, chosen action and selected reward. Keep potential outcomes in a separate simulator process. Add a deliberate future-branch access negative control.
- Add at least three agent IDs, two unrelated roots sharing a source ID, two versions, one derived summary, event withdrawal, source-wide withdrawal, same-version conflict, and simultaneous writes. Record accepted, rejected, conflict and overwrite outcomes.
- Reconstruct after every prefix and after crash/restart. Measure residue, over-deletion, lost updates, tie-order dependence and provenance retention.
- Use an explicit stable digest mapping and a subprocess test with varied `PYTHONHASHSEED`, which R17 now passes for the strong-baseline replay.

## Acceptance decision

The R17 fix makes the replay deterministic across Python hash seeds. It does not turn the two hash functions into independent implementations and does not provide multi-agent concurrency, durable deletion, or Rust parity. The shared-memory and withdrawal claims remain `PARTIAL/BLOCKED`.

## Post-artifact check

R18 exp08 still uses `hash(c)%97` when seeding its bootstrap interval. Running the same module in fresh processes with `PYTHONHASHSEED=1` and `PYTHONHASHSEED=2` produced different full-result hashes (`8db04920…` versus `3694410a…`). The point estimate happened to match in the checked field, but the serialized result did not. Replace this with a fixed condition index or digest and add a subprocess reproducibility assertion. This keeps the R18 release gate `BLOCKED`.


## review05.md

# R18 review05 — 逐人反事实账本

状态：`PARTIAL`；发布门：`BLOCKED`。

## 本轮独立审查

本轮核查逐人 ledger 是否保留同一人的未来反事实、种子、预算和排除理由。已有合成账本可重放，但尚无独立真人逐人反事实。缺少外部来源或无法复核的 ledger 必须标为 BLOCKED，不能用总体均值替代个体损失。

## 审查结果

本轮审查只核对协议、输入过滤、指标定义和证据边界，没有把历史回执或目录存在当作实验通过。与前轮相比，本轮主题是“逐人反事实账本”，不复用前轮结论。所有可复现脚本应保存 seed、预算、版本和输入哈希，并在写入前重新读取事件账本。

## 不能外推的内容

当前证据仍不足以支持“动态记忆普遍优于始终读取、强化学习或滑动窗口”，也不足以证明记忆结构决定人格或意识。公开观察数据只能支持相应的观察性预测，合成结果只能支持模拟条件下的算法比较。

## R18 放行条件

只有在冻结设计后，用未参与调参的逐人未来账本完成同预算强基线比较，报告 paired effect、最差个体、CVaR、覆盖率、成本与同时置信界，并完成独立重放和撤回审计，才可以从 `BLOCKED` 进入下一次审查。否则保留 `PARTIAL/BLOCKED`。
