# Round 23 review bundle


## review01.md

# R23 review01 — latency timeout and delayed feedback

Status: `PARTIAL`; release gate: `BLOCKED`.

## Artifact checked

The pressure result is `exp03_cost_latency_timeout_r23_results.json`. The result remains synthetic or proxy-based and inherits the R16/R17 boundary that no experiment here proves a human personality mechanism.

## Contract audit

component=latency_timeout, component_units_equal=false, serialization_bytes_equal=true, strict_total_cost_comparable=false. This is a continuation pressure variant, not an independent replication of the entire research program.

## Interpretation

Timeouts alter which memories are observed. A policy that aborts reads may appear safe through selective non-service. Report timeout coverage and the loss of delayed-but-correct recovery. The strong-baseline comparison is only informative after all arms expose the same measured decision, archive-payload, write, tuning, detector, recovery, serialization, cache, and service budgets. The policy must receive only prefix observations. Any latent switch, future reward, future person label, or post-run diagnostic must be excluded from the policy input.

## Required acceptance before release

- Freeze an immutable person-level future ledger and record runtime, seed, budget, and generator hashes.
- Emit a per-arm cost ledger with actual scan units, bytes, calls, queue/timeout events, and recovery probes.
- Compare full-read, no-read, random same-budget, reward-Q, change-point-Q, and the dynamic gate on paired people.
- Report mean paired effect, worst-person and CVaR loss, false recovery, missed recovery, detection delay, coverage, and simultaneous confidence bounds.
- Run a byte-identical independent replay and retain negative controls for future leakage, cache residue, and retraction.

## Unresolved boundary

The round may guide the next design, but it cannot be promoted to a success claim. Missing real person-level intervention data, real storage-erasure/Rust parity, and a strictly equal measured cost contract remain `BLOCKED`; all claims remain `PARTIAL`.


## review02.md

# R23 审查 02：延迟与超时

本轮结论为 PARTIAL，发布门为 BLOCKED。延迟超时组件单位不等。延迟反馈实验中冻结策略恢复延迟很高，但超时惩罚、恢复检查和读成本未统一。应冻结反馈到达时间，记录超时误判、恢复检查次数和尾部延迟，并加入服务覆盖约束。


## review03.md

# R23 review03：延迟与超时成本、三头校准和恢复滞后

状态：`PARTIAL`，放行门：`BLOCKED`。

## 结果核查

- `exp03_cost_latency_timeout_r23_results.json` 仍有 `component_units_equal=false`、`strict_total_cost_comparable=false`。dynamic 净损失约 0.23474，高于 full-read 0.23211。latency/timeout 不能作为免费组件。
- `exp04_r23_results.json` 在 delayed feedback、多重反转和高误停条件下，hysteresis probe 约 52 次读取和 5.5 次探针，always-read 116 次读取。两者没有统一 probe 预算，平均损失的微小差异不具可比性。
- `exp05_value_calibration_r23_results.json` 的三头 MAE 有下降，但总 coverage 字段仍为 0。read/trust/write 的 `coverage_within_0.1` 不是预测区间覆盖率，不能替代校准检验。dynamic policy loss约0.9854，高于full-read约0.8780。
- `exp06_nonstationary_q_r23_results.json` 中 reward-Q 遗憾约21.05，full-read约21.91。dynamic需结合proxy cost和detector预算，不能据读取数量或单一平均遗憾判断。
- `exp07_delayed_feedback_r23_results.json` 显示 discount 在 delayed-feedback 下污染和恢复延迟较低，但 freeze 的 recovery_delay超过84–104且窗口遗漏约0.8–1。该结果支持分离“错误记忆污染”和“学习停滞”，不支持永久删除普遍最优。
- `exp08_personalization_r23_results.json` dynamic约0.25349，高于no-read0.25和random约0.25306，略低于full-read0.25366。仍无稳定净收益。

## 三头与 coverage

R23 的三头点预测误差不能当成不确定性校准。必须输出测试个体上的区间覆盖、平均区间宽度、逐人 paired effect、CVaR90/95、最差人和受损人数。coverage 要分清预测区间覆盖、策略胜出比例和服务覆盖。

任何 latency/timeout、detector、recovery probe、版本和序列化组件未统一的比较继续 `BLOCKED`。恢复延迟要由在线可观察前缀计算，不能使用事后隐藏阶段标签决定恢复时长。

## R24 要求

1. 加入区间 coverage 的明确分母和分层 bootstrap，同时保留 `coverage_within_0.1` 作为不同指标。
2. 让所有策略承担同一 timeout/probe/detector 上限并记录真实单位；不等时明确放弃胜出结论。
3. 对 dynamic 与 full/no/random/reward-Q/change-point-Q 生成按人差值、CVaR和 simultaneous CI。
4. 继续保留 `PARTIAL/BLOCKED`，真人逐人反事实、真实擦除和第二实现重放仍未完成。

## 结论

R23 扩展了延迟反馈和超时条件，但三头校准和总成本合同仍未闭合，dynamic仍未稳定胜出。下一轮应优先修正 coverage 定义和统一 timeout/probe预算。


## review04.md

# R23 review04 — latency and timeout cost with delayed feedback

Status: `PARTIAL`

Release gate: `BLOCKED`

## Scope

This review checked the R23 experiment artifacts, especially the exp03 cost contract, exp06 non-stationary baseline, exp07 forgetting/recovery scenario, and exp08 personalization stress helper. The reported results remain synthetic and carry `PARTIAL/BLOCKED` status.

## Independent serialization

The artifacts compute hashes of generated ledgers or serialized rows, but do not provide a separately implemented canonicalizer. Where two digest paths are present, they use the same Python JSON representation and SHA-256 assumptions. This cannot detect a shared ordering, numeric, Unicode, or deletion bug. The independent audit in earlier rounds replays emitted rows and is not an independent policy or storage implementation. No Rust executable, cross-language byte comparison, or external process replay was added in R23.

## Restricted observation and future leakage

The policy helpers run in the same Python process as the complete synthetic future ledger. Potential outcomes, latent regimes, or full future tuples are held by the experiment process. Comments and metadata say the policy uses only prefix observations, but the API does not enforce a restricted observation object. There is no out-of-process environment or deliberate attempt to access the hidden branch. The R23 results therefore cannot establish that future information is inaccessible.

## Agent provenance and concurrent writes

No checked R23 artifact records a durable `agent_id` and `judgment_id` for every read or write, nor a compare-and-swap token, lock order, deterministic tie rule, conflict record, or lost-update replay. The R23 `cross_agent_cache`/`multiagent_consensus` labels are synthetic scenario names. They do not run independent agents sharing a store. There is no event-level source/version/withdrawal graph with simultaneous arrivals, crash/restart, or derived-summary invalidation.

## Withdrawal, cache, and persistence boundary

The experiments report synthetic freeze, discount, source-only, permanent-delete, or cache-like policies. They do not inspect a durable database, process cache, index, derived summary, or filesystem after withdrawal. Main-branch `withdrawal_closure` remains a separate in-memory schema with source-wide propagation. R23 does not add a same-source unrelated-root over-deletion control, version supersession control, or post-crash residue measurement. Rust parity and production deletion remain `BLOCKED`.

## Round-specific interpretation

- The latency and timeout cost with delayed feedback design is useful as a stress or accounting fixture.
- Equal slots, serialized bytes, detector counts, or budget fields are not evidence of equal wall-clock or hardware cost unless measured on the target runtime.
- Any external-holdout wording in R23 is a proxy or synthetic split. It does not create a licensed human intervention or persistent-personality label.
- Results cannot prove that dynamic memory beats full-read, reward-Q, change-point-Q, action-window, or context-window baselines under a real same-budget intervention.

## Required next gate

Use a restricted `Observation(cue, selected_action, selected_reward)` object and keep potential outcomes in a separate process. Add three agent IDs, two unrelated roots sharing one source ID, two versions, one derived summary, event-level withdrawal, source-wide withdrawal, a same-version conflict, simultaneous writes, and crash/restart replay. Record accepted, rejected, conflicted, overwritten, residue, over-deletion, and provenance-retention outcomes. Compare a separately written canonicalizer or Rust implementation at event level. Add a subprocess reproducibility test with varied `PYTHONHASHSEED` to every result-producing module. Any missing durable-store or Rust evidence stays `BLOCKED`; synthetic-only evidence stays `PARTIAL`.

## Acceptance decision

R23 provides an additional synthetic stress condition, not independent evidence of safe multi-agent memory sharing, complete withdrawal, or cross-language replay. The release gate remains `BLOCKED`.


## review05.md

# R23 review05 — 恢复持续时间

状态：`PARTIAL`；发布门：`BLOCKED`。

## 本轮独立审查

本轮审查恢复一次、短窗口恢复和持续恢复是否按相同预算比较。持续暂停会隐藏错失恢复，恢复过久又会放大误恢复。必须报告首次正确恢复延迟、持续时间误差和覆盖率，缺任一项即 BLOCKED。

## 审查结果

本轮审查只核对协议、输入过滤、指标定义和证据边界，没有把历史回执或目录存在当作实验通过。与前轮相比，本轮主题是“恢复持续时间”，不复用前轮结论。所有可复现脚本应保存 seed、预算、版本和输入哈希，并在写入前重新读取事件账本。

## 不能外推的内容

当前证据仍不足以支持“动态记忆普遍优于始终读取、强化学习或滑动窗口”，也不足以证明记忆结构决定人格或意识。公开观察数据只能支持相应的观察性预测，合成结果只能支持模拟条件下的算法比较。

## R23 放行条件

只有在冻结设计后，用未参与调参的逐人未来账本完成同预算强基线比较，报告 paired effect、最差个体、CVaR、覆盖率、成本与同时置信界，并完成独立重放和撤回审计，才可以从 `BLOCKED` 进入下一次审查。否则保留 `PARTIAL/BLOCKED`。
