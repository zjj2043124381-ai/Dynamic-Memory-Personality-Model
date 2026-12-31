# Round 28 review bundle


## review01.md

# R28 review01 — multi-tenant contention and budget sensitivity

Status: `PARTIAL`; release gate: `BLOCKED`.

## Artifact checked

The pressure result is `exp03_cost_multitenant_contention_r28_results.json`. The result remains synthetic or proxy-based and inherits the R16/R17 boundary that no experiment here proves a human personality mechanism.

## Contract audit

component=multitenant_contention, component_units_equal=false, serialization_bytes_equal=true, strict_total_cost_comparable=false. This is a continuation pressure variant, not an independent replication of the entire research program.

## Interpretation

Contention invalidates a nominal per-person budget. Report queue delay, service dropout, and worst-person loss under the same concurrency schedule. The strong-baseline comparison is only informative after all arms expose the same measured decision, archive-payload, write, tuning, detector, recovery, serialization, cache, and service budgets. The policy must receive only prefix observations. Any latent switch, future reward, future person label, or post-run diagnostic must be excluded from the policy input.

## Required acceptance before release

- Freeze an immutable person-level future ledger and record runtime, seed, budget, and generator hashes.
- Emit a per-arm cost ledger with actual scan units, bytes, calls, queue/timeout events, and recovery probes.
- Compare full-read, no-read, random same-budget, reward-Q, change-point-Q, and the dynamic gate on paired people.
- Report mean paired effect, worst-person and CVaR loss, false recovery, missed recovery, detection delay, coverage, and simultaneous confidence bounds.
- Run a byte-identical independent replay and retain negative controls for future leakage, cache residue, and retraction.

## Unresolved boundary

The round may guide the next design, but it cannot be promoted to a success claim. Missing real person-level intervention data, real storage-erasure/Rust parity, and a strictly equal measured cost contract remain `BLOCKED`; all claims remain `PARTIAL`.


## review02.md

# R28 审查 02：多租户争用与预算敏感性

本轮结论为 PARTIAL，发布门为 BLOCKED。多租户争用组件不等。预算敏感性仍基于合成服务成本，争用可能改变延迟和恢复覆盖，却未纳入策略状态。应在固定总预算下随机化租户负载，报告排队延迟、读失败、恢复错失和最差个体。


## review03.md

# R28 review03：多租户竞争、预算敏感性与三头尾部

状态：`PARTIAL`，放行门：`BLOCKED`。

## 结果

- `exp01_round_r28_results.json` 中 dynamic 平均损失约0.24381，低于no-read/reward-Q约0.24741，但反转后平均损失约0.25751略高于no-read0.25714，最差人约0.27898高于no-read0.27533，CVaR10约0.26926高于no-read0.26853。平均改善仍伴随反转和尾部恶化。
- `exp03_cost_multitenant_contention_r28_results.json` 继续显示多租户竞争组件单位不等，strict total cost不可比。dynamic净损失约0.24211，高于full-read0.23540。
- `exp04_r28_results.json` hysteresis probe读取约71–73次并产生额外probes，always-read为136次，比较仍非同预算。
- `exp05_value_calibration_r28_results.json` coverage=0，dynamic policy loss约0.98646，高于full-read约0.87796。
- `exp06_nonstationary_q_r28_results.json` reward-Q遗憾约20.18，full-read约21.56，dynamic必须结合proxy cost/detector预算。
- `exp07_budget_sensitivity_r28_results.json` 显示预算改变会显著影响恢复延迟和窗口遗漏，不能把单一读预算下的结果外推到其他预算。
- `exp08_personalization_r28_results.json` dynamic约0.24902，略高于full-read约0.24892，低于no-read0.25，但random约0.25044。优势很小且仍是合成结果。

## 三头估值

R28 再次显示平均动态收益不能替代反转后和尾部安全。三头 read/trust/write 训练应把反转后风险、最差人、CVaR和预算敏感性作为约束。`coverage=0` 继续阻断校准结论。

multitenant contention、cache、probe和detector成本必须统一计入 BudgetLedger。没有同一 serialization、调度和并发上限，dynamic的平均优势无法辨识。

## R29 要求

1. 对 dynamic/no/full/random/reward-Q/change-point-Q 记录 schedule hash、读取后状态 hash和预算 ledger hash。
2. 预注册反转后、CVaR90/95和最差人不劣于所有强基线，不能只看总体平均。
3. 冻结预算敏感性曲线，在多个预算下评估并报告同时置信界。
4. 修复三头区间 coverage与宽度，在未见个体上一次评估。
5. 继续保留 `PARTIAL/BLOCKED`，未有真人逐人反事实、真实擦除、Rust/第二实现重放时不改变证据边界。

## 结论

R28 平均 dynamic 看似较好，但反转后和尾部仍变差，成本合同仍不等。下一轮重点应是完整哈希和多预算安全门。


## review04.md

# R28 review04 — multi-tenant contention and budget sensitivity

Status: `PARTIAL`

Release gate: `BLOCKED`

## Scope

This review checked the R28 experiment artifacts, especially the exp03 cost contract, exp06 non-stationary baseline, exp07 forgetting/recovery scenario, and exp08 personalization stress helper. The reported results remain synthetic and carry `PARTIAL/BLOCKED` status.

## Independent serialization

The artifacts compute hashes of generated ledgers or serialized rows, but do not provide a separately implemented canonicalizer. Where two digest paths are present, they use the same Python JSON representation and SHA-256 assumptions. This cannot detect a shared ordering, numeric, Unicode, or deletion bug. The independent audit in earlier rounds replays emitted rows and is not an independent policy or storage implementation. No Rust executable, cross-language byte comparison, or external process replay was added in R28.

## Restricted observation and future leakage

The policy helpers run in the same Python process as the complete synthetic future ledger. Potential outcomes, latent regimes, or full future tuples are held by the experiment process. Comments and metadata say the policy uses only prefix observations, but the API does not enforce a restricted observation object. There is no out-of-process environment or deliberate attempt to access the hidden branch. The R28 results therefore cannot establish that future information is inaccessible.

## Agent provenance and concurrent writes

No checked R28 artifact records a durable `agent_id` and `judgment_id` for every read or write, nor a compare-and-swap token, lock order, deterministic tie rule, conflict record, or lost-update replay. The R28 `cross_agent_cache`/`multiagent_consensus` labels are synthetic scenario names. They do not run independent agents sharing a store. There is no event-level source/version/withdrawal graph with simultaneous arrivals, crash/restart, or derived-summary invalidation.

## Withdrawal, cache, and persistence boundary

The experiments report synthetic freeze, discount, source-only, permanent-delete, or cache-like policies. They do not inspect a durable database, process cache, index, derived summary, or filesystem after withdrawal. Main-branch `withdrawal_closure` remains a separate in-memory schema with source-wide propagation. R28 does not add a same-source unrelated-root over-deletion control, version supersession control, or post-crash residue measurement. Rust parity and production deletion remain `BLOCKED`.

## Round-specific interpretation

- The multi-tenant contention and budget sensitivity design is useful as a stress or accounting fixture.
- Equal slots, serialized bytes, detector counts, or budget fields are not evidence of equal wall-clock or hardware cost unless measured on the target runtime.
- Any external-holdout wording in R28 is a proxy or synthetic split. It does not create a licensed human intervention or persistent-personality label.
- Results cannot prove that dynamic memory beats full-read, reward-Q, change-point-Q, action-window, or context-window baselines under a real same-budget intervention.

## Required next gate

Use a restricted `Observation(cue, selected_action, selected_reward)` object and keep potential outcomes in a separate process. Add three agent IDs, two unrelated roots sharing one source ID, two versions, one derived summary, event-level withdrawal, source-wide withdrawal, a same-version conflict, simultaneous writes, and crash/restart replay. Record accepted, rejected, conflicted, overwritten, residue, over-deletion, and provenance-retention outcomes. Compare a separately written canonicalizer or Rust implementation at event level. Add a subprocess reproducibility test with varied `PYTHONHASHSEED` to every result-producing module. Any missing durable-store or Rust evidence stays `BLOCKED`; synthetic-only evidence stays `PARTIAL`.

## Acceptance decision

R28 provides an additional synthetic stress condition, not independent evidence of safe multi-agent memory sharing, complete withdrawal, or cross-language replay. The release gate remains `BLOCKED`.


## review05.md

# R28 review05 — 测试时记忆更新

状态：`PARTIAL`；发布门：`BLOCKED`。

## 本轮独立审查

本轮把 Titans 等测试时更新思想与 DMPM 的读/信任/写回头分开。快速更新可以提高短期适应，却可能污染长期记忆。必须对更新预算、恢复和回滚设置同预算对照，不能用单次短期收益替代长期安全。

## 审查结果

本轮审查只核对协议、输入过滤、指标定义和证据边界，没有把历史回执或目录存在当作实验通过。与前轮相比，本轮主题是“测试时记忆更新”，不复用前轮结论。所有可复现脚本应保存 seed、预算、版本和输入哈希，并在写入前重新读取事件账本。

## 不能外推的内容

当前证据仍不足以支持“动态记忆普遍优于始终读取、强化学习或滑动窗口”，也不足以证明记忆结构决定人格或意识。公开观察数据只能支持相应的观察性预测，合成结果只能支持模拟条件下的算法比较。

## R28 放行条件

只有在冻结设计后，用未参与调参的逐人未来账本完成同预算强基线比较，报告 paired effect、最差个体、CVaR、覆盖率、成本与同时置信界，并完成独立重放和撤回审计，才可以从 `BLOCKED` 进入下一次审查。否则保留 `PARTIAL/BLOCKED`。
