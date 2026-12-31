# Round 20 review bundle


## review01.md

# R20 review01 — compression and serialization plus recovery cost

Status: `PARTIAL`; release gate: `BLOCKED`.

## Artifact checked

The pressure result is `exp03_cost_compression_serialization_r20_results.json`. The result remains synthetic or proxy-based and inherits the R16/R17 boundary that no experiment here proves a human personality mechanism.

## Contract audit

component=compression_serialization, component_units_equal=true, serialization_bytes_equal=false, strict_total_cost_comparable=false. This is a continuation pressure variant, not an independent replication of the entire research program.

## Interpretation

Even with equal declared component units, serialized bytes differ. Compression must be charged by measured bytes/time and decode failures, not a nominal unit. The strong-baseline comparison is only informative after all arms expose the same measured decision, archive-payload, write, tuning, detector, recovery, serialization, cache, and service budgets. The policy must receive only prefix observations. Any latent switch, future reward, future person label, or post-run diagnostic must be excluded from the policy input.

## Required acceptance before release

- Freeze an immutable person-level future ledger and record runtime, seed, budget, and generator hashes.
- Emit a per-arm cost ledger with actual scan units, bytes, calls, queue/timeout events, and recovery probes.
- Compare full-read, no-read, random same-budget, reward-Q, change-point-Q, and the dynamic gate on paired people.
- Report mean paired effect, worst-person and CVaR loss, false recovery, missed recovery, detection delay, coverage, and simultaneous confidence bounds.
- Run a byte-identical independent replay and retain negative controls for future leakage, cache residue, and retraction.

## Unresolved boundary

The round may guide the next design, but it cannot be promoted to a success claim. Missing real person-level intervention data, real storage-erasure/Rust parity, and a strictly equal measured cost contract remain `BLOCKED`; all claims remain `PARTIAL`.


## review02.md

# R20 审查 02：压缩与序列化成本

本轮结论为 PARTIAL，发布门为 BLOCKED。payload 单位相等，但 serialization_bytes_equal=false，严格总成本不可比。recovery_cost 在合成双反转下缩短了恢复延迟，但不能转成部署净收益。下一步应把序列化字节、压缩 CPU、读放大和恢复检查纳入逐人预算，并用外部撤回账本复验。动态策略尚不能证明胜过同预算强基线。


## review03.md

# R20 review03：总成本压缩、恢复代价与三头校准

状态：`PARTIAL`，放行门：`BLOCKED`。

## R20 结果核验

- `exp03_cost_compression_serialization_r20_results.json` 让缓存组件单位相同，但序列化字节仍不等（`serialization_bytes_equal=false`），因此 `strict_total_cost_comparable=false`。dynamic 净损失约 0.23159，高于 full-read 约 0.23094，不能宣称胜出。
- `exp04_r20_results.json` 的 hysteresis probe 在多个反转与延迟反馈条件下接近 always-read，但读取次数约 56–58 对 104，且探针次数与暂停定义不同。它需要支付探针和恢复成本后才可与 full-read 比较。
- `exp06_nonstationary_q_r20_results.json` 已增加 proxy_cost。即使所有策略的写入预算相同，full-read/reward-Q 的 payload 和 detector 成本仍不同，动态遗憾需与总成本一起解释，不能只看 regret。
- `exp07_recovery_cost_r20_results.json` 把恢复代价单列。recovery_cost 在 double-reversal 和 transient-noise 条件下仍有延迟和误恢复，freeze 的恢复窗口遗漏接近 1，永久删除不普遍优于 discount。
- `exp08_personalization_r20_results.json` 的 dynamic 总损失约 0.25205，高于 no-read 0.25，也略高于 full-read 0.25202。动态策略仍没有平均净收益。结果保持合成证据。

## 三头估值与 coverage

R20 继续改善成本审计，但 serialization 的不等价说明 BudgetLedger 尚未闭合。三头 read/trust/write 输出需要同一份人级 future ledger、独立标签 hash 和一致的区间校准。coverage 必须同时报告相对 no-read、full-read、random、reward-Q 和 change-point-Q 的逐人比例、置信区间、CVaR90/95、最差人差值和服务覆盖。平均损失改善不能代替尾部验收。

恢复代价不能由事后未来标签驱动在线门控。应将“误恢复、错失、延迟、恢复过久”分别标注，并把恢复探针、缓存、序列化和 detector update 纳入同一个可复算单位。任一组件不等价就保持 `cost_comparable=false`。

## R21 要求

1. 修复并测试 serialization bytes 等价，或者让所有策略承担相同序列化上限。严格成本合同通过前，任何动态优越性均为 BLOCKED。
2. 给 R20 的 dynamic/no/full/random 生成按人 paired effect、CVaR 和 simultaneous CI，禁止只保留 aggregate overall。
3. 对每个估值头输出校准区间覆盖与区间宽度，区分训练、验证、未见测试个体。
4. 明确恢复机会的在线定义，禁止用事后真值决定恢复时长，并为没有机会的人记为缺失而非零。
5. 保留合成和观察性数据边界。没有真人逐人反事实、真实擦除和第二实现重放，项目仍为 `PARTIAL/BLOCKED`。

## 结论

R20 提升了成本字段和恢复代价的可见性，但序列化合同仍失败，动态个性化的平均损失仍未优于 no-read/full-read。下一轮应先完成预算闭合和按人尾部统计，再继续调估值网络。


## review04.md

# R20 review04 — serialization compression and recovery cost

Status: `PARTIAL`

Release gate: `BLOCKED`

## Scope

This review checked the R20 experiment artifacts, especially the exp03 cost contract, exp06 non-stationary baseline, exp07 forgetting/recovery scenario, and exp08 personalization stress helper. The reported results remain synthetic and carry `PARTIAL/BLOCKED` status.

## Independent serialization

The artifacts compute hashes of generated ledgers or serialized rows, but do not provide a separately implemented canonicalizer. Where two digest paths are present, they use the same Python JSON representation and SHA-256 assumptions. This cannot detect a shared ordering, numeric, Unicode, or deletion bug. The independent audit in earlier rounds replays emitted rows and is not an independent policy or storage implementation. No Rust executable, cross-language byte comparison, or external process replay was added in R20.

## Restricted observation and future leakage

The policy helpers run in the same Python process as the complete synthetic future ledger. Potential outcomes, latent regimes, or full future tuples are held by the experiment process. Comments and metadata say the policy uses only prefix observations, but the API does not enforce a restricted observation object. There is no out-of-process environment or deliberate attempt to access the hidden branch. The R20 results therefore cannot establish that future information is inaccessible.

## Agent provenance and concurrent writes

No checked R20 artifact records a durable `agent_id` and `judgment_id` for every read or write, nor a compare-and-swap token, lock order, deterministic tie rule, conflict record, or lost-update replay. The R20 `cross_agent_cache`/`multiagent_consensus` labels are synthetic scenario names. They do not run independent agents sharing a store. There is no event-level source/version/withdrawal graph with simultaneous arrivals, crash/restart, or derived-summary invalidation.

## Withdrawal, cache, and persistence boundary

The experiments report synthetic freeze, discount, source-only, permanent-delete, or cache-like policies. They do not inspect a durable database, process cache, index, derived summary, or filesystem after withdrawal. Main-branch `withdrawal_closure` remains a separate in-memory schema with source-wide propagation. R20 does not add a same-source unrelated-root over-deletion control, version supersession control, or post-crash residue measurement. Rust parity and production deletion remain `BLOCKED`.

## Round-specific interpretation

- The serialization compression and recovery cost design is useful as a stress or accounting fixture.
- Equal slots, serialized bytes, detector counts, or budget fields are not evidence of equal wall-clock or hardware cost unless measured on the target runtime.
- Any external-holdout wording in R20 is a proxy or synthetic split. It does not create a licensed human intervention or persistent-personality label.
- Results cannot prove that dynamic memory beats full-read, reward-Q, change-point-Q, action-window, or context-window baselines under a real same-budget intervention.

## Required next gate

Use a restricted `Observation(cue, selected_action, selected_reward)` object and keep potential outcomes in a separate process. Add three agent IDs, two unrelated roots sharing one source ID, two versions, one derived summary, event-level withdrawal, source-wide withdrawal, a same-version conflict, simultaneous writes, and crash/restart replay. Record accepted, rejected, conflicted, overwritten, residue, over-deletion, and provenance-retention outcomes. Compare a separately written canonicalizer or Rust implementation at event level. Add a subprocess reproducibility test with varied `PYTHONHASHSEED` to every result-producing module. Any missing durable-store or Rust evidence stays `BLOCKED`; synthetic-only evidence stays `PARTIAL`.

## Acceptance decision

R20 provides an additional synthetic stress condition, not independent evidence of safe multi-agent memory sharing, complete withdrawal, or cross-language replay. The release gate remains `BLOCKED`.


## review05.md

# R20 review05 — 尾部风险与覆盖

状态：`PARTIAL`；发布门：`BLOCKED`。

## 本轮独立审查

本轮审查最差个体、CVaR、受损人数和服务覆盖的定义。平均损失下降不能抵消少数人的大幅伤害。缺少逐人配对差值和同时置信界时只能是 PARTIAL，禁止把不读取造成的零误恢复误判为安全。

## 审查结果

本轮审查只核对协议、输入过滤、指标定义和证据边界，没有把历史回执或目录存在当作实验通过。与前轮相比，本轮主题是“尾部风险与覆盖”，不复用前轮结论。所有可复现脚本应保存 seed、预算、版本和输入哈希，并在写入前重新读取事件账本。

## 不能外推的内容

当前证据仍不足以支持“动态记忆普遍优于始终读取、强化学习或滑动窗口”，也不足以证明记忆结构决定人格或意识。公开观察数据只能支持相应的观察性预测，合成结果只能支持模拟条件下的算法比较。

## R20 放行条件

只有在冻结设计后，用未参与调参的逐人未来账本完成同预算强基线比较，报告 paired effect、最差个体、CVaR、覆盖率、成本与同时置信界，并完成独立重放和撤回审计，才可以从 `BLOCKED` 进入下一次审查。否则保留 `PARTIAL/BLOCKED`。
