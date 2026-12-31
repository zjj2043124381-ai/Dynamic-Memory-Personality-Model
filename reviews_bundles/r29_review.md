# Round 29 review bundle


## review01.md

# R29 review01 — end-to-end cost ledger and external-holdout proxy

Status: `PARTIAL`; release gate: `BLOCKED`.

## Artifact checked

The pressure result is `exp03_cost_end_to_end_ledger_r29_results.json`. The result remains synthetic or proxy-based and inherits the R16/R17 boundary that no experiment here proves a human personality mechanism.

## Contract audit

component=end_to_end_ledger, component_units_equal=false, serialization_bytes_equal=false, strict_total_cost_comparable=false. This is a continuation pressure variant, not an independent replication of the entire research program.

## Interpretation

The end-to-end ledger still fails its own strict comparability gate. The external-holdout proxy is not a real intervention dataset and cannot establish personality causality. The strong-baseline comparison is only informative after all arms expose the same measured decision, archive-payload, write, tuning, detector, recovery, serialization, cache, and service budgets. The policy must receive only prefix observations. Any latent switch, future reward, future person label, or post-run diagnostic must be excluded from the policy input.

## Required acceptance before release

- Freeze an immutable person-level future ledger and record runtime, seed, budget, and generator hashes.
- Emit a per-arm cost ledger with actual scan units, bytes, calls, queue/timeout events, and recovery probes.
- Compare full-read, no-read, random same-budget, reward-Q, change-point-Q, and the dynamic gate on paired people.
- Report mean paired effect, worst-person and CVaR loss, false recovery, missed recovery, detection delay, coverage, and simultaneous confidence bounds.
- Run a byte-identical independent replay and retain negative controls for future leakage, cache residue, and retraction.

## Unresolved boundary

The round may guide the next design, but it cannot be promoted to a success claim. Missing real person-level intervention data, real storage-erasure/Rust parity, and a strictly equal measured cost contract remain `BLOCKED`; all claims remain `PARTIAL`.


## review02.md

# R29 审查 02：端到端账本与外部留出代理

本轮结论为 PARTIAL，发布门为 BLOCKED。端到端合同仍 serialization_bytes_equal=false、strict_total_cost_comparable=false。external_holdout_proxy 仍是合成代理，不能替代真人跨来源留出。应导入合法公开数据并冻结按人及按来源留出，保留真实逐人账本、版本链和独立重放哈希。


## review03.md

# R29 review03：端到端账本、外部留出代理与最终三头边界

状态：`PARTIAL`，放行门：`BLOCKED`。

## 结果

- `exp01_round_r29_results.json` 中 dynamic 平均损失约0.24451，低于no-read/reward-Q约0.24945，但 dynamic 最差个体约0.29465、高于no-read0.28207，CVaR10约0.27882高于no-read0.27349。反转后dynamic约0.25700略低于no-read0.25886，但尾部安全仍失败。
- `exp03_cost_end_to_end_ledger_r29_results.json` 的端到端账本仍有 `component_units_equal=false`、`serialization_bytes_equal=false`、`strict_total_cost_comparable=false`。dynamic净损失约0.24329，高于full-read0.23516。端到端账本尚未闭合。
- `exp04_r29_results.json` hysteresis仍以更少读取和额外探针换取局部平均改善，未统一总成本。
- `exp05_value_calibration_r29_results.json` coverage=0，dynamic policy loss约0.98353，高于full-read0.88130。
- `exp06_nonstationary_q_r29_results.json` reward-Q遗憾约20.56，full-read约22.38。dynamic必须结合完整总成本和检测预算，不能只看遗憾均值。
- `exp07_external_holdout_proxy_r29_results.json` 的 external_holdout_proxy 在合成外部留出代理中降低污染和恢复延迟，但不是真人外部数据，也不能证明跨人/跨环境泛化。
- `exp08_personalization_r29_results.json` dynamic约0.25341，高于no-read0.25、random约0.25139和full-read0.25337，仍无净收益。
- `exp09_recovery_probe_r29_results.json` 仍须以覆盖、错失、误恢复和延迟四项同时验收，不能只看读取次数。

## 三头估值总评

R29 的主要进展是端到端账本、外部留出代理和尾部指标更加完整，但 dynamic 的平均优势再次被最差人/CVaR、no-read/random对照或总成本不等抵消。三头 read/trust/write 的校准仍缺真正区间 coverage 与宽度，coverage=0 是明确阻断。

“外部留出代理”仍是合成外部条件，不是合法真人逐人反事实。没有真实观测或干预数据、跨实现存储擦除和第二语言重放，不能把动态记忆解释为人格或意识机制。

## 完整阶段结论

R16–R29 连续补充了读数修复、隐藏变点、缓存/版本/共识/延迟/多租户/数值精度/预算敏感性/外部留出等压力测试，但没有一个轮次同时满足：

- 总预算逐项相等
- dynamic 不劣于 no-read、full-read、random、reward-Q、change-point-Q
- 平均、反转后、CVaR、最差人和服务覆盖都通过
- 三头区间校准覆盖达标
- 真人逐人反事实、真实擦除和第二实现哈希均可复现

因此阶段结论必须保持 `PARTIAL/BLOCKED`。下一阶段应停止继续堆叠同类合成压力条件，优先修复真正成本合同、校准区间、随机基线排程和真人逐人数据方案。

## 后续建议

1. 预注册一份独立真人或合法公开逐人留出数据协议，禁止将合成 proxy 写成真人证据。
2. 在硬件/存储层测量 payload、索引、序列化、探针和撤回的真实成本，并统一计费。
3. 让三头估值输出逐人区间、coverage、宽度、CVaR和不确定性校准，未见个体一次性评估。
4. 保留全部失败例和 BLOCKED/PARTIAL 状态，只有在所有强基线与尾部门同时通过后再讨论动态策略收益。


## review04.md

# R29 review04 — end-to-end cost ledger and external-holdout proxy

Status: `PARTIAL`

Release gate: `BLOCKED`

## Scope

This review checked the R29 experiment artifacts, especially the exp03 cost contract, exp06 non-stationary baseline, exp07 forgetting/recovery scenario, and exp08 personalization stress helper. The reported results remain synthetic and carry `PARTIAL/BLOCKED` status.

## Independent serialization

The artifacts compute hashes of generated ledgers or serialized rows, but do not provide a separately implemented canonicalizer. Where two digest paths are present, they use the same Python JSON representation and SHA-256 assumptions. This cannot detect a shared ordering, numeric, Unicode, or deletion bug. The independent audit in earlier rounds replays emitted rows and is not an independent policy or storage implementation. No Rust executable, cross-language byte comparison, or external process replay was added in R29.

## Restricted observation and future leakage

The policy helpers run in the same Python process as the complete synthetic future ledger. Potential outcomes, latent regimes, or full future tuples are held by the experiment process. Comments and metadata say the policy uses only prefix observations, but the API does not enforce a restricted observation object. There is no out-of-process environment or deliberate attempt to access the hidden branch. The R29 results therefore cannot establish that future information is inaccessible.

## Agent provenance and concurrent writes

No checked R29 artifact records a durable `agent_id` and `judgment_id` for every read or write, nor a compare-and-swap token, lock order, deterministic tie rule, conflict record, or lost-update replay. The R29 `cross_agent_cache`/`multiagent_consensus` labels are synthetic scenario names. They do not run independent agents sharing a store. There is no event-level source/version/withdrawal graph with simultaneous arrivals, crash/restart, or derived-summary invalidation.

## Withdrawal, cache, and persistence boundary

The experiments report synthetic freeze, discount, source-only, permanent-delete, or cache-like policies. They do not inspect a durable database, process cache, index, derived summary, or filesystem after withdrawal. Main-branch `withdrawal_closure` remains a separate in-memory schema with source-wide propagation. R29 does not add a same-source unrelated-root over-deletion control, version supersession control, or post-crash residue measurement. Rust parity and production deletion remain `BLOCKED`.

## Round-specific interpretation

- The end-to-end cost ledger and external-holdout proxy design is useful as a stress or accounting fixture.
- Equal slots, serialized bytes, detector counts, or budget fields are not evidence of equal wall-clock or hardware cost unless measured on the target runtime.
- Any external-holdout wording in R29 is a proxy or synthetic split. It does not create a licensed human intervention or persistent-personality label.
- Results cannot prove that dynamic memory beats full-read, reward-Q, change-point-Q, action-window, or context-window baselines under a real same-budget intervention.

## Required next gate

Use a restricted `Observation(cue, selected_action, selected_reward)` object and keep potential outcomes in a separate process. Add three agent IDs, two unrelated roots sharing one source ID, two versions, one derived summary, event-level withdrawal, source-wide withdrawal, a same-version conflict, simultaneous writes, and crash/restart replay. Record accepted, rejected, conflicted, overwritten, residue, over-deletion, and provenance-retention outcomes. Compare a separately written canonicalizer or Rust implementation at event level. Add a subprocess reproducibility test with varied `PYTHONHASHSEED` to every result-producing module. Any missing durable-store or Rust evidence stays `BLOCKED`; synthetic-only evidence stays `PARTIAL`.

## Acceptance decision

R29 provides an additional synthetic stress condition, not independent evidence of safe multi-agent memory sharing, complete withdrawal, or cross-language replay. The release gate remains `BLOCKED`.


## review05.md

# R29 review05 — 总体验收与发布门

状态：`PARTIAL`；发布门：`BLOCKED`。

## 本轮独立审查

本轮做跨轮次总审查。R17-R28 若仅有重复合成运行，不能累加为独立确认。发布前必须有新外部逐人账本、同预算强基线、按人尾部界、跨实现回放和真实撤回证据。任一缺失保持 PARTIAL/BLOCKED。

## 审查结果

本轮审查只核对协议、输入过滤、指标定义和证据边界，没有把历史回执或目录存在当作实验通过。与前轮相比，本轮主题是“总体验收与发布门”，不复用前轮结论。所有可复现脚本应保存 seed、预算、版本和输入哈希，并在写入前重新读取事件账本。

## 不能外推的内容

当前证据仍不足以支持“动态记忆普遍优于始终读取、强化学习或滑动窗口”，也不足以证明记忆结构决定人格或意识。公开观察数据只能支持相应的观察性预测，合成结果只能支持模拟条件下的算法比较。

## R29 放行条件

只有在冻结设计后，用未参与调参的逐人未来账本完成同预算强基线比较，报告 paired effect、最差个体、CVaR、覆盖率、成本与同时置信界，并完成独立重放和撤回审计，才可以从 `BLOCKED` 进入下一次审查。否则保留 `PARTIAL/BLOCKED`。
