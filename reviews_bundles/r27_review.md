# Round 27 review bundle


## review01.md

# R27 review01 — cold/warm cache and cross-agent cache

Status: `PARTIAL`; release gate: `BLOCKED`.

## Artifact checked

The pressure result is `exp03_cost_cold_warm_cache_r27_results.json`. The result remains synthetic or proxy-based and inherits the R16/R17 boundary that no experiment here proves a human personality mechanism.

## Contract audit

component=cold_warm_cache, component_units_equal=false, serialization_bytes_equal=true, strict_total_cost_comparable=false. This is a continuation pressure variant, not an independent replication of the entire research program.

## Interpretation

Cold/warm state can confound personalization gains. Cross-agent cache sharing needs isolation, provenance, and a cache-reset negative control. The strong-baseline comparison is only informative after all arms expose the same measured decision, archive-payload, write, tuning, detector, recovery, serialization, cache, and service budgets. The policy must receive only prefix observations. Any latent switch, future reward, future person label, or post-run diagnostic must be excluded from the policy input.

## Required acceptance before release

- Freeze an immutable person-level future ledger and record runtime, seed, budget, and generator hashes.
- Emit a per-arm cost ledger with actual scan units, bytes, calls, queue/timeout events, and recovery probes.
- Compare full-read, no-read, random same-budget, reward-Q, change-point-Q, and the dynamic gate on paired people.
- Report mean paired effect, worst-person and CVaR loss, false recovery, missed recovery, detection delay, coverage, and simultaneous confidence bounds.
- Run a byte-identical independent replay and retain negative controls for future leakage, cache residue, and retraction.

## Unresolved boundary

The round may guide the next design, but it cannot be promoted to a success claim. Missing real person-level intervention data, real storage-erasure/Rust parity, and a strictly equal measured cost contract remain `BLOCKED`; all claims remain `PARTIAL`.


## review02.md

# R27 审查 02：冷暖缓存与跨代理记忆

本轮结论为 PARTIAL，发布门为 BLOCKED。冷暖缓存组件不等。跨代理缓存结果混合了缓存命中与共享错误，不能归因于动态记忆。应分离冷启动、热缓存、跨代理共享三因素，记录缓存残留和共同错误的条件概率。


## review03.md

# R27 review03：冷暖缓存、跨智能体缓存与尾部反转

状态：`PARTIAL`，放行门：`BLOCKED`。

## 结果

- `exp01_round_r27_results.json` 中 dynamic 平均损失约0.25143，是六个策略里较低者，但 random same-budget约0.25282、full-read约0.25522；dynamic最差个体约0.31194，高于random约0.29491和full约0.29445，CVaR10约0.29505也高于random约0.28621。平均胜出被尾部风险抵消。
- `exp03_cost_cold_warm_cache_r27_results.json` 仍有 cold/warm cache `component_units_equal=false`，strict成本不可比。dynamic净损失约0.23590，高于full-read约0.23439。
- `exp04_r27_results.json` probe与pause轨迹不同，平均差异不能作为同预算证据。
- `exp05_value_calibration_r27_results.json` coverage仍为0，dynamic policy loss约0.98536，高于full-read约0.87463。
- `exp06_nonstationary_q_r27_results.json` reward-Q遗憾约20.14，dynamic仍需结合proxy cost和detector更新，不能由均值单独验收。
- `exp07_cross_agent_cache_r27_results.json` 显示跨智能体缓存可能降低部分污染，但freeze恢复延迟和窗口遗漏仍大，跨智能体一致性不能替代来源与版本账本。
- `exp08_personalization_r27_results.json` dynamic约0.25044，高于no-read0.25、random约0.25049略低，仍未形成稳定优势。

## 三头估值与尾部

R27 是“平均损失较好但最差人更差”的第二个清晰反例。三头估值必须把 CVaR、最差人和 post-reversal loss 作为安全约束，并对 random/full 记录 schedule hash。只比较平均值会把少数高损失个体隐藏掉。

cold/warm cache、跨智能体缓存、probe、detector和serialization必须进入同一预算。只要 component_units 不等，`cost_comparable=false`。三头 coverage 还缺真正区间覆盖和宽度，不能把点误差阈值当校准。

## R28 要求

1. 以逐人未来账本重放 dynamic、full、random、no-read、reward-Q、change-point-Q，验证 schedule 和读取后状态 hash确实不同。
2. 将最差人/CVaR/post-reversal纳入预注册放行门，要求动态策略对每个强基线均不劣。
3. 对跨智能体缓存添加来源、版本、撤回和共同错误审计，并计入缓存成本。
4. 输出三头的未见个体区间 coverage、区间宽度和分层置信界。
5. 未有真人逐人反事实、真实擦除、第二实现重放时继续 PARTIAL/BLOCKED。

## 结论

R27 的动态平均指标看似改善，但尾部风险和成本不等使结论不能通过。下一轮应先做 schedule/hash、尾部安全门和跨智能体缓存审计。


## review04.md

# R27 review04 — cold/warm cache and cross-agent cache

Status: `PARTIAL`

Release gate: `BLOCKED`

## Scope

This review checked the R27 experiment artifacts, especially the exp03 cost contract, exp06 non-stationary baseline, exp07 forgetting/recovery scenario, and exp08 personalization stress helper. The reported results remain synthetic and carry `PARTIAL/BLOCKED` status.

## Independent serialization

The artifacts compute hashes of generated ledgers or serialized rows, but do not provide a separately implemented canonicalizer. Where two digest paths are present, they use the same Python JSON representation and SHA-256 assumptions. This cannot detect a shared ordering, numeric, Unicode, or deletion bug. The independent audit in earlier rounds replays emitted rows and is not an independent policy or storage implementation. No Rust executable, cross-language byte comparison, or external process replay was added in R27.

## Restricted observation and future leakage

The policy helpers run in the same Python process as the complete synthetic future ledger. Potential outcomes, latent regimes, or full future tuples are held by the experiment process. Comments and metadata say the policy uses only prefix observations, but the API does not enforce a restricted observation object. There is no out-of-process environment or deliberate attempt to access the hidden branch. The R27 results therefore cannot establish that future information is inaccessible.

## Agent provenance and concurrent writes

No checked R27 artifact records a durable `agent_id` and `judgment_id` for every read or write, nor a compare-and-swap token, lock order, deterministic tie rule, conflict record, or lost-update replay. The R27 `cross_agent_cache`/`multiagent_consensus` labels are synthetic scenario names. They do not run independent agents sharing a store. There is no event-level source/version/withdrawal graph with simultaneous arrivals, crash/restart, or derived-summary invalidation.

## Withdrawal, cache, and persistence boundary

The experiments report synthetic freeze, discount, source-only, permanent-delete, or cache-like policies. They do not inspect a durable database, process cache, index, derived summary, or filesystem after withdrawal. Main-branch `withdrawal_closure` remains a separate in-memory schema with source-wide propagation. R27 does not add a same-source unrelated-root over-deletion control, version supersession control, or post-crash residue measurement. Rust parity and production deletion remain `BLOCKED`.

## Round-specific interpretation

- The cold/warm cache and cross-agent cache design is useful as a stress or accounting fixture.
- Equal slots, serialized bytes, detector counts, or budget fields are not evidence of equal wall-clock or hardware cost unless measured on the target runtime.
- Any external-holdout wording in R27 is a proxy or synthetic split. It does not create a licensed human intervention or persistent-personality label.
- Results cannot prove that dynamic memory beats full-read, reward-Q, change-point-Q, action-window, or context-window baselines under a real same-budget intervention.

## Required next gate

Use a restricted `Observation(cue, selected_action, selected_reward)` object and keep potential outcomes in a separate process. Add three agent IDs, two unrelated roots sharing one source ID, two versions, one derived summary, event-level withdrawal, source-wide withdrawal, a same-version conflict, simultaneous writes, and crash/restart replay. Record accepted, rejected, conflicted, overwritten, residue, over-deletion, and provenance-retention outcomes. Compare a separately written canonicalizer or Rust implementation at event level. Add a subprocess reproducibility test with varied `PYTHONHASHSEED` to every result-producing module. Any missing durable-store or Rust evidence stays `BLOCKED`; synthetic-only evidence stays `PARTIAL`.

## Acceptance decision

R27 provides an additional synthetic stress condition, not independent evidence of safe multi-agent memory sharing, complete withdrawal, or cross-language replay. The release gate remains `BLOCKED`.


## review05.md

# R27 review05 — 第一手多模态材料

状态：`PARTIAL`；发布门：`BLOCKED`。

## 本轮独立审查

本轮审查日记、书籍、音视频模拟人格的训练主张。个人材料可能包含身份泄漏、重复转述和选择性记录，且预测行为不等于持久人格。没有知情同意、去标识、时间留出和跨媒介反事实时，不能进入人格结论。

## 审查结果

本轮审查只核对协议、输入过滤、指标定义和证据边界，没有把历史回执或目录存在当作实验通过。与前轮相比，本轮主题是“第一手多模态材料”，不复用前轮结论。所有可复现脚本应保存 seed、预算、版本和输入哈希，并在写入前重新读取事件账本。

## 不能外推的内容

当前证据仍不足以支持“动态记忆普遍优于始终读取、强化学习或滑动窗口”，也不足以证明记忆结构决定人格或意识。公开观察数据只能支持相应的观察性预测，合成结果只能支持模拟条件下的算法比较。

## R27 放行条件

只有在冻结设计后，用未参与调参的逐人未来账本完成同预算强基线比较，报告 paired effect、最差个体、CVaR、覆盖率、成本与同时置信界，并完成独立重放和撤回审计，才可以从 `BLOCKED` 进入下一次审查。否则保留 `PARTIAL/BLOCKED`。
