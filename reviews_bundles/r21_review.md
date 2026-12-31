# Round 21 review bundle


## review01.md

# R21 review01 — provenance, versions, and retraction

Status: `PARTIAL`; release gate: `BLOCKED`.

## Artifact checked

The pressure result is `exp03_cost_provenance_version_retraction_r21_results.json`. The result remains synthetic or proxy-based and inherits the R16/R17 boundary that no experiment here proves a human personality mechanism.

## Contract audit

component=provenance_version_retraction, component_units_equal=false, serialization_bytes_equal=true, strict_total_cost_comparable=false. This is a continuation pressure variant, not an independent replication of the entire research program.

## Interpretation

Version and withdrawal metadata create unequal work. The evidence does not show that provenance overhead is harmless or that retraction preserves new learning. The strong-baseline comparison is only informative after all arms expose the same measured decision, archive-payload, write, tuning, detector, recovery, serialization, cache, and service budgets. The policy must receive only prefix observations. Any latent switch, future reward, future person label, or post-run diagnostic must be excluded from the policy input.

## Required acceptance before release

- Freeze an immutable person-level future ledger and record runtime, seed, budget, and generator hashes.
- Emit a per-arm cost ledger with actual scan units, bytes, calls, queue/timeout events, and recovery probes.
- Compare full-read, no-read, random same-budget, reward-Q, change-point-Q, and the dynamic gate on paired people.
- Report mean paired effect, worst-person and CVaR loss, false recovery, missed recovery, detection delay, coverage, and simultaneous confidence bounds.
- Run a byte-identical independent replay and retain negative controls for future leakage, cache residue, and retraction.

## Unresolved boundary

The round may guide the next design, but it cannot be promoted to a success claim. Missing real person-level intervention data, real storage-erasure/Rust parity, and a strictly equal measured cost contract remain `BLOCKED`; all claims remain `PARTIAL`.


## review02.md

# R21 审查 02：来源版本与撤回成本

本轮结论为 PARTIAL，发布门为 BLOCKED。组件单位不等，虽序列化字节相等，strict_total_cost_comparable=false。版本与撤回策略的误恢复和派生摘要成本仍由代理值替代。应建立真实版本链和撤回残留测试，分离 provenance 读取与内容读取成本，保留逐人反例。


## review03.md

# R21 review03：版本撤回、学习损失与三头 coverage

状态：`PARTIAL`，放行门：`BLOCKED`。

## R21 结果

- `exp03_cost_provenance_version_retraction_r21_results.json` 的 serialization bytes 已相等，但 provenance/version/retraction 的组件单位仍不等，`strict_total_cost_comparable=false`。dynamic 净损失约 0.23538，高于 full-read 0.23353。不能把版本安全收益与预测胜出混为一谈。
- `exp04_r21_results.json` 在 delayed feedback 与多次反转中给 hysteresis probe 较低读取次数和部分更低损失，但它仍使用额外 probes 和不同暂停轨迹。高 false-stop 条件下 probe 损失仍高于 always-read，尾部指标尚未统一。
- `exp06_nonstationary_q_r21_results.json` 的 reward-Q 平均遗憾约 19.6，full-read 约 21.91，dynamic 仍需与其 proxy cost 和 detector 更新一起比较。change-point 侧线有额外检测开销和较高最差遗憾。
- `exp07_new_learning_loss_r21_results.json` 把暂停导致的新信息学习损失分开。new_learning_loss 在稳定/反转条件的写入污染较低，但 freeze 恢复延迟和窗口遗漏仍很大，永久删除不具普适优势。
- `exp08_personalization_r21_results.json` dynamic 总损失约 0.25383，高于 no-read 0.25，略低于 full-read 0.25392。此差异仍是合成数据结果，未提供按人 CVaR/coverage 区间。

## 三头估值判断

R21 证明把版本撤回和新信息学习列入账本很有必要，但没有闭合总成本。read/trust/write 三头必须分别输出增量价值、置信区间、实际覆盖和区间宽度，且估值标签来自同一冻结 future ledger。误遗忘、误恢复、恢复过晚和恢复过久不能合并为一个标量。

R21 的 overall 不能替代逐人 paired effect。dynamic 略优于 full-read 不能抵消相对 no-read 的平均损失。需要同时比较 no-read、full-read、random、reward-Q、change-point-Q，报告最差人和 CVaR90/95，并做按情境分层的同时置信界。

## R22 任务

1. 为 provenance/retraction 组件建立真实可测单位，或在所有策略中固定相同版本操作和撤回次数，直到 `strict_total_cost_comparable=true`。
2. 对所有策略输出逐人 read/trust/write 标签与 calibration coverage。coverage=0 或没有区间宽度应自动标记 BLOCKED。
3. 把 delayed feedback、multiple reversal、transient noise 和稳定条件写入冻结协议，禁止使用潜在切换时刻。
4. 加入读取影响断言、恢复机会定义和服务覆盖下限。没有真人逐人反事实、真实擦除和第二实现重放仍不改变 PARTIAL/BLOCKED。

## 结论

R21 的成本和遗忘账本更细，但 dynamic 仍未胜过 no-read/full-read，且总成本仍不等。下一轮应优先闭合版本撤回成本并补齐按人校准，而不是调阈值追求平均数值。


## review04.md

# R21 review04 — provenance, version, and retraction cost

Status: `PARTIAL`

Release gate: `BLOCKED`

## Scope

This review checked the R21 experiment artifacts, especially the exp03 cost contract, exp06 non-stationary baseline, exp07 forgetting/recovery scenario, and exp08 personalization stress helper. The reported results remain synthetic and carry `PARTIAL/BLOCKED` status.

## Independent serialization

The artifacts compute hashes of generated ledgers or serialized rows, but do not provide a separately implemented canonicalizer. Where two digest paths are present, they use the same Python JSON representation and SHA-256 assumptions. This cannot detect a shared ordering, numeric, Unicode, or deletion bug. The independent audit in earlier rounds replays emitted rows and is not an independent policy or storage implementation. No Rust executable, cross-language byte comparison, or external process replay was added in R21.

## Restricted observation and future leakage

The policy helpers run in the same Python process as the complete synthetic future ledger. Potential outcomes, latent regimes, or full future tuples are held by the experiment process. Comments and metadata say the policy uses only prefix observations, but the API does not enforce a restricted observation object. There is no out-of-process environment or deliberate attempt to access the hidden branch. The R21 results therefore cannot establish that future information is inaccessible.

## Agent provenance and concurrent writes

No checked R21 artifact records a durable `agent_id` and `judgment_id` for every read or write, nor a compare-and-swap token, lock order, deterministic tie rule, conflict record, or lost-update replay. The R21 `cross_agent_cache`/`multiagent_consensus` labels are synthetic scenario names. They do not run independent agents sharing a store. There is no event-level source/version/withdrawal graph with simultaneous arrivals, crash/restart, or derived-summary invalidation.

## Withdrawal, cache, and persistence boundary

The experiments report synthetic freeze, discount, source-only, permanent-delete, or cache-like policies. They do not inspect a durable database, process cache, index, derived summary, or filesystem after withdrawal. Main-branch `withdrawal_closure` remains a separate in-memory schema with source-wide propagation. R21 does not add a same-source unrelated-root over-deletion control, version supersession control, or post-crash residue measurement. Rust parity and production deletion remain `BLOCKED`.

## Round-specific interpretation

- The provenance, version, and retraction cost design is useful as a stress or accounting fixture.
- Equal slots, serialized bytes, detector counts, or budget fields are not evidence of equal wall-clock or hardware cost unless measured on the target runtime.
- Any external-holdout wording in R21 is a proxy or synthetic split. It does not create a licensed human intervention or persistent-personality label.
- Results cannot prove that dynamic memory beats full-read, reward-Q, change-point-Q, action-window, or context-window baselines under a real same-budget intervention.

## Required next gate

Use a restricted `Observation(cue, selected_action, selected_reward)` object and keep potential outcomes in a separate process. Add three agent IDs, two unrelated roots sharing one source ID, two versions, one derived summary, event-level withdrawal, source-wide withdrawal, a same-version conflict, simultaneous writes, and crash/restart replay. Record accepted, rejected, conflicted, overwritten, residue, over-deletion, and provenance-retention outcomes. Compare a separately written canonicalizer or Rust implementation at event level. Add a subprocess reproducibility test with varied `PYTHONHASHSEED` to every result-producing module. Any missing durable-store or Rust evidence stays `BLOCKED`; synthetic-only evidence stays `PARTIAL`.

## Acceptance decision

R21 provides an additional synthetic stress condition, not independent evidence of safe multi-agent memory sharing, complete withdrawal, or cross-language replay. The release gate remains `BLOCKED`.


## review05.md

# R21 review05 — 模型恢复与参数恢复

状态：`PARTIAL`；发布门：`BLOCKED`。

## 本轮独立审查

本轮核对生成模型恢复、参数恢复和策略比较是否分离。现有结果可能只说明预测器能复现数据，却不能证明记忆机制是人格形成原因。未覆盖遗漏机制、参数分布或生成器混淆时，机制解释保持 BLOCKED。

## 审查结果

本轮审查只核对协议、输入过滤、指标定义和证据边界，没有把历史回执或目录存在当作实验通过。与前轮相比，本轮主题是“模型恢复与参数恢复”，不复用前轮结论。所有可复现脚本应保存 seed、预算、版本和输入哈希，并在写入前重新读取事件账本。

## 不能外推的内容

当前证据仍不足以支持“动态记忆普遍优于始终读取、强化学习或滑动窗口”，也不足以证明记忆结构决定人格或意识。公开观察数据只能支持相应的观察性预测，合成结果只能支持模拟条件下的算法比较。

## R21 放行条件

只有在冻结设计后，用未参与调参的逐人未来账本完成同预算强基线比较，报告 paired effect、最差个体、CVaR、覆盖率、成本与同时置信界，并完成独立重放和撤回审计，才可以从 `BLOCKED` 进入下一次审查。否则保留 `PARTIAL/BLOCKED`。
