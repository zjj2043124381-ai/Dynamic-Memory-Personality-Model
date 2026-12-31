# Round 25 review bundle


## review01.md

# R25 review01 — index probing and adversarial noise

Status: `PARTIAL`; release gate: `BLOCKED`.

## Artifact checked

The pressure result is `exp03_cost_index_probe_r25_results.json`. The result remains synthetic or proxy-based and inherits the R16/R17 boundary that no experiment here proves a human personality mechanism.

## Contract audit

component=index_probe, component_units_equal=false, serialization_bytes_equal=true, strict_total_cost_comparable=false. This is a continuation pressure variant, not an independent replication of the entire research program.

## Interpretation

Index probes can leak selection policy through cache state. Adversarial transient noise must be separated from true reversal, with false stops and recovery coverage pre-registered. The strong-baseline comparison is only informative after all arms expose the same measured decision, archive-payload, write, tuning, detector, recovery, serialization, cache, and service budgets. The policy must receive only prefix observations. Any latent switch, future reward, future person label, or post-run diagnostic must be excluded from the policy input.

## Required acceptance before release

- Freeze an immutable person-level future ledger and record runtime, seed, budget, and generator hashes.
- Emit a per-arm cost ledger with actual scan units, bytes, calls, queue/timeout events, and recovery probes.
- Compare full-read, no-read, random same-budget, reward-Q, change-point-Q, and the dynamic gate on paired people.
- Report mean paired effect, worst-person and CVaR loss, false recovery, missed recovery, detection delay, coverage, and simultaneous confidence bounds.
- Run a byte-identical independent replay and retain negative controls for future leakage, cache residue, and retraction.

## Unresolved boundary

The round may guide the next design, but it cannot be promoted to a success claim. Missing real person-level intervention data, real storage-erasure/Rust parity, and a strictly equal measured cost contract remain `BLOCKED`; all claims remain `PARTIAL`.


## review02.md

# R25 审查 02：索引探针与对抗噪声

本轮结论为 PARTIAL，发布门为 BLOCKED。索引探针组件单位不等。对抗噪声条件仍用合成标签定义有效记忆，探针开销和误命中未独立计量。应加入盲化噪声与来源伪装，区分探针误报、漏报和读放大，并保留失败例。


## review03.md

# R25 review03：索引探针、对抗噪声和三头校准

状态：`PARTIAL`，放行门：`BLOCKED`。

## 结果

- `exp03_cost_index_probe_r25_results.json` 的 index probe 单位不等，`strict_total_cost_comparable=false`。dynamic净损失约0.24009，高于full-read0.23670，且总成本更高。
- `exp04_r25_results.json` 在高误停条件下 hysteresis平均损失可能低于always-read，但读取和探针数量仍不同，未形成同预算证据。
- `exp05_value_calibration_r25_results.json` coverage仍为0，三头 `coverage_within_0.1` 只是点误差阈值。dynamic policy loss约0.98367，高于full-read0.88463。
- `exp06_nonstationary_q_r25_results.json` reward-Q遗憾约19.93，full-read约23.54。dynamic必须结合完整proxy成本和检测预算，不能把Q的低遗憾直接当作动态策略失败的唯一依据。
- `exp07_adversarial_noise_r25_results.json` 显示 discount 在对抗噪声下可降低新信息损失，但冻结策略的恢复延迟和遗漏仍明显，永久删除仍有代价。
- `exp08_personalization_r25_results.json` dynamic约0.25345，高于no-read0.25和random约0.24656，略低于full-read0.25352。动态门没有稳定净收益。

## 三头校准与尾部风险

R25 没有把区间覆盖落实到三头输出，coverage=0 是重要阻断。要把预测区间覆盖、策略胜出比例和服务覆盖分开，报告逐人差值、CVaR90/95、最差人、受损人数和 simultaneous CI。对抗噪声不能通过事后标签选择恢复时长。

只要 index probe、detector、serialization 或 cache 组件单位不等，仍保持 `cost_comparable=false`。即便 dynamic 略优 full-read，也必须同时不劣于 no-read、random、reward-Q 和 change-point-Q，才能讨论净收益。

## R26 要求

1. 建立统一 index/probe 单位预算，测试所有策略总成本逐项相等。
2. 给三头校准输出真正区间 coverage 和宽度，验证未见个体分层。
3. 以同一 future ledger 计算 adversarial/transient/stable/reversal 条件的逐人效果和 CVaR。
4. 加入读取后状态变化断言及独立重放哈希，缺真人逐人反事实、真实擦除或第二实现时继续 BLOCKED。

## 结论

R25 增强了对抗噪声与索引成本测试，却没有得到动态策略的稳定净收益。下一轮应先闭合单位预算和校准定义。


## review04.md

# R25 review04 — index probes and adversarial noise

Status: `PARTIAL`

Release gate: `BLOCKED`

## Scope

This review checked the R25 experiment artifacts, especially the exp03 cost contract, exp06 non-stationary baseline, exp07 forgetting/recovery scenario, and exp08 personalization stress helper. The reported results remain synthetic and carry `PARTIAL/BLOCKED` status.

## Independent serialization

The artifacts compute hashes of generated ledgers or serialized rows, but do not provide a separately implemented canonicalizer. Where two digest paths are present, they use the same Python JSON representation and SHA-256 assumptions. This cannot detect a shared ordering, numeric, Unicode, or deletion bug. The independent audit in earlier rounds replays emitted rows and is not an independent policy or storage implementation. No Rust executable, cross-language byte comparison, or external process replay was added in R25.

## Restricted observation and future leakage

The policy helpers run in the same Python process as the complete synthetic future ledger. Potential outcomes, latent regimes, or full future tuples are held by the experiment process. Comments and metadata say the policy uses only prefix observations, but the API does not enforce a restricted observation object. There is no out-of-process environment or deliberate attempt to access the hidden branch. The R25 results therefore cannot establish that future information is inaccessible.

## Agent provenance and concurrent writes

No checked R25 artifact records a durable `agent_id` and `judgment_id` for every read or write, nor a compare-and-swap token, lock order, deterministic tie rule, conflict record, or lost-update replay. The R25 `cross_agent_cache`/`multiagent_consensus` labels are synthetic scenario names. They do not run independent agents sharing a store. There is no event-level source/version/withdrawal graph with simultaneous arrivals, crash/restart, or derived-summary invalidation.

## Withdrawal, cache, and persistence boundary

The experiments report synthetic freeze, discount, source-only, permanent-delete, or cache-like policies. They do not inspect a durable database, process cache, index, derived summary, or filesystem after withdrawal. Main-branch `withdrawal_closure` remains a separate in-memory schema with source-wide propagation. R25 does not add a same-source unrelated-root over-deletion control, version supersession control, or post-crash residue measurement. Rust parity and production deletion remain `BLOCKED`.

## Round-specific interpretation

- The index probes and adversarial noise design is useful as a stress or accounting fixture.
- Equal slots, serialized bytes, detector counts, or budget fields are not evidence of equal wall-clock or hardware cost unless measured on the target runtime.
- Any external-holdout wording in R25 is a proxy or synthetic split. It does not create a licensed human intervention or persistent-personality label.
- Results cannot prove that dynamic memory beats full-read, reward-Q, change-point-Q, action-window, or context-window baselines under a real same-budget intervention.

## Required next gate

Use a restricted `Observation(cue, selected_action, selected_reward)` object and keep potential outcomes in a separate process. Add three agent IDs, two unrelated roots sharing one source ID, two versions, one derived summary, event-level withdrawal, source-wide withdrawal, a same-version conflict, simultaneous writes, and crash/restart replay. Record accepted, rejected, conflicted, overwritten, residue, over-deletion, and provenance-retention outcomes. Compare a separately written canonicalizer or Rust implementation at event level. Add a subprocess reproducibility test with varied `PYTHONHASHSEED` to every result-producing module. Any missing durable-store or Rust evidence stays `BLOCKED`; synthetic-only evidence stays `PARTIAL`.

## Acceptance decision

R25 provides an additional synthetic stress condition, not independent evidence of safe multi-agent memory sharing, complete withdrawal, or cross-language replay. The release gate remains `BLOCKED`.


## review05.md

# R25 review05 — 观察数据泄漏

状态：`PARTIAL`；发布门：`BLOCKED`。

## 本轮独立审查

本轮审查 CaSiNo 和其他公开语料的对话、说话人、事件和时间分割。图连接可能使同一说话人跨训练留出，随机对话划分不能证明个体泛化。保留组件隔离与丢弃统计，不能把观察数据写成干预证据。

## 审查结果

本轮审查只核对协议、输入过滤、指标定义和证据边界，没有把历史回执或目录存在当作实验通过。与前轮相比，本轮主题是“观察数据泄漏”，不复用前轮结论。所有可复现脚本应保存 seed、预算、版本和输入哈希，并在写入前重新读取事件账本。

## 不能外推的内容

当前证据仍不足以支持“动态记忆普遍优于始终读取、强化学习或滑动窗口”，也不足以证明记忆结构决定人格或意识。公开观察数据只能支持相应的观察性预测，合成结果只能支持模拟条件下的算法比较。

## R25 放行条件

只有在冻结设计后，用未参与调参的逐人未来账本完成同预算强基线比较，报告 paired effect、最差个体、CVaR、覆盖率、成本与同时置信界，并完成独立重放和撤回审计，才可以从 `BLOCKED` 进入下一次审查。否则保留 `PARTIAL/BLOCKED`。
