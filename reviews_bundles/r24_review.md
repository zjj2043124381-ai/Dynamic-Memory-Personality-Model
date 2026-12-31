# Round 24 review bundle


## review01.md

# R24 review01 — batch amortization and heterogeneous personalization

Status: `PARTIAL`; release gate: `BLOCKED`.

## Artifact checked

The pressure result is `exp03_cost_batch_amortization_r24_results.json`. The result remains synthetic or proxy-based and inherits the R16/R17 boundary that no experiment here proves a human personality mechanism.

## Contract audit

component=batch_amortization, component_units_equal=false, serialization_bytes_equal=true, strict_total_cost_comparable=false. This is a continuation pressure variant, not an independent replication of the entire research program.

## Interpretation

Batch savings are implementation-dependent. Heterogeneous-person results need a held-out person tail and must not be summarized only by pooled means. The strong-baseline comparison is only informative after all arms expose the same measured decision, archive-payload, write, tuning, detector, recovery, serialization, cache, and service budgets. The policy must receive only prefix observations. Any latent switch, future reward, future person label, or post-run diagnostic must be excluded from the policy input.

## Required acceptance before release

- Freeze an immutable person-level future ledger and record runtime, seed, budget, and generator hashes.
- Emit a per-arm cost ledger with actual scan units, bytes, calls, queue/timeout events, and recovery probes.
- Compare full-read, no-read, random same-budget, reward-Q, change-point-Q, and the dynamic gate on paired people.
- Report mean paired effect, worst-person and CVaR loss, false recovery, missed recovery, detection delay, coverage, and simultaneous confidence bounds.
- Run a byte-identical independent replay and retain negative controls for future leakage, cache residue, and retraction.

## Unresolved boundary

The round may guide the next design, but it cannot be promoted to a success claim. Missing real person-level intervention data, real storage-erasure/Rust parity, and a strictly equal measured cost contract remain `BLOCKED`; all claims remain `PARTIAL`.


## review02.md

# R24 审查 02：批处理摊销与异质个体

本轮结论为 PARTIAL，发布门为 BLOCKED。批处理组件单位不等。异质个性化在合成双反转中平均损失较低，但批量摊销可能把多个个体的固定成本隐藏到均值。应按人分摊固定成本，报告最差个体、CVaR和批大小敏感性。


## review03.md

# R24 review03：批处理成本、异质个体和恢复探针

状态：`PARTIAL`，放行门：`BLOCKED`。

## 结果

- `exp03_cost_batch_amortization_r24_results.json` 的 payload/serialization相等，但 batch amortization 组件单位仍不等，`strict_total_cost_comparable=false`。dynamic净损失约0.23541，略低于full-read0.23794，却不能据此宣称胜出，因为批处理成本给了动态策略不同的负担。
- `exp04_r24_results.json` 增加探针频率后，hysteresis读取约76–78次、探针约10次，always-read为120次。没有统一探针上限和单位成本，微小平均差不能验收。
- `exp05_value_calibration_r24_results.json` 的三头 MAE稳定，但总 coverage=0，`coverage_within_0.1`仍不是区间覆盖。dynamic policy loss约0.9865，高于full-read约0.8813。
- `exp06_nonstationary_q_r24_results.json` 中 reward-Q约22.73遗憾，full-read约22.96。dynamic须结合 proxy cost、detector、payload 和 write 预算，不能仅凭平均遗憾。
- `exp07_heterogeneous_personalization_r24_results.json` 显示异质个体门在部分反转情境降低污染和恢复延迟，但 freeze仍有长延迟和窗口遗漏，合成结果未证明个体策略可泛化。
- `exp08_personalization_r24_results.json` dynamic约0.25339，高于no-read0.25、random约0.25048和full-read0.25332，仍无净收益。
- `exp09_recovery_probe_r24_results.json` 需结合覆盖率和恢复时长解读，不能把更多探针自动当作更安全。

## 三头校准与 coverage

R24 仍把 `coverage_within_0.1` 与 coverage 分开。后续必须报告真正预测区间的逐人覆盖、平均宽度和按情境分层结果，同时保留策略胜出比例。三头 read/trust/write 标签要由相同 future ledger 生成，且在未见个体上一次性评估。

动态策略高于 no-read/random 时，任何相对 full-read 的微小改善都不能算整体成功。验收应要求平均损失、CVaR90/95、最差个体和服务覆盖同时不劣于所有预注册基线。

## R25 要求

1. 统一 batch amortization、timeout、probe、detector 和 serialization 的单位预算，或显式停止胜出比较。
2. 补齐逐人 paired effect、CVaR、最差人和 simultaneous CI。
3. 对异质个体门冻结阈值和服务覆盖下限，防止只优化平均个体。
4. 将恢复机会在线定义与事后标签分离，保持错误激活、错失、延迟和过久四项指标。
5. 维持 `PARTIAL/BLOCKED`，没有真人逐人反事实、真实擦除和第二实现重放不改变证据边界。

## 结论

R24 扩展了批处理、异质个体和恢复探针，但总成本合同仍失败，dynamic仍高于no-read/random。下一轮应优先统一单位预算并完成尾部校准。


## review04.md

# R24 review04 — batch amortization and heterogeneous personalization

Status: `PARTIAL`

Release gate: `BLOCKED`

## Scope

This review checked the R24 experiment artifacts, especially the exp03 cost contract, exp06 non-stationary baseline, exp07 forgetting/recovery scenario, and exp08 personalization stress helper. The reported results remain synthetic and carry `PARTIAL/BLOCKED` status.

## Independent serialization

The artifacts compute hashes of generated ledgers or serialized rows, but do not provide a separately implemented canonicalizer. Where two digest paths are present, they use the same Python JSON representation and SHA-256 assumptions. This cannot detect a shared ordering, numeric, Unicode, or deletion bug. The independent audit in earlier rounds replays emitted rows and is not an independent policy or storage implementation. No Rust executable, cross-language byte comparison, or external process replay was added in R24.

## Restricted observation and future leakage

The policy helpers run in the same Python process as the complete synthetic future ledger. Potential outcomes, latent regimes, or full future tuples are held by the experiment process. Comments and metadata say the policy uses only prefix observations, but the API does not enforce a restricted observation object. There is no out-of-process environment or deliberate attempt to access the hidden branch. The R24 results therefore cannot establish that future information is inaccessible.

## Agent provenance and concurrent writes

No checked R24 artifact records a durable `agent_id` and `judgment_id` for every read or write, nor a compare-and-swap token, lock order, deterministic tie rule, conflict record, or lost-update replay. The R24 `cross_agent_cache`/`multiagent_consensus` labels are synthetic scenario names. They do not run independent agents sharing a store. There is no event-level source/version/withdrawal graph with simultaneous arrivals, crash/restart, or derived-summary invalidation.

## Withdrawal, cache, and persistence boundary

The experiments report synthetic freeze, discount, source-only, permanent-delete, or cache-like policies. They do not inspect a durable database, process cache, index, derived summary, or filesystem after withdrawal. Main-branch `withdrawal_closure` remains a separate in-memory schema with source-wide propagation. R24 does not add a same-source unrelated-root over-deletion control, version supersession control, or post-crash residue measurement. Rust parity and production deletion remain `BLOCKED`.

## Round-specific interpretation

- The batch amortization and heterogeneous personalization design is useful as a stress or accounting fixture.
- Equal slots, serialized bytes, detector counts, or budget fields are not evidence of equal wall-clock or hardware cost unless measured on the target runtime.
- Any external-holdout wording in R24 is a proxy or synthetic split. It does not create a licensed human intervention or persistent-personality label.
- Results cannot prove that dynamic memory beats full-read, reward-Q, change-point-Q, action-window, or context-window baselines under a real same-budget intervention.

## Required next gate

Use a restricted `Observation(cue, selected_action, selected_reward)` object and keep potential outcomes in a separate process. Add three agent IDs, two unrelated roots sharing one source ID, two versions, one derived summary, event-level withdrawal, source-wide withdrawal, a same-version conflict, simultaneous writes, and crash/restart replay. Record accepted, rejected, conflicted, overwritten, residue, over-deletion, and provenance-retention outcomes. Compare a separately written canonicalizer or Rust implementation at event level. Add a subprocess reproducibility test with varied `PYTHONHASHSEED` to every result-producing module. Any missing durable-store or Rust evidence stays `BLOCKED`; synthetic-only evidence stays `PARTIAL`.

## Acceptance decision

R24 provides an additional synthetic stress condition, not independent evidence of safe multi-agent memory sharing, complete withdrawal, or cross-language replay. The release gate remains `BLOCKED`.


## review05.md

# R24 review05 — 多智能体证据共享

状态：`PARTIAL`；发布门：`BLOCKED`。

## 本轮独立审查

本轮核查六代理共识是否带来源、版本、撤回和独立判断。多数一致不等于低错误率，相关错误可让同样边际错误率产生不同多数错误率。没有共同错误的按案指标和撤回回放时，不得声称协作提高可靠性。

## 审查结果

本轮审查只核对协议、输入过滤、指标定义和证据边界，没有把历史回执或目录存在当作实验通过。与前轮相比，本轮主题是“多智能体证据共享”，不复用前轮结论。所有可复现脚本应保存 seed、预算、版本和输入哈希，并在写入前重新读取事件账本。

## 不能外推的内容

当前证据仍不足以支持“动态记忆普遍优于始终读取、强化学习或滑动窗口”，也不足以证明记忆结构决定人格或意识。公开观察数据只能支持相应的观察性预测，合成结果只能支持模拟条件下的算法比较。

## R24 放行条件

只有在冻结设计后，用未参与调参的逐人未来账本完成同预算强基线比较，报告 paired effect、最差个体、CVaR、覆盖率、成本与同时置信界，并完成独立重放和撤回审计，才可以从 `BLOCKED` 进入下一次审查。否则保留 `PARTIAL/BLOCKED`。
