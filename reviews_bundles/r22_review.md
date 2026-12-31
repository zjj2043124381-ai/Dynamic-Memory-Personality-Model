# Round 22 review bundle


## review01.md

# R22 review01 — multi-agent consensus and three-phase reversal

Status: `PARTIAL`; release gate: `BLOCKED`.

## Artifact checked

The pressure result is `exp03_cost_multiagent_consensus_r22_results.json`. The result remains synthetic or proxy-based and inherits the R16/R17 boundary that no experiment here proves a human personality mechanism.

## Contract audit

component=multiagent_consensus, component_units_equal=false, serialization_bytes_equal=true, strict_total_cost_comparable=false. This is a continuation pressure variant, not an independent replication of the entire research program.

## Interpretation

Consensus overhead remains unequal and correlated errors are not identified. Agreement cannot substitute for independent judgments or provenance checks. The strong-baseline comparison is only informative after all arms expose the same measured decision, archive-payload, write, tuning, detector, recovery, serialization, cache, and service budgets. The policy must receive only prefix observations. Any latent switch, future reward, future person label, or post-run diagnostic must be excluded from the policy input.

## Required acceptance before release

- Freeze an immutable person-level future ledger and record runtime, seed, budget, and generator hashes.
- Emit a per-arm cost ledger with actual scan units, bytes, calls, queue/timeout events, and recovery probes.
- Compare full-read, no-read, random same-budget, reward-Q, change-point-Q, and the dynamic gate on paired people.
- Report mean paired effect, worst-person and CVaR loss, false recovery, missed recovery, detection delay, coverage, and simultaneous confidence bounds.
- Run a byte-identical independent replay and retain negative controls for future leakage, cache residue, and retraction.

## Unresolved boundary

The round may guide the next design, but it cannot be promoted to a success claim. Missing real person-level intervention data, real storage-erasure/Rust parity, and a strictly equal measured cost contract remain `BLOCKED`; all claims remain `PARTIAL`.


## review02.md

# R22 审查 02：多智能体共识

本轮结论为 PARTIAL，发布门为 BLOCKED。多智能体共识组件单位不等，不能把一致率或共识收益解释为记忆策略收益。三阶段反转的合成平均损失改善未测相关错误和共同缓存污染。应保存各代理独立判断、来源和版本，报告共同错误概率与最差案。


## review03.md

# R22 review03：多智能体共识、三阶段反转与估值尾部

状态：`PARTIAL`，放行门：`BLOCKED`。

## R22 结果

- `exp03_cost_multiagent_consensus_r22_results.json` 记录 payload 和 serialization 相等，但多智能体共识组件单位不等，`strict_total_cost_comparable=false`。dynamic 净损失约 0.23248，高于 full-read 0.22746，不能把共识安全成本忽略。
- `exp04_r22_results.json` 的 hysteresis 在 delayed-feedback/high-false-stop/multiple-reversal 继续接近 always-read，有时平均损失略低，但 reads、probes、暂停和恢复计数不同，仍需同一探针预算和尾部置信界。
- `exp06_nonstationary_q_r22_results.json` 中 reward-Q 平均遗憾约 19.65，full-read约22.10，dynamic必须结合 proxy cost和detector updates解释，不能仅凭较低读取次数验收。
- `exp07_three_phase_reversal_r22_results.json` 把三阶段反转纳入新学习损失。three_phase_reversal 在部分情境降低误恢复和污染，但 freeze 的 recovery_delay 仍超过 70，永久删除仍有新信息学习损失。
- `exp08_personalization_r22_results.json` dynamic约0.25534，高于no-read0.25，略低于full-read0.25543，random约0.24976反而低于dynamic。动态策略仍没有稳定净收益。

## 三头估值与多智能体共识

多智能体共识必须把独立判断、来源版本、撤回和共识计算成本分开，不能把共识数量当作免费读取。三头 read/trust/write 估值标签必须来自同一逐人 future ledger，分别记录读取、信任、写入的增量及置信区间。平均 overall 不能代替 per-person paired effects、CVaR90/95、最差人和 coverage。

R22 的动态策略略低于 full-read但高于 no-read/random，这说明个性化门可能只是在不同基线之间移动成本。只有所有策略总成本、payload、detector、recovery probe、serialization和共识组件严格相等时，比较才有辨识力。

## R23 要求

1. 把共识代理数、版本撤回和核查票数纳入 BudgetLedger，明确每策略相同上限，否则保持 BLOCKED。
2. 输出 dynamic 相对每个强基线的逐人差值、CVaR、最差人、受损人数和 simultaneous CI。
3. 对三阶段反转和暂态噪声冻结观察过滤，禁止使用潜在阶段标签决定恢复。
4. 为三头校准输出实际 coverage、平均区间宽度和未见个体分层结果。
5. 维持 synthetic/observational 边界，没有真人逐人反事实、真实存储擦除和第二实现重放时继续 PARTIAL/BLOCKED。

## 结论

R22 扩展了多智能体共识和三阶段反转，但 dynamic仍未胜过no-read、random或full-read。下一轮重点是共识成本合同、逐人尾部统计和三头校准，而不是继续增加合成情境数量。


## review04.md

# R22 review04 — multi-agent consensus cost

Status: `PARTIAL`

Release gate: `BLOCKED`

## Scope

This review checked the R22 experiment artifacts, especially the exp03 cost contract, exp06 non-stationary baseline, exp07 forgetting/recovery scenario, and exp08 personalization stress helper. The reported results remain synthetic and carry `PARTIAL/BLOCKED` status.

## Independent serialization

The artifacts compute hashes of generated ledgers or serialized rows, but do not provide a separately implemented canonicalizer. Where two digest paths are present, they use the same Python JSON representation and SHA-256 assumptions. This cannot detect a shared ordering, numeric, Unicode, or deletion bug. The independent audit in earlier rounds replays emitted rows and is not an independent policy or storage implementation. No Rust executable, cross-language byte comparison, or external process replay was added in R22.

## Restricted observation and future leakage

The policy helpers run in the same Python process as the complete synthetic future ledger. Potential outcomes, latent regimes, or full future tuples are held by the experiment process. Comments and metadata say the policy uses only prefix observations, but the API does not enforce a restricted observation object. There is no out-of-process environment or deliberate attempt to access the hidden branch. The R22 results therefore cannot establish that future information is inaccessible.

## Agent provenance and concurrent writes

No checked R22 artifact records a durable `agent_id` and `judgment_id` for every read or write, nor a compare-and-swap token, lock order, deterministic tie rule, conflict record, or lost-update replay. The R22 `cross_agent_cache`/`multiagent_consensus` labels are synthetic scenario names. They do not run independent agents sharing a store. There is no event-level source/version/withdrawal graph with simultaneous arrivals, crash/restart, or derived-summary invalidation.

## Withdrawal, cache, and persistence boundary

The experiments report synthetic freeze, discount, source-only, permanent-delete, or cache-like policies. They do not inspect a durable database, process cache, index, derived summary, or filesystem after withdrawal. Main-branch `withdrawal_closure` remains a separate in-memory schema with source-wide propagation. R22 does not add a same-source unrelated-root over-deletion control, version supersession control, or post-crash residue measurement. Rust parity and production deletion remain `BLOCKED`.

## Round-specific interpretation

- The multi-agent consensus cost design is useful as a stress or accounting fixture.
- Equal slots, serialized bytes, detector counts, or budget fields are not evidence of equal wall-clock or hardware cost unless measured on the target runtime.
- Any external-holdout wording in R22 is a proxy or synthetic split. It does not create a licensed human intervention or persistent-personality label.
- Results cannot prove that dynamic memory beats full-read, reward-Q, change-point-Q, action-window, or context-window baselines under a real same-budget intervention.

## Required next gate

Use a restricted `Observation(cue, selected_action, selected_reward)` object and keep potential outcomes in a separate process. Add three agent IDs, two unrelated roots sharing one source ID, two versions, one derived summary, event-level withdrawal, source-wide withdrawal, a same-version conflict, simultaneous writes, and crash/restart replay. Record accepted, rejected, conflicted, overwritten, residue, over-deletion, and provenance-retention outcomes. Compare a separately written canonicalizer or Rust implementation at event level. Add a subprocess reproducibility test with varied `PYTHONHASHSEED` to every result-producing module. Any missing durable-store or Rust evidence stays `BLOCKED`; synthetic-only evidence stays `PARTIAL`.

## Acceptance decision

R22 provides an additional synthetic stress condition, not independent evidence of safe multi-agent memory sharing, complete withdrawal, or cross-language replay. The release gate remains `BLOCKED`.


## review05.md

# R22 review05 — 选择性遗忘

状态：`PARTIAL`；发布门：`BLOCKED`。

## 本轮独立审查

本轮比较冻结、降权、来源保留和永久删除。合成结果显示永久删除并非普遍最优，仍可能损害新信息学习。若实验没有新信息写入、重复识别和污染残留三类指标，结论不完整，状态保持 PARTIAL。

## 审查结果

本轮审查只核对协议、输入过滤、指标定义和证据边界，没有把历史回执或目录存在当作实验通过。与前轮相比，本轮主题是“选择性遗忘”，不复用前轮结论。所有可复现脚本应保存 seed、预算、版本和输入哈希，并在写入前重新读取事件账本。

## 不能外推的内容

当前证据仍不足以支持“动态记忆普遍优于始终读取、强化学习或滑动窗口”，也不足以证明记忆结构决定人格或意识。公开观察数据只能支持相应的观察性预测，合成结果只能支持模拟条件下的算法比较。

## R22 放行条件

只有在冻结设计后，用未参与调参的逐人未来账本完成同预算强基线比较，报告 paired effect、最差个体、CVaR、覆盖率、成本与同时置信界，并完成独立重放和撤回审计，才可以从 `BLOCKED` 进入下一次审查。否则保留 `PARTIAL/BLOCKED`。
