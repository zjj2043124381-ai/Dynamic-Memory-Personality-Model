# Round 26 review bundle


## review01.md

# R26 review01 — numeric precision and withdrawal residuals

Status: `PARTIAL`; release gate: `BLOCKED`.

## Artifact checked

The pressure result is `exp03_cost_numeric_precision_r26_results.json`. The result remains synthetic or proxy-based and inherits the R16/R17 boundary that no experiment here proves a human personality mechanism.

## Contract audit

component=numeric_precision, component_units_equal=false, serialization_bytes_equal=false, strict_total_cost_comparable=false. This is a continuation pressure variant, not an independent replication of the entire research program.

## Interpretation

Precision and deletion residuals are different costs. A Python replay cannot certify Rust or physical erasure parity. Hash both logical and serialized ledgers. The strong-baseline comparison is only informative after all arms expose the same measured decision, archive-payload, write, tuning, detector, recovery, serialization, cache, and service budgets. The policy must receive only prefix observations. Any latent switch, future reward, future person label, or post-run diagnostic must be excluded from the policy input.

## Required acceptance before release

- Freeze an immutable person-level future ledger and record runtime, seed, budget, and generator hashes.
- Emit a per-arm cost ledger with actual scan units, bytes, calls, queue/timeout events, and recovery probes.
- Compare full-read, no-read, random same-budget, reward-Q, change-point-Q, and the dynamic gate on paired people.
- Report mean paired effect, worst-person and CVaR loss, false recovery, missed recovery, detection delay, coverage, and simultaneous confidence bounds.
- Run a byte-identical independent replay and retain negative controls for future leakage, cache residue, and retraction.

## Unresolved boundary

The round may guide the next design, but it cannot be promoted to a success claim. Missing real person-level intervention data, real storage-erasure/Rust parity, and a strictly equal measured cost contract remain `BLOCKED`; all claims remain `PARTIAL`.


## review02.md

# R26 审查 02：数值精度与撤回残留

本轮结论为 PARTIAL，发布门为 BLOCKED。数值精度组件不等且 serialization_bytes_equal=false。撤回残留实验不能证明跨语言数值一致，浮点舍入可能改变恢复门。应使用固定十进制定点协议、Rust/Python 双实现哈希和位级回放，报告逐人决策差异。


## review03.md

# R26 review03：数值精度、撤回残留与三头尾部

状态：`PARTIAL`，放行门：`BLOCKED`。

## 结果

- `exp01_round_r26_results.json` 中 dynamic gate 平均损失约0.25204，低于 no-read/reward-Q约0.25816，但 dynamic 最差个体约0.30538，高于 no-read约0.29997，CVaR10约0.29196也高于no-read约0.28614。平均改善伴随尾部恶化，不能通过安全验收。full-read与random结果完全相同，需检查随机排程是否真正改变读取时机。
- `exp03_cost_numeric_precision_r26_results.json` 仍有 `component_units_equal=false` 和 `serialization_bytes_equal=false`，严格总成本不可比。dynamic净损失约0.22960，高于full-read0.22811。
- `exp04_r26_results.json` 继续显示暂停/探针读取次数不同，平均收益不代表同预算收益。
- `exp05_value_calibration_r26_results.json` coverage仍为0，dynamic policy loss约0.98420，高于full-read0.87130。
- `exp06_nonstationary_q_r26_results.json` reward-Q遗憾约21.19，full-read约23.43。dynamic仍需报告完整 proxy cost 与检测成本。
- `exp07_withdrawal_residuals_r26_results.json` 的撤回残留策略在反转/暂态噪声下减少污染和恢复延迟，但 freeze 的恢复遗漏仍接近1，未证明真实存储删除安全。
- `exp08_personalization_r26_results.json` dynamic约0.25274，高于no-read0.25、random约0.25116，略低于full-read0.25288，仍无稳定净收益。

## 三头校准与尾部

R26 首次提供了动态门平均改善但最差人/CVaR恶化的清晰反例。三头 read/trust/write 估值必须把尾部损失纳入训练目标或安全护栏，不能只校准均值。coverage=0继续表示没有可用的区间覆盖结果，`coverage_within_0.1`不能代替它。

full-read 与 random完全相同的输出应作为随机排程回归检查，必须确认 schedule hash、read event顺序和读取后状态确实不同。若随机策略没有改变轨迹，强基线比较无效。

## R27 要求

1. 对 full/random 增加 schedule hash 和读取后预测状态差异断言。
2. 将 CVaR90/95、最差人、受损人数纳入 dynamic 门的预注册失败条件。
3. 统一 numeric precision、serialization 和 index 组件成本，否则保持 BLOCKED。
4. 为三头估值输出未见个体区间 coverage、区间宽度和分层结果。
5. 保持 synthetic/observational 边界，没有真人逐人反事实、真实擦除和第二实现重放时维持 PARTIAL/BLOCKED。

## 结论

R26 的平均动态收益被尾部风险抵消。当前最重要的不是继续调平均损失，而是修复随机基线排程并将最差个体/CVaR纳入三头估值与放行门。


## review04.md

# R26 review04 — numeric precision and withdrawal residuals

Status: `PARTIAL`

Release gate: `BLOCKED`

## Scope

This review checked the R26 experiment artifacts, especially the exp03 cost contract, exp06 non-stationary baseline, exp07 forgetting/recovery scenario, and exp08 personalization stress helper. The reported results remain synthetic and carry `PARTIAL/BLOCKED` status.

## Independent serialization

The artifacts compute hashes of generated ledgers or serialized rows, but do not provide a separately implemented canonicalizer. Where two digest paths are present, they use the same Python JSON representation and SHA-256 assumptions. This cannot detect a shared ordering, numeric, Unicode, or deletion bug. The independent audit in earlier rounds replays emitted rows and is not an independent policy or storage implementation. No Rust executable, cross-language byte comparison, or external process replay was added in R26.

## Restricted observation and future leakage

The policy helpers run in the same Python process as the complete synthetic future ledger. Potential outcomes, latent regimes, or full future tuples are held by the experiment process. Comments and metadata say the policy uses only prefix observations, but the API does not enforce a restricted observation object. There is no out-of-process environment or deliberate attempt to access the hidden branch. The R26 results therefore cannot establish that future information is inaccessible.

## Agent provenance and concurrent writes

No checked R26 artifact records a durable `agent_id` and `judgment_id` for every read or write, nor a compare-and-swap token, lock order, deterministic tie rule, conflict record, or lost-update replay. The R26 `cross_agent_cache`/`multiagent_consensus` labels are synthetic scenario names. They do not run independent agents sharing a store. There is no event-level source/version/withdrawal graph with simultaneous arrivals, crash/restart, or derived-summary invalidation.

## Withdrawal, cache, and persistence boundary

The experiments report synthetic freeze, discount, source-only, permanent-delete, or cache-like policies. They do not inspect a durable database, process cache, index, derived summary, or filesystem after withdrawal. Main-branch `withdrawal_closure` remains a separate in-memory schema with source-wide propagation. R26 does not add a same-source unrelated-root over-deletion control, version supersession control, or post-crash residue measurement. Rust parity and production deletion remain `BLOCKED`.

## Round-specific interpretation

- The numeric precision and withdrawal residuals design is useful as a stress or accounting fixture.
- Equal slots, serialized bytes, detector counts, or budget fields are not evidence of equal wall-clock or hardware cost unless measured on the target runtime.
- Any external-holdout wording in R26 is a proxy or synthetic split. It does not create a licensed human intervention or persistent-personality label.
- Results cannot prove that dynamic memory beats full-read, reward-Q, change-point-Q, action-window, or context-window baselines under a real same-budget intervention.

## Required next gate

Use a restricted `Observation(cue, selected_action, selected_reward)` object and keep potential outcomes in a separate process. Add three agent IDs, two unrelated roots sharing one source ID, two versions, one derived summary, event-level withdrawal, source-wide withdrawal, a same-version conflict, simultaneous writes, and crash/restart replay. Record accepted, rejected, conflicted, overwritten, residue, over-deletion, and provenance-retention outcomes. Compare a separately written canonicalizer or Rust implementation at event level. Add a subprocess reproducibility test with varied `PYTHONHASHSEED` to every result-producing module. Any missing durable-store or Rust evidence stays `BLOCKED`; synthetic-only evidence stays `PARTIAL`.

## Acceptance decision

R26 provides an additional synthetic stress condition, not independent evidence of safe multi-agent memory sharing, complete withdrawal, or cross-language replay. The release gate remains `BLOCKED`.


## review05.md

# R26 review05 — 跨实现与精度

状态：`PARTIAL`；发布门：`BLOCKED`。

## 本轮独立审查

本轮核对 Python、Rust 和压缩/缓存实现是否有同一事件账本与双实现哈希。现有 Python replay 通过不代表 Rust 擦除语义相同。缺少跨运行时哈希、浮点边界和撤回残留测试，原生实现仍 BLOCKED。

## 审查结果

本轮审查只核对协议、输入过滤、指标定义和证据边界，没有把历史回执或目录存在当作实验通过。与前轮相比，本轮主题是“跨实现与精度”，不复用前轮结论。所有可复现脚本应保存 seed、预算、版本和输入哈希，并在写入前重新读取事件账本。

## 不能外推的内容

当前证据仍不足以支持“动态记忆普遍优于始终读取、强化学习或滑动窗口”，也不足以证明记忆结构决定人格或意识。公开观察数据只能支持相应的观察性预测，合成结果只能支持模拟条件下的算法比较。

## R26 放行条件

只有在冻结设计后，用未参与调参的逐人未来账本完成同预算强基线比较，报告 paired effect、最差个体、CVaR、覆盖率、成本与同时置信界，并完成独立重放和撤回审计，才可以从 `BLOCKED` 进入下一次审查。否则保留 `PARTIAL/BLOCKED`。
