# Round 19 review bundle


## review01.md

# R19 review01 — cache eviction and derived-memory contamination

Status: `PARTIAL`; release gate: `BLOCKED`.

## Artifact checked

The pressure result is `exp03_cost_cache_eviction_r19_results.json`. The result remains synthetic or proxy-based and inherits the R16/R17 boundary that no experiment here proves a human personality mechanism.

## Contract audit

component=cache_eviction, component_units_equal=false, hidden_switch_not_readable=true, serialization_bytes_equal=true, strict_total_cost_comparable=false. This is a continuation pressure variant, not an independent replication of the entire research program.

## Interpretation

Equal payload units do not equal cache eviction work. A dynamic gate can look cheaper by avoiding cache maintenance. Report residual and derived-memory contamination separately. The strong-baseline comparison is only informative after all arms expose the same measured decision, archive-payload, write, tuning, detector, recovery, serialization, cache, and service budgets. The policy must receive only prefix observations. Any latent switch, future reward, future person label, or post-run diagnostic must be excluded from the policy input.

## Required acceptance before release

- Freeze an immutable person-level future ledger and record runtime, seed, budget, and generator hashes.
- Emit a per-arm cost ledger with actual scan units, bytes, calls, queue/timeout events, and recovery probes.
- Compare full-read, no-read, random same-budget, reward-Q, change-point-Q, and the dynamic gate on paired people.
- Report mean paired effect, worst-person and CVaR loss, false recovery, missed recovery, detection delay, coverage, and simultaneous confidence bounds.
- Run a byte-identical independent replay and retain negative controls for future leakage, cache residue, and retraction.

## Unresolved boundary

The round may guide the next design, but it cannot be promoted to a success claim. Missing real person-level intervention data, real storage-erasure/Rust parity, and a strictly equal measured cost contract remain `BLOCKED`; all claims remain `PARTIAL`.


## review02.md

# R19 审查 02：同预算修复后的控制与派生摘要污染

## 状态

本轮仍为 `PARTIAL`，发布门为 `BLOCKED`。R19 的 exp02 已修复 R16 的读取槽缺陷，R19 的 exp07 增加了派生摘要污染条件，但两者都没有提供真人干预证据。

## exp02 控制复核

- `full_read.mean_reads = 8.0`。
- `same_budget_random.mean_reads = 8.0`。
- `dynamic_gate.mean_reads = 7.958333333333333`。
- `no_memory.mean_reads = 0.0`。
- 结果含 `replay_byte_sha256`，相同 seed 可重放。

这说明固定控制臂已真正执行读取，R16 的主要执行错误已关闭。仍需逐人比较 read_schedule，而不能只比较均值。动态门控略少于预算上限，净损失比较必须把节省的读取量作为成本项单独报告。

## exp07 新发现

exp07 使用 96 个合成个体、三种 seed、同一观察长度和双反转/暂态噪声条件，显式记录派生摘要污染、写回次数、恢复延迟和错失窗口。结果显示冻结策略在双反转下平均恢复延迟约 88 步且恢复窗口几乎全部错失。永久删除将读取次数降到约 8 次，但长期污染和新信息损失较高。折扣策略减少部分污染，却在暂态噪声和双反转时仍有较大的误恢复与延迟。该结果支持“派生摘要污染会延长恢复迟滞”的可检验假设，但不证明哪种遗忘策略普遍最优。

## 仍有的审计缺口

1. 派生摘要污染指标来自合成状态标签，尚未通过真实来源版本、撤回事件和缓存残留的逐人账本验证。
2. R19 只说明同观察长度，未显示扫描项数、序列化字节、索引命中和 detector/recovery 检查是否同预算。
3. 双反转的潜在变点仍由生成器提供。策略不能读取潜在时间，但需要负控证明打乱潜在标签不改变策略排程。
4. 只有平均恢复延迟和窗口错失不足以评价个体风险。下一轮必须给出最差个体、CVaR、coverage 以及首次正确恢复的时间分布。

## R20 接续

保留 R16 的错误结果作为 `BLOCKED` 反例，使用 R19 修复版控制臂重放相同 ledger。新增真实版本/撤回字段的盲化负控，记录所有成本分量，并在不改变调参的前提下报告按人联合区间。任何未通过成本和未来过滤检查的胜负结论都继续标为 `PARTIAL/BLOCKED`。



## review03.md

# R19 review03：三头估值、缓存成本与按人 coverage

状态：`PARTIAL`，放行门：`BLOCKED`。

## R19 新结果

- `exp02_counterfactual_r19_results.json` 已保留 8 次 full-read/random 读取与 0 次 no-memory 读取。dynamic gate 约 7.96 次，平均净损失 0.24897，高于 no-memory 0.24840 和 full-read 0.24856，且误恢复 320、错失恢复 2,361。读数修复后仍没有动态策略的净收益。
- `exp03_cost_cache_eviction_r19_results.json` 记录 payload units 和序列化字节相同，但 `component_units_equal=false`，缓存淘汰开销不同，`strict_total_cost_comparable=false`。dynamic 净损失约 0.23389，略高于 full-read 0.23347，不能以低于 reward-Q 的数值宣称胜出，因为总成本合同仍失败。
- `exp04_r19_results.json` 增加 delayed feedback、high false-stop 和 multiple reversal。即使部分条件误停率为 0，hysteresis 的读取次数、探针次数和恢复定义与 always-read 不同，必须先统一探针成本和检测窗口，才能比较尾部风险。
- `exp07_derived_summary_contamination_r19_results.json` 把派生摘要污染纳入多次反转和暂态噪声。freeze 的恢复延迟仍很长，permanent delete 仍有较高新信息损失，不能把删除当成普适最优。
- `exp08_personalization_r19_results.json` 的 cost contract 已声明 measured payload scan、byte serialization 和 read slots 可比较，但仍是软件代理。dynamic 总损失约 0.25277，高于 no-read 0.25，略低于 full-read 0.25290。相对 no-read 的逐人 coverage 约 31.0%，最差个体差值约 +0.02442，说明多数个体没有净收益且存在明显受损尾部。

## 三头估值判断

R19 的 coverage 不是服务覆盖率，也不能只报告动态优于 full-read 的比例。必须同时给出 dynamic 相对 no-read、random、reward-Q、change-point-Q 和 full-read 的逐人 paired effect、置信区间、CVaR 和最差人。dynamic 略优于 full-read 不能弥补相对 no-read 的平均损失和最差人伤害。

read/trust/write 估值要在同一人级 future ledger 上分别标注读取增量、信任权重增量、写入污染代价。cache eviction、recovery probe 和序列化都要计入同一 BudgetLedger。只要某个组件开销未被所有策略平衡，`cost_comparable` 应继续为 false。

R19 的 payload scan 代理比之前更完整，但硬件延迟、存储擦除和跨实现一致性仍未测量。coverage 仍须在完全未见个体上计算，区间校准应报告实际覆盖和平均区间宽度。恢复持续时间不能使用事后未来标签作为在线输入。

## R20 要求

1. 对 R19 exp02 增加“读取后预测确实变化”的断言，并检查 no-memory 与 full-read 的状态差异。若两者损失几乎相同，给出机制解释而不是继续调阈值。
2. 将 cache eviction、detector update、recovery probe、serialization 和 payload scan 全部纳入相同单位预算，或者明确放弃该比较并保留 BLOCKED。
3. 固定 128 个新个体，预注册 dynamic 必须同时不劣于 no-read、full-read、reward-Q、change-point-Q 和 random 的平均损失、CVaR90 和最差人，并达到 coverage 下限。
4. 将三头 calibration 的不确定性区间在验证个体冻结，测试个体只做一次评估。没有区间覆盖与宽度就不能称校准。
5. 继续保留合成与观察数据边界，未有真人逐人反事实、真实擦除、Rust/第二实现哈希和外部成本测量前，不改变 `PARTIAL/BLOCKED`。

## 结论

R19 的读数和 payload 记录比 R18 更完整，但 dynamic gate 仍不稳定且尾部受损。当前证据支持继续修复成本合同和按人校准，不支持动态个性化策略已经胜过同预算强基线。


## review04.md

# R19 review04 — independent audit and provenance boundary

Status: `PARTIAL`

Release gate: `BLOCKED`

## R19 additions checked

R19 exp02 adds `independent_replay_audit`, a second pass over emitted event rows. It recomputes raw loss, read count, false and missed recovery counts, read schedule, and a byte digest. The audit is useful for catching aggregation mistakes and is explicitly described as not being a second policy implementation. The result also records a seed ledger and remains synthetic `PARTIAL/BLOCKED`.

## What remains unresolved

1. **The audit is not an independent implementation.** It receives the already-produced rows, uses the same JSON canonicalization and SHA-256 representation, and checks summaries after the policy has run. It cannot catch a shared policy-state bug, future leakage in the policy, or an event-order bug shared by the generator and audit.

2. **Potential future outcomes remain in `Event`.** The policy replay still receives an object containing both potential arm outcomes. The comments state that policies use only the selected outcome, but the function boundary does not enforce this. `future_features_used=false` is a declaration, not an isolation test.

3. **No multi-agent concurrent writes.** R19 has no agent ID, judgment ID, version conflict, compare-and-swap, lock order, or crash/restart path. It only replays one synthetic ledger sequentially. The new audit cannot evaluate lost updates, merge conflicts, or stale derived summaries.

4. **No source/version/withdrawal negative controls.** The event rows do not model two unrelated roots sharing a source, a superseded version, an event-level withdrawal versus source-wide withdrawal, or a derived summary that must be purged. Main `withdrawal_closure` therefore remains untested for over-deletion and residue.

5. **Hash stability was not extended to all R18/R19 outputs.** R17's strong-baseline replay now avoids `hash(policy)`, but R18 personalization still uses `hash(c)%97` for bootstrap seeds. Cross-process full-result hashes differed under `PYTHONHASHSEED=1` and `2`. R19 does not add a subprocess test for this existing path.

6. **No Rust or durable storage.** Python in-memory replay remains the only implementation. Storage cache, serialized database, deletion, and cross-language parity are still `BLOCKED`.

## R19 acceptance gate

The next implementation must expose a restricted `Observation(cue, action, reward)` object to policies and keep potential outcomes in a separate simulator. It must run a separate canonicalizer over event-level outputs, include three agents and conflicting writes, and record accepted/rejected/conflicted/overwritten transitions. It must distinguish event withdrawal, version supersession and source-wide withdrawal, then replay after a simulated crash. A fixed digest must replace every salted `hash(...)` seed and a subprocess test must cover all result-producing modules.

R19's audit is a useful consistency check, but it does not promote the shared-memory, withdrawal or dual-implementation claims. Status remains `PARTIAL/BLOCKED`.


## review05.md

# R19 review05 — 读取与存储成本

状态：`PARTIAL`；发布门：`BLOCKED`。

## 本轮独立审查

本轮检查同预算是否同时约束读取次数、payload 扫描、序列化、写回和估值计算。实验03只锁定读槽位，payload 成本仍不等价。任何仅凭交互次数宣布胜出的结果都不通过，release_gate 继续 BLOCKED。

## 审查结果

本轮审查只核对协议、输入过滤、指标定义和证据边界，没有把历史回执或目录存在当作实验通过。与前轮相比，本轮主题是“读取与存储成本”，不复用前轮结论。所有可复现脚本应保存 seed、预算、版本和输入哈希，并在写入前重新读取事件账本。

## 不能外推的内容

当前证据仍不足以支持“动态记忆普遍优于始终读取、强化学习或滑动窗口”，也不足以证明记忆结构决定人格或意识。公开观察数据只能支持相应的观察性预测，合成结果只能支持模拟条件下的算法比较。

## R19 放行条件

只有在冻结设计后，用未参与调参的逐人未来账本完成同预算强基线比较，报告 paired effect、最差个体、CVaR、覆盖率、成本与同时置信界，并完成独立重放和撤回审计，才可以从 `BLOCKED` 进入下一次审查。否则保留 `PARTIAL/BLOCKED`。
