# Round 16 review bundle


## review01.md

# R16 review01 — reversal loss and cost-fair strong baselines

Status: `PARTIAL`; release gate: `BLOCKED`.

## Scope checked

The current `main` report is `ROUND15_REPORT.md` at blob `88db2ae66e692c4608bc04bf74c3110e80d95d80`. It explicitly says the R1–R15 package is a sequential evidence package, not fifteen independent replications. The first-order claim remains unresolved: a dynamic memory gate has not beaten full-read, no-read, reward-Q, change-point-Q, action-window, and context-window under a verified equal total cost.

## Findings

1. **The budget contract is incomplete.** Equal read opportunities do not imply equal work. The equal-budget track records `memory_item_cost_equal=false` and `cost_comparable=false`. A policy can appear better by scanning fewer archive items while paying an unmeasured payload cost. The next replay must charge read, payload scan, write, tuning, detector updates, and recovery probes in one frozen unit ledger.
2. **The reversal is still partly a latent-state exercise.** A valid reversal test must provide the policy only prefix observations, never the true switch index or future potential outcomes. It must publish switch detection delay, false-positive rate, missed reversals, and recovery duration. Negative `recovery_delay` fields from earlier rounds are definition failures and must be rejected by validation rather than averaged.
3. **Dynamic memory has not beaten the strongest adaptive baselines.** The reported synthetic 16-seed setting has approximate regret 19.866 for dynamic memory, 12.262 for reward-Q, 11.761 for change-point reset, and 13.297 for local-step Q. The corrected per-arm BOCPD sidecar improves accounting but does not convert this into human or deployment evidence.
4. **Per-person benefit is heterogeneous.** Aggregate improvement can coexist with a harmed-person tail. The next result must pre-register paired per-person effects, worst-person loss, CVaR or a clearly defined lower-tail metric, service coverage, and a simultaneous confidence bound. Reporting only a mean can hide the reversal subgroup.
5. **Calibration and selection are confounded.** Strict unseen-person holdout made raw and shrinkage estimates identical in the existing calibration track. Any personalization benefit must be measured on people never used for tuning and compared with a population prior under identical tuning and evaluation budgets.
6. **No causal personality claim follows.** CaSiNo is observational negotiation data. It can test leakage-safe prediction and ledger import, but it cannot validate persistent personality, memory-caused behavior, or a human intervention effect.

## R16 falsifiable correction

Freeze one person-level future ledger before fitting. Include stable, abrupt reversal, and transient-noise conditions. Compare full-read, no-read, random same-budget, reward-Q, change-point-Q, and a three-head read/trust/write gate. Give every method the same maximum decision, read, payload, write, tune, and detector-update budgets. The gate may see only prefix observations and a pre-registered metadata schema. Require the gate to pay a recovery probe cost and report a coverage floor. A method passes only if its paired mean is better than each strong baseline after multiplicity correction, its worst-person and CVaR losses do not exceed the baseline by the safety margin, and all cost ledgers match exactly.

## Required artifacts before release

- Immutable per-person future ledger with seed and generator hash.
- Runtime, dependency, budget, and seed ledger.
- Independent replay with a second implementation or hash-checked reconstruction.
- A negative-control reversal whose switch time is unobservable to all policies.
- Tests rejecting future-feature access, negative delays, unequal payload costs, and missing person IDs.
- Explicit `PARTIAL`/`BLOCKED` fields when any external person-level ledger, real storage erasure, Rust parity, or cost measurement is absent.

## Next task for R17

Audit whether the proposed ledger and cost contract can detect accidental future leakage and whether the paired per-person confidence procedure remains valid under multiple reversal strata. Do not claim completion until an independent replay agrees byte-for-byte.


## review02.md

# R16 审查 02：未来泄漏、按人留出与反转观测过滤

## 结论

当前证据仍为 `PARTIAL`，放行门为 `BLOCKED`。R15 的实验包已经把同一未来账本、反事实差值和若干强基线写进测试，但它没有证明动态记忆在情境反转后优于同预算基线。主要原因是实验之间对“未来不可见”“按人留出”和“恢复时机可观测”的约束不完全相同。

## 发现

1. **未来账本和调参边界必须分离。** 生成潜在结果后再把反转时刻、真实环境状态或未来收益写入门控特征，会造成目标泄漏。主实验只能向策略暴露当前事件、历史反馈、来源和已发生时间。未来账本可以用于事后计分，不能进入调参、停止、恢复或阈值选择。建议测试对每一条特征做 `history_at(t)` 截断，并在反转时刻替换为同分布的未反转样本作负对照。

2. **按人留出尚未充分保证个体独立。** 随机按事件切分会让同一人的习惯、来源、对话关系或派生摘要同时出现在训练和测试。对人格或个性化结论，最小要求是按人完全留出。若同一人有多个事件根、对话伙伴或媒体来源，应按连通分量一起留出。训练元数据也不能包含测试人的 ID、归一化统计量或人工阈值。

3. **情境反转的“可观测时间”仍是混淆点。** 反转发生的潜在时间只可用于生成和事后分层，不能直接触发删除或恢复。报告必须同时给出检测延迟、提前误报、漏检、恢复后持续时长和恢复机会覆盖率。若一个策略长期停读，它可能因不行动而看起来安全，故必须报告错失有用记忆的损害和首次正确恢复延迟。

4. **反转、暂态噪声和稳定情境应共享同一未来。** 当前各实验存在不同生成器、种子和成本定义。应对同一人、同一事件顺序、同一随机未来运行全读、不读、随机同预算、奖励 Q、变点 Q、动态门控六个策略，并冻结调参集后再在未见人的反转、短暂噪声、稳定和环境转移条件上计分。

5. **“同预算”必须包含读取负载。** 仅固定读取次数不足以等价。应分别记录读取次数、扫描记忆项数、写入次数、估值更新次数、恢复探针次数和延迟成本。若动态门控通过少读而获益，应把少读收益与预测误差收益分开。实验 03 已标出 `memory_item_cost_equal=false`，因此不能据此宣称胜过滑动窗口或强化学习。

## 建议的 R16 首轮修正

- 预注册四种条件：stable、abrupt reversal、transient noise、environment shift。
- 冻结按人训练/验证/测试划分，另建按连通分量的严格负对照。
- 对每个人生成一次未来账本，所有策略共享该账本和动作预算。
- 只允许使用 `history_at(t)` 中已发生的信息，禁止读取 latent regime、true reversal time 或未来奖励。
- 预先规定主要终点为按人净损失差、最差个体损失、CVaR、coverage、false recovery、missed recovery 和 time-to-first-correct-recovery。
- 使用同一读取、写入、调参和扫描成本，若无法做到则标记 `BLOCKED`，不做胜负排名。
- 进行独立重放，比较逐人账本哈希和双实现摘要，失败时保留原始反例。

## 不足与放行条件

仍缺真实逐人反事实、跨来源时间隔离、完整成本账本、独立实现以及可复核的真人干预数据。只有在新实验完全隔离未来信息、按人留出、通过同预算负对照并报告联合不确定性后，才能把 `PARTIAL` 推进到更高证据等级。即便如此，持久人格机制和“结构决定意识”仍不能由行为预测实验单独推出。



## review03.md

# R16 review03：三头估值网络与情境反转

状态：`PARTIAL`，放行门：`BLOCKED`。

## 已核查内容

R15 报告把决策拆成读取、信任、写入、遗忘和恢复几个头，并要求下一实验同时报告错失损害、误恢复损害、延迟恢复、写入污染和服务覆盖。现有结果仍不能把三头估值网络解释为人格机制，也没有证明它在同预算下胜过奖励 Q、变点 Q、动作窗口、情境窗口或全读策略。

现有审查中最关键的反例是：

- 实验 03 只锁定每人读取机会，未锁定记忆条目扫描或 payload 大小，`memory_item_cost_equal=false`、`cost_comparable=false`。因此少读带来的微小优势可能只是少付成本。
- R15 的校准在严格未见个体留出下，raw 与 shrinkage 结果相同，不能据此宣称个性化校准增益。
- 恢复探针把误恢复与错失恢复分开，但长期停读会通过减少尝试获得表面安全，需要同时报告覆盖率和首次正确恢复延迟。
- 情境反转时，模型可能把旧习惯的失效误判成整份个人记忆失效，造成新信息学习受损。反转真值必须在生成器内部冻结，模型只能看到当时已付费的历史和反馈。

## 三头模型应学习的标签

对每个候选记忆块 m、当前时刻 t 和人 i，冻结逐人未来账本后计算：

1. **读取增量价值** `V_read`。在相同后续随机数下，读取 m 与不读取 m 的未来任务损失差，减去测量的读取成本。
2. **信任增量价值** `V_trust`。保持读取动作相同，只改变该块的权重，计算错误接受和正确拒绝的变化。
3. **写入增量价值** `V_write`。保持当前决策相同，只允许或拒绝新事件改变长期状态，计算未来污染、重复识别和新知识学习的净变化。
4. **恢复代价** `C_restore`。把恢复拆成错误激活、持续时间过长、恢复过晚三项，不把三者合为一个事后损失。
5. **错失代价** `C_miss`。在本来应读取的未来区间记录未读取造成的损失，并记录服务覆盖。若没有可辨识的恢复机会，标签应为缺失而不是零。

训练标签必须来自同一未来、同一预算、同一随机种子。不能用潜在反转时刻、未来奖励或模拟器内部状态作为输入特征。

## 可运行的 R16 实验设计

### 条件

- stable、abrupt reversal、transient noise、gradual drift 四种环境。
- 每种环境至少 64 个未见个体，训练、阈值选择和测试个体完全分离。
- 统一 action、read、write、tune 和 archive-payload 单位预算。每次读取固定条目数或按条目数计费，不能只比较读取次数。
- 反事实成对回放。每个个体的潜在未来在拟合前生成并哈希，模型只接收前缀观察。

### 策略

全读、全停读、同预算随机、奖励 Q、变点 Q、动作滑动窗口、情境滑动窗口，以及三头 gate。三头 gate 要求先预测 `V_read`，再预测 `V_trust` 和 `V_write`，每个头有独立阈值，增加一个总风险护栏。阈值只能在训练/验证个体上冻结。

### 主指标

- 每人平均净损失和 paired effect。
- 最差 10% 个体、CVaR95、受损人数和服务覆盖率。
- 误恢复率、错失率、首次正确恢复延迟、恢复持续时间超额。
- 记忆 payload 访问量、条目扫描量、写入次数和调参成本。
- 95% 配对置信区间与预先登记的多重比较校正。

### 失败判据

任一强基线在同预算下平均净损失更低，或三头策略的最差个体损失显著增加，均判定三头策略未胜出。即使平均值改善，只要读取成本未等价、未见个体没有独立留出、或未来泄漏审计失败，发布门仍为 `BLOCKED`。

## 代码检查清单

- 事件账本必须保存 `person_id,event_id,source_id,observed_at,eligible_at,version,withdrawn_at`，并禁止未来字段进入特征哈希。
- 训练、阈值选择和测试使用不同 person split。所有候选策略读取同一 future ledger。
- 以统一 `BudgetLedger` 记录 read/tune/write/payload 单位。测试必须断言每个策略的预算完全相同。
- 对恢复和撤回保留事件溯源，重建状态必须与增量状态哈希一致。Rust parity 或真实擦除未验证前继续 `BLOCKED`。
- 输出应包含 `status: PARTIAL` 和 `release_gate: BLOCKED`，禁止写入 `COMPLETE`。

## 结论

R16 的可证伪目标是让三头网络在相同 payload 成本下同时降低平均净损失和最差个体损失，并保持可接受覆盖率。现有证据只能支持“分开估计读取、信任和写入价值值得测试”，不能支持“估值网络已经学会何时个性化”或“动态记忆已胜过强基线”。


## review04.md

# R16 review04 — shared memory, provenance, withdrawal, and dual implementation

Status: `PARTIAL`

Release gate: `BLOCKED`

## Files inspected

- `dmpm/event_ledger.py`
- `dmpm/counterfactual_ledger.py`
- `dmpm/memory.py`
- `six_rounds/exp08.py`
- `tests/test_event_ledger_schema.py`
- `tests/test_memory.py`
- `tests/test_public_memory.py`
- `tests/test_six_exp08.py`
- `P0_REAL_LEDGER_BLOCKED_2026-12-31.md`

The current main branch contains Python implementations and standard-library tests. A repository tree search found no Rust implementation or Rust test target. `six_rounds/exp08.py` explicitly reports `runtime = "Python only"` and `rust_compile = "BLOCKED"`.

## What is implemented

`Event` records carry `person_id`, `event_root`, `source_id`, integer `version`, parent IDs, validity and availability times, feedback delay, revocation and supersession flags, and a required derivation hash. `validate_ledger` checks duplicate IDs, missing parents, parent availability order, and cyclic lineage. `active_at` filters validity, availability, revocation, and supersession. `withdrawal_closure` propagates a withdrawal to descendants and also to every event with the same `source_id`.

`CounterfactualRecord` contains person, decision, event, source and paraphrase identities plus state, policy, read/trust/write/forget/restore actions, utility branches, service outcome, runtime/seed/budget/code hashes, and result hash. `validate_records` rejects duplicate arms, split identity mismatches, missing hashes, non-finite values, incomplete paired labels, and inconsistent runtime/seed/budget/code hashes. `validate_split_closure` prevents person, event, source, and paraphrase identifiers from crossing a split.

`exp08` has a useful Python-only oracle comparison. It compares an incremental ledger with a reconstruction replay over 500 random arrival patterns, checks exact decimal arithmetic, delayed parents, withdrawals, and capacity overflow. This is a synthetic implementation check, not evidence about real multi-agent coordination or storage erasure.

## Findings that block a stronger claim

1. **Memory objects are not provenance-aware.** `dmpm.memory.Memory` stores only key, day, value, decay share, and confidence. `predict` accepts a sequence of these objects and an optional match map. It has no person, agent, event-root, source, version, parent, withdrawal, or derivation hash. The separate event ledger is therefore not enforced at the point where a prediction reads memory. Two agents can receive the same value with different source status and become indistinguishable to `predict`.

2. **No agent-level shared-memory model.** The schemas have `person_id`, but no `agent_id`, independent judgment ID, merge operation, quorum policy, or conflict-resolution record. Existing six-agent claims are synthetic probability calculations. They do not test six running agents writing, reading, withdrawing, and replaying the same page or store.

3. **Withdrawal is broader than the schema makes explicit.** `withdrawal_closure` revokes all events sharing a `source_id` with any revoked event, then recursively revokes descendants. This can be correct for a source-wide legal withdrawal, but it can also erase unrelated event roots from the same source. The policy is not parameterized and the tests do not include a same-source unrelated-root counterexample. The report should distinguish source-wide erasure from event-level correction.

4. **Observed and paired labels are not cleanly separated.** `CounterfactualRecord.service_ok` is annotated as optional, but `validate_records` requires it to be a boolean for every record, including `label_status == "observed_future"`. Conversely, `labels` requires paired utility fields even when the record is observed. This is a schema/API mismatch that can silently encourage invented values or make legitimate observed rows unrepresentable.

5. **Time and version semantics are incomplete.** `Event` requires `available_at >= valid_from` and nonnegative feedback delay, but there is no check that `available_at` equals `valid_from + feedback_delay`, no tie-order contract for same-time parent and child arrivals, and no policy for a superseded version that arrives after a withdrawal. `active_at` uses strict `cutoff < valid_to`, which is reasonable but not frozen in a cross-language contract.

6. **Dual implementation is absent.** The Python incremental/reconstruction agreement is valuable, yet both implementations live in the same runtime and share the same schema assumptions. It cannot detect a shared Python bug, memory ordering mismatch, integer serialization mismatch, or actual deletion/cache residue. Rust parity, compilation, cross-process replay, and storage-level erasure remain `BLOCKED` as stated by the repository.

7. **Tests cover only narrow synthetic cases.** The event-ledger tests cover basic active rows, descendant withdrawal, and missing parents. They do not cover same-source unrelated roots, multi-agent concurrent writes, conflicting versions, identical timestamps, replay after partial withdrawal, agent-specific views, or hash mismatch in a second implementation. The 500-pattern exp08 test covers an in-memory synthetic oracle, not a durable store.

## Required R16 experiment before any promotion

Freeze a ledger containing at least three agents, two independent source roots, two versions, one derived summary, one event-level withdrawal, one source-wide withdrawal, and a same-time parent/child pair. Compare agent-local views, merged view, and post-withdrawal replay. The primary outcomes are:

- false residue after event withdrawal and after source-wide withdrawal
- over-deletion of unrelated same-source roots
- disagreement between incremental and reconstruction replay
- provenance loss at the `Memory` prediction boundary
- conflict resolution cost and majority error under correlated agent errors

Use a third implementation or a Rust implementation for the independent replay. Freeze serialization, decimal scale, tie ordering, hash algorithm, and deletion semantics before generating outcomes. Include an explicit `agent_id` and `judgment_id` in every record, and split observed rows from paired counterfactual rows so optional fields have separate schemas. Any missing durable-store, Rust, or real multi-agent run remains `BLOCKED`; any synthetic-only result remains `PARTIAL`.

## Acceptance decision

This review does **not** accept a claim that shared dynamic memory is safe, that withdrawal is complete, or that the Python oracle proves cross-agent consistency. The current evidence supports schema-level validation and a useful synthetic replay check. It does not support multi-agent deployment, durable deletion, Rust equivalence, or personality conclusions.


## review05.md

# R16 review05 — evidence boundary and independent-round audit

Status: `PARTIAL`; release gate: `BLOCKED`.

## Scope checked

This review read the main-branch `ROUND15_REPORT.md` and its stated artifact structure. The package explicitly says that R1–R15 are sequential iterations, not fifteen independent replications. The 20-agent arrangement was a primary allocation of 5 reviewers, 5 literature agents, and 10 experiment agents, but the existence of that allocation does not establish independent evidence. Some experiment cores and synthetic generators were reused across rounds.

## Findings

1. **No personality or consciousness claim is supported.** The current package studies prediction loss, retrieval decisions, forgetting, recovery, and synthetic non-stationary streams. These observables do not identify a persistent personality mechanism, a human memory substrate, or a theory that structure determines consciousness.
2. **Round count is not replication count.** A round-specific wrapper, seed, or result file can document a new run. It does not become an independent replication when the data generator, policy family, tuning rule, and evaluation definition remain shared. The report correctly avoids that claim. Any summary that counts 15 directories as 15 confirmations must be rejected.
3. **Synthetic evidence remains the main evidence.** CaSiNo supplies observational dialogue structure and leakage audits. It cannot identify a causal memory intervention, durable trait, or individual-level counterfactual. No first-person diary, video, or clinical PTSD data are validated in this package.
4. **Cost fairness is incomplete.** Equal read opportunities do not imply equal payload scan, serialization, cache, tuning, or write cost. The experiment 03 contract marks this as `memory_item_cost_equal=false` and `cost_comparable=false`, which blocks a superiority claim.
5. **Reversal tests do not yet establish recovery competence.** A policy can appear safe by never reading. The next test must score false recovery, missed recovery, recovery delay, duration error, coverage, worst-person loss, and the cost of the decision. Latent reversal time must remain hidden.
6. **Strong-baseline comparisons remain exploratory.** Reward-Q and change-point-Q can outperform dynamic memory in the reported synthetic setting. A valid claim would require identical future ledgers, same tuning and read/write budgets, held-out reversal and transient-noise conditions, pre-registered analysis, and simultaneous uncertainty bounds.
7. **The current release is reproducible as a software package, not as a human finding.** Passing standard-library tests checks implementation contracts and replay hashes. It does not validate external data, real erasure, Rust parity, or human transfer.

## R16 failure criteria

R16 must remain `BLOCKED` if any of the following occurs: future outcomes leak into the gate, the held-out person set overlaps tuning, a baseline receives more tuning or payload budget, only mean loss is reported without per-person harm, reversal time is exposed, a missing recovery is scored as safe without coverage, or the external ledger cannot be independently hashed and replayed. It must remain `PARTIAL` if all tests pass but evidence is synthetic/observational only or if any real-storage, cross-runtime, or person-level counterfactual is absent.

## Required next experiment

Freeze one new person-level ledger before fitting. Compare full-read, no-read, random same-budget, reward-Q, change-point-Q, and the three-head read/trust/write gate. Use measured payload cost and prespecified losses for false recovery, missed recovery, delay, pollution, and service coverage. Publish paired per-person deltas, worst-person and CVaR intervals, a simultaneous confidence procedure, and an independent replay hash. Do not promote any result to `COMPLETE`.
