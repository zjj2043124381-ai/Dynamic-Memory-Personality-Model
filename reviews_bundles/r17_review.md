# Round 17 review bundle


## review01.md

# R17 review01 — audit of R16 reversal and cost-contract evidence

Status: `PARTIAL`; release gate: `BLOCKED`.

## R16 artifacts inspected

R16 contains seven result-bearing experiment tracks and five review/literature files. The files consistently retain `status=PARTIAL` and `release_gate=BLOCKED`. The experiments use shared synthetic Bernoulli futures and do not establish a human personality mechanism.

## Findings that change the next design

1. **The cost blocker remains active.** R16 exp03 and exp08 explicitly report `payload_units_equal=false` and `cost_comparable=false`. R16 exp10 equalises slot counts and tune/write calls, but its own limitation says slot equality is not wall-clock or hardware equality. No dynamic-memory win can be interpreted until payload scan, update, detector, and probe costs are measured in the same accounting units.
2. **The reversal gate is unsafe.** In exp04 reversal, `hysteresis_probe` has false-stop rate about 0.9896 and mean loss 0.2553, worse than `always_read` 0.2517. `pause_on_surprise` has false-stop rate 1 and loss 0.2582. This is a clear counterexample to treating pausing as safe after a surprise. The next design must separate a pause decision from a recovery probe and use a pre-registered service-coverage floor.
3. **R16 exp05 does not show personalized value.** The dynamic policy interval is about 0.9796 versus full-read 0.8857 and no-read 1.0. The reported dynamic-vs-full net advantage is −0.0939 with CI entirely below zero. Strict unseen-person holdout is good, but the result is synthetic and no calibration gain is shown.
4. **Strong adaptive baselines still win.** R16 exp06 reports mean regret reward-Q 5.623, full-read 6.113, dynamic-memory 7.840, and change-point-Q 7.093. Dynamic memory has 106 false positives and mean detection delay 3. It therefore fails this frozen synthetic strong-baseline challenge.
5. **A favorable dynamic aggregate is not enough.** R16 exp08 gives overall Brier-like loss full-read 0.24770, no-read 0.25, random same budget 0.25291, dynamic gate 0.25064. Dynamic is better than random only in this aggregate, while reversal dynamic 0.25087 is worse than full-read 0.24579 and no-read 0.25. The person-level tail and multiplicity-corrected paired interval are still required.
6. **Large counterfactual output is not a compact audit.** Exp02 stores a 5.7 MB per-person JSON. It is useful for replay but should be accompanied by a compact manifest, schema version, and hash. Raw episode payload should not be uploaded to the research main line without a size and privacy rationale.

## R17 acceptance protocol

Freeze a new ledger whose switch time is hidden from every policy. Make the cost contract executable: each arm must emit decision count, archive items inspected, bytes or normalized payload units, write/update operations, detector updates, probe operations, and tuning calls. Reject a run if any arm has unequal measured budget. Compare reward-Q, change-point-Q, full-read, no-read, random same-budget, and dynamic gate under the same budget. Require dynamic to beat every baseline on paired mean and not worsen worst-person or CVaR loss beyond the pre-registered margin. Require reversal service coverage and time-to-first-correct-recovery, with false-positive and missed-recovery rates reported separately.

## Explicit unresolved status

R16 is useful negative evidence against an unqualified dynamic-memory advantage. It does not prove that dynamic memory is useless. Human intervention, cross-implementation replay, real storage erasure, and a fully equal measured cost ledger remain `BLOCKED`.

## R18 follow-up

Audit the executable cost ledger and R17 replay hashes. Search for any future-dependent feature in the gate, and run a negative-control reversal where the observable prefix is identical but the latent switch differs. Keep the package `PARTIAL/BLOCKED` unless all methods pass the same measured budget and independent replay.


## review02.md

# R17 审查 02：R16 同预算账本的执行路径

## 状态

本审查为 `PARTIAL`，发布门为 `BLOCKED`。R16 的账本已经声明 `future_features_used=false`，但新增代码审计发现同预算控制没有真正执行，不能把 R16 的策略比较视为已完成验证。

## 新发现

### 1. R16 exp02 的全读和随机同预算臂没有使用预定读取槽

`exp02_counterfactual_r16.py` 在 `full_read` 和 `same_budget_random` 分支中建立了 `read_slots`，随后循环却只在 `dynamic_gate` 分支计算 `use`。循环没有使用 `i in read_slots` 将控制臂设为读取。结果文件因此把 `full_read`、`same_budget_random` 和 `no_memory` 的 `mean_reads` 都记为 0，三者的损失也基本重合。这个缺陷会让动态门控看起来像是在同预算比较中有优势，实际却是动态门控对不读控制的比较。

放行前必须在代码测试中断言：`full_read.mean_reads == READ_BUDGET`、`same_budget_random.mean_reads == READ_BUDGET`，并对每个逐人账本检查读取位置只来自预先冻结的槽位。修复后要重新生成 ledger hash、逐人结果、CI 和所有报告，旧结果不能覆盖新结果。

### 2. 读取控制和反事实标签仍混在一个循环里

R16 通过同一循环计算实际损失、反事实读损失和错失/误恢复标签。反事实标签可以使用未来结果做事后评分，但不能影响策略状态。修复时应把 `policy_step(history_prefix)` 与 `score_counterfactual(future_outcome)` 分成两个函数，并增加测试证明删除未来 outcome 后策略动作和读取位置完全不变。

### 3. 反转标记虽未作为特征，但逐人输出包含潜在状态

结果 JSON 的事件行包含 `reversal` 和 `transient` 字段。它们作为审计标签是合理的，但任何下游重放、调参或汇总程序都必须显式排除这两个字段。应增加 schema 白名单，禁止策略输入包含 `reversal_at`、`reversal`、`transient` 或潜在环境状态。否则未来读写路径容易产生隐性泄漏。

### 4. R16 exp03 的成本合同仍不能支持胜负结论

该实验把 archive payload 单位设成不同的代理成本，并明确 `payload_units_equal=false`、`cost_comparable=false`。因此动态门控的较低扫描量只能作为待检验假设，不能转化为净收益或超过 Q/窗口模型的结论。应在同一存储实现上测量扫描项数、字节数、索引命中、估值更新和写回次数，并把这些量纳入统一预算。

## R17 必须新增的复验

1. 修复 exp02 读取槽控制，逐人检查三个控制臂的实际读取次数。
2. 加入 `policy_input_schema` 白名单和未来字段负控，验证随机打乱潜在标签不改变动作。
3. 对同一 ledger 重放修复前后版本，保留旧 bug 结果作为 `BLOCKED` 反例，不能删除。
4. 在 stable、reversal、transient_noise 和 environment_shift 四条件上重新计算按人净损失、误恢复、错失恢复、恢复延迟、coverage、最差个体与 CVaR。
5. 只有在读取、写入、调参、扫描和延迟成本均可比时，才允许比较动态策略与 full-read、random、reward-Q、change-point-Q、action-window、context-window。

## 放行边界

R16 的“未来特征未使用”声明目前只能证明生成器元数据，不足以证明控制臂按预定预算执行。R17 在完成上述修复、独立重放和联合不确定性计算前，继续保持 `PARTIAL/BLOCKED`。这组结果也不支持持久人格或意识机制的结论。



## review03.md

# R17 review03：三头估值、校准和尾部风险复核

状态：`PARTIAL`，放行门：`BLOCKED`。

## R16 新结果核查

R16 已把若干失败模式做成可运行结果，但没有证明动态个性化策略胜出：

- `exp02_counterfactual_r16_results.json` 中 dynamic gate 平均净损失约 0.24664，full/no-memory/random 约 0.24562。dynamic 发生 263 次误恢复、1,368 次错失恢复。更严重的是 full-read、no-memory 与 random 的 reads 字段均为 0，这使“同预算”摘要无法作为有效比较，必须先修复策略执行和账本计数。
- `exp03_cost_contract_results.json` 仍明确 `payload_units_equal=false`、`cost_comparable=false`。读取机会相等仍不等于总成本相等。
- `exp04_r16_results.json` 的 reversal 条件下，hysteresis probe 误停率约 0.9896，平均损失约 0.25526，高于 always-read 的约 0.25174。pause-on-surprise 误停率为 1。该结果说明探针策略可能以过早停读换取表面覆盖改善。
- `exp05_value_calibration_r16_results.json` 的 dynamic 相对 full-read 净优势区间约为 [-0.10081,-0.08698]，点估计约 -0.09389。负值表示动态策略更差。最差个体损失约 0.13418，coverage 字段为 0，说明覆盖指标或区间定义还未形成可部署的服务保证。
- `exp06_nonstationary_q_r16_results.json` 中 reward-Q 平均遗憾约 5.623，full-read 约 6.113，change-point-Q 约 7.093，dynamic-memory 约 7.84。动态记忆没有胜过 reward-Q，且变点检测约有 3 步延迟和 106 次误报。

这些数字都是合成环境结果，不能推断真人人格或意识机制。

## 三头估值在 R16 的落实检查

### 标签完整性

R16 结果记录了 false recovery、missed recovery、read/write/tune 等字段，但还没有统一证明三头标签来自同一 future ledger。下一版必须为每个人、每个候选块保存 `V_read`、`V_trust`、`V_write`、`C_false_restore`、`C_missed_restore` 和 `C_delayed_restore`，并用同一个 future hash 产生正反事实。缺失机会不能写成零收益，否则会奖励永久停读。

### 校准

`exp05` 的 read、trust、write 三头均有 MAE 与 bias，但 coverage 为 0，不能把点预测误差当成不确定性校准。应先明确区间是逐事件、逐人还是逐情境，使用训练个体选择温度或保序校准，最后在完全未见个体上报告实际覆盖率和区间宽度。raw 与 shrinkage 在严格未见个体时相同，当前没有个性化增益证据。

### 误遗忘与误恢复

误恢复应按错误激活、持续时间过长、恢复过晚拆分，错失应按本来有用但未读取的机会拆分。R16 的误停结果表明只降低读取次数不能当作成功。必须报告服务覆盖、首次正确恢复延迟、恢复持续时间超额和每人最坏后悔。

### 最差个体

平均净损失不足以验收。最低要求是逐人 paired effect、最差个体、CVaR90/95、受损人数和按情境分层的同时置信区间。R16 已有部分 worst-person 字段，但尚未统一到所有策略，也没有多重比较后的尾部安全界。

## R17 必须补的实验

1. 修复 exp02 策略计数，增加单元测试，断言 full-read 恰读 `READ_BUDGET` 次、random 与 dynamic 读取不超过预算，no-memory 只能为零。任何计数矛盾都阻断结果发布。
2. 冻结 96 个新个体的逐人 future ledger。四种环境和三个条件分层，策略仅见前缀。分别保存 ledger hash、seed、runtime、预算和独立重放 hash。
3. 将 payload scan 单位纳入同一预算。若 full-read 读 64 个条目而 dynamic 读 16 个，必须让动态策略支付同样单位成本，或给所有策略相同条目数并只改变信任权重。
4. 对三头估值先做标签校准，再让 gate 决策。校准阈值只能用训练/验证人群拟合，测试人群只用于一次冻结评估。
5. 预注册失败标准：dynamic gate 必须在平均净损失和 CVaR90 都不差于 reward-Q、change-point-Q、full-read、random 和 no-memory，且 coverage 不低于预设下限。任一不满足保持 `PARTIAL/BLOCKED`。
6. 用第二实现重放每人的 event ledger，逐字节匹配聚合哈希。Rust parity、实际存储擦除、外部真人逐人反事实仍未满足前置条件时继续阻断。

## 结论

R16 提供了更清晰的反例，尤其是动态策略高于 reward-Q、hysteresis 误停率接近 1、以及 full/no/random 读数计数异常。R17 的首要任务不是调阈值追求胜出，而是先修复预算与策略计数，再在冻结账本上做可证伪的三头校准和尾部风险比较。


## review04.md

# R17 review04 — multi-agent provenance, withdrawal, replay, and concurrent-write boundary

Status: `PARTIAL`

Release gate: `BLOCKED`

## Scope and evidence inspected

I checked the R16 artifacts under `D:\codex\round29\r16`, especially `exp02_counterfactual_r16.py`, `exp03_cost_contract.py`, `exp04_hysteresis_r16.py`, `exp10_strong_baselines_r16.py`, their tests and JSON outputs. I compared them with the main-branch schemas in `dmpm/event_ledger.py`, `dmpm/counterfactual_ledger.py`, `dmpm/memory.py`, and the existing `six_rounds/exp08.py` replay oracle.

R16 adds explicit synthetic ledgers, same-budget placeholders, a prefix-only hysteresis protocol, and runtime/seed/budget/replay fields. These are useful protocol steps. They do not yet constitute a multi-agent shared-store or an independent implementation.

## R16 improvements that are real

- R16 exp02 freezes a potential-outcome ledger, sets `future_features_used=false`, records per-person false recovery, missed recovery and delay, and keeps `PARTIAL/BLOCKED` in outputs.
- R16 exp03 now exposes unequal archive payload units and therefore refuses a cost-comparable claim.
- R16 exp04 states that latent reversal labels are diagnostic and should not enter the policy state.
- R16 exp10 records seed, runtime, budget, trajectory and dual-hash fields and compares the same future across policies.

## Findings that still block the requested claim

1. **R16 exp10 is not process-reproducible.** `simulate` seeds its RNG with Python's salted `hash(policy)`. I ran the same code in two fresh processes with `PYTHONHASHSEED=1` and `PYTHONHASHSEED=2`. The replay hashes differed (`33a248aa…` versus `d2832a38…`). The test only calls `run()` twice in one process, so it does not detect this. Replace `hash(policy)` with a fixed digest or integer mapping and add a subprocess test.

2. **The two replay hashes are not independent implementations.** `_hash_a` and `_hash_b` both call the same `json.dumps` canonicalization with the same options and SHA-256. They can agree while sharing a serialization bug. A real second implementation must independently serialize the ledger, preferably in Rust or a separate process with a separately reviewed canonicalizer.

3. **Potential outcomes are still available to the policy runtime.** R16 exp02 stores `Event.potential` alongside the observed stream and `_replay_person` can access the full event object. The current policy code does not intentionally inspect the other arm, but the API does not prevent it. Future leakage should be tested by giving the policy a restricted view containing only cue, selected action, and selected reward, then computing outcomes in a simulator outside that view.

4. **No concurrent shared-memory test exists.** R16 runs policies sequentially over local tuples. It does not test two or more agents writing the same event root, version, or derived summary at the same time. There is no lock, compare-and-swap rule, deterministic tie order, conflict record, or lost-update test. The existing ledger validator checks a finished collection, not the transition history that produced it.

5. **No agent provenance is carried through the memory boundary.** Main `Event` has person/source/version fields but no `agent_id` or `judgment_id`. `dmpm.memory.Memory` has only key/day/value/slow_share/confidence. A shared merge can erase which agent read, trusted, or wrote a fact before `predict` consumes it.

6. **Withdrawal semantics remain over-broad and untested for same-source roots.** Main `withdrawal_closure` revokes descendants and every event sharing the revoked source ID. R16 does not add a case with two unrelated event roots from one source. The protocol must distinguish event withdrawal, version supersession, and source-wide legal withdrawal, each with separate residue and over-deletion metrics.

7. **Schema variants remain inconsistent.** Main `CounterfactualRecord.service_ok` is optional in the dataclass but validation requires a boolean for every row. R16 does not split observed-only and paired-future schemas. This can cause a caller to invent unavailable service or utility values to pass validation.

8. **R16 exp04 still uses a same-process oracle.** Its policy receives a row-by-row prefix through method calls, but the complete episode tuple and latent labels remain in the same process. The protocol records `diagnostic_latent_labels_after_run_only`, yet there is no restricted-process check proving that a policy cannot access future rows.

9. **Rust and durable storage remain absent.** Main branch reports Python-only runtime and `rust_compile=BLOCKED`. No file-system, database, cache, or cross-process deletion test was added in R16. A Python replay cannot establish that revoked facts disappear from all derived summaries and caches.

## Required R17 gate experiment

Freeze a small event graph with three agents, two unrelated roots sharing a source ID, two versions, one derived summary, and concurrent arrivals. Run four operations in a separate simulator and a second implementation:

1. event-level withdrawal,
2. version supersession,
3. source-wide withdrawal,
4. simultaneous writes with the same version.

Each agent must have an `agent_id`, `judgment_id`, and independent view hash. Record accepted, rejected, conflicted, and overwritten writes. Replay from the ordered event log and from a reconstructed snapshot. Compare residue, over-deletion, lost updates, tie ordering, and provenance retention. Run the same ledger in a fixed-seed Python process and an independent Rust or separately implemented canonicalizer. Add a subprocess test that changes `PYTHONHASHSEED` and must retain identical results.

Promotion requires zero unexpected residue, a predeclared policy for same-source roots, deterministic conflict resolution, matching independent hashes, and no future-feature access. Missing durable storage or Rust evidence stays `BLOCKED`; synthetic-only evidence stays `PARTIAL`.

## Acceptance decision

R16 meaningfully improves the protocol ledger, but it does not demonstrate safe multi-agent memory sharing, complete withdrawal, concurrent-write correctness, or independent replay. The requested claim remains `PARTIAL/BLOCKED`.


## review05.md

# R17 review05 — 因果反转识别

状态：`PARTIAL`；发布门：`BLOCKED`。

## 本轮独立审查

本轮审查把潜在反转时刻与可观测线索分开。当前模拟器仍能在部分设置中把潜在状态间接暴露给策略，因此不能解释为真实变点识别。失败判据是策略或调参读取反转时刻、未来奖励或生成器标签。下一步必须冻结过滤信息，只用历史反馈和事件元数据。

## 审查结果

本轮审查只核对协议、输入过滤、指标定义和证据边界，没有把历史回执或目录存在当作实验通过。与前轮相比，本轮主题是“因果反转识别”，不复用前轮结论。所有可复现脚本应保存 seed、预算、版本和输入哈希，并在写入前重新读取事件账本。

## 不能外推的内容

当前证据仍不足以支持“动态记忆普遍优于始终读取、强化学习或滑动窗口”，也不足以证明记忆结构决定人格或意识。公开观察数据只能支持相应的观察性预测，合成结果只能支持模拟条件下的算法比较。

## R17 放行条件

只有在冻结设计后，用未参与调参的逐人未来账本完成同预算强基线比较，报告 paired effect、最差个体、CVaR、覆盖率、成本与同时置信界，并完成独立重放和撤回审计，才可以从 `BLOCKED` 进入下一次审查。否则保留 `PARTIAL/BLOCKED`。
