# Round 7 reviews


## review01.md

# R7 review01 反转、未来泄漏、同预算与按人损失

## 审查状态

**PARTIAL**。本轮源码、测试和 EXP02 结果可复核，正式外推仍被合成数据、尾部指标和持久化结果缺口阻断。

## 本轮证据

- `r7/experiments/exp02_counterfactual_r7_results.json` 记录 24 人、48 步、8 个记忆项、预算 2，暂停区间为 t=15–19，反转点范围 10–31，反馈延迟范围 2–3。结果字段写明 `synthetic_only=true`、`future_features_used=false`、`same_person_same_future=true`，并把正式状态写成 `PARTIAL/BLOCKED`。
- EXP04 `r7/experiments/exp04_hysteresis_r7.py` 的默认运行是 240 个 trial，change_at=120，feedback_delay=3。本审查直接调用 `summarize()` 得到下表，目录中没有相应持久化 JSON。
- EXP05 `r7/experiments/exp05_value_calibration_r7.py` 按人分割 48/32 人，测试 768 行，运行返回 `status=PARTIAL`。shrunk 预测在未见测试人时与 uncalibrated 数值完全相同，说明测试集没有 person adjustment。

## 四项核查

| 项目 | 具体核查 | 判定 |
|---|---|---|
| 情境反转 | EXP02 每人反转点 10–31，但 `round_config` 只把范围作为生成元数据。EXP04 reversal 环境中 hysteresis `post_reversal_error_rate=0.2333`、`recovery_delay=17`，no_hysteresis `post_reversal_error_rate=0.2167`、`recovery_delay=13`。 | 可检验反转行为，不能外推为真实恢复安全。 |
| 未来信息泄漏 | EXP02 `decide_reads` 位于 `exp02_counterfactual_core.py:103-122`，参数只有 observation、strengths、candidates、budget、rng，truth_item 只在 `:161-172` 评分。EXP04 `:277-301` 先处理固定延迟反馈再决策，汇总标记 `change_point_visible_to_policy=false` 与 `future_feedback_visible=false`。EXP05 `:192-206` 仅训练人拟合后对测试人预测。 | 未见直接未来标签进入动作。生成器预先持有全 future，且未做时间外留出与完整可见性账，仍保留审计阻断。 |
| 同预算 | EXP02 dynamic/random 都为 88 次/人、read_cost 1.7600/人，逐人配对动态胜 10、负于随机 14、平 0。full_read 为 352 次/人，不能和二者同预算比较。EXP04 random schedule 与 hysteresis 读数相等，但 no_hysteresis 在 reversal 中为 239 次、full_read 为 240 次。 | 只有 dynamic/random 和 hysteresis/random 的局部对照满足同读数。 |
| 按人损失 | EXP02 dynamic_value 平均 loss=13.3972，Q25=11.5703，最差=17.7119，false_forgetting=0.7362，false_recovery=10.9010。random_budget 平均 loss=13.3564，最差=18.9634。EXP05 测试集 policy coverage=0.7541、false_restore_rate=0.2332，但未给 CVaR95 或操作成本。 | 有逐人原始向量，可复算均值和最差人，缺少预注册尾部门和部署级按人损失。 |

## 本轮关键缺口

- 本轮 dynamic_value 对 random_budget 的平均 loss 差为 0.0409，但逐人胜负为 10 胜、14 负。平均差不能替代按人尾部与服务覆盖判据。
- EXP05 三个校准头的 MAE 为 value=0.025565、false_forget=0.017844、false_restore=0.011890，但 shrink 与 uncalibrated 完全相同，不能称为本轮校准改进。

## 结论与开封条件

本轮保持 **PARTIAL**。代码级测试通过不等于未来时序、同预算公平和按人风险已经完成验收。下一轮前需保存 EXP04/EXP05 的逐轮结果 JSON，固定所有策略的实际读取、核查和写回成本，增加变点前后分层损失、Q25、最差个体与 CVaR95，并对暂停期间的服务覆盖和恢复字段做独立测试。没有真人或部署账、撤回残留账和完整 seed/result hash 时，不能升级为安全或人格结论。


## review02.md

# R7 审查组 2：三头估值、误遗忘/误恢复与尾部复核

## 审查范围与状态

读取 `D:/codex/round15/r7/experiments/exp02_counterfactual_r7_results.json`、`exp02_counterfactual_r7.py`、`exp05_value_calibration_r7.py` 及对应测试。结果自报 `status=PARTIAL`、`evidence_state=PARTIAL/BLOCKED`，并保留三项阻断：真人验证、真实模型轨迹/计费、因果撤回与生产删除。该轮结论为 **PARTIAL/BLOCKED**，数值仅是合成压力测试。

设计固定为 24 人、48 步、8 个项目、每次预算 2，暂停 15，恢复 19。反转窗口=[0.225, 0.675]，反馈延迟=[2, 3]，异质性尺度=0.185。
同人同未来字段为 `True`，决策未使用未来字段为 `True`，`random_budget` 与 `dynamic_value` 逐人读取数相等=True。

## 三头估值与损害账

|策略|均值损失|中位数|Q25|最差个体损失|CVaR95(前5%)|均值效用|误遗忘均值|误恢复均值|读取/人|检索覆盖|服务覆盖|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|full_read|18.0937|18.1413|15.9892|21.5461 (r7_person_016)|21.5318|49.8291|0.0000|11.0537|352.0|1.0000|0.9167|
|random_budget|13.3564|13.4771|11.4450|18.9634 (r7_person_011)|18.1045|46.9915|2.6397|8.9567|88.0|0.9436|0.9167|
|dynamic_value|13.3972|12.9117|11.6502|17.7119 (r7_person_012)|17.3976|49.0856|0.7362|10.9010|88.0|0.9852|0.9167|

覆盖定义为对每个 person×t 去重后，`correct_retrieval` 的比例和该时点是否有非空 `read_items` 的比例。暂停区间使三臂服务覆盖相同，`full_read` 仍支付更多读取。

### 配对差

- `dynamic_value - random_budget` 的逐人损失差均值 **0.0409**，dynamic_value 胜/负/平为 **10/14/0**。
- `dynamic_value - full_read` 的逐人损失差均值 **-4.6965**，dynamic_value 胜/负/平为 **24/0/0**。
- 结果文件记录的跨臂最差人是 `r7_person_016`，跨臂最差累计损失 `21.5461`，最差单事件损失 `1.6156`，反转点 `15`，反馈延迟 `3`。该字段不能替代逐策略最差人，上表已分别列出。

## 收缩校准三头

`exp05` 使用 seed `20270112`、训练人 48、测试人 32、测试行 768、收缩 λ=9.75。三头分别是 `value`、`false_forget`、`false_restore`。
|头|未收缩 MAE/Bias/RMSE|收缩 MAE/Bias/RMSE|变化|
|---|---|---|---|
|value|0.025565/0.010136/0.031828|0.025565/0.010136/0.031828|0，完全相同|
|false_forget|0.017844/0.007922/0.021772|0.017844/0.007922/0.021772|0，完全相同|
|false_restore|0.011890/-0.002330/0.017061|0.011890/-0.002330/0.017061|0，完全相同|
策略输出 read_rate/coverage/precision/false_restore_rate 也完全相同=True。原因是测试人 48–79 未出现在训练人 0–47，`fit` 对未知人不生成 person adjustment，λ 只会对训练人残差收缩。该实现没有提供留出人可用的个体校准，不能把这组结果称为验证了收缩收益。

## 具体审查判定

1. 三臂共享同一未来且随机/动态读取预算逐人匹配，支持在本合成生成器内比较 `dynamic_value` 与 `random_budget`。`full_read` 的读取量为 352.0/人，其他两臂为 88.0/人，不能将 `full_read` 当同预算主臂。
2. 动态臂本轮误遗忘均值 0.7362、误恢复均值 10.9010，随机臂分别为 2.6397/8.9567。动态臂的检索覆盖 0.9852，服务覆盖 0.9167，需同时报告这两类覆盖，不能以平均损失替代。
3. 动态臂最差个体为 `r7_person_012`，损失 17.7119，其最差单事件为 2.2811（个体 `r7_person_023`）。随机臂最差个体为 `r7_person_011`，损失 18.9634。尾部差异不能从均值推断安全性。
4. 收缩校准三头在未知测试人上零变化，且没有校准集、服务概率或人级置信区间。该轮估值门保持 BLOCKED，不能升级为经过校准的部署决策。

## 放行前修正

- 引入独立 calibration 人或同一人早期校准/后期留出，使收缩项在留出决策中真正可见，并记录三头按人 MAE、偏差、RMSE、ECE/覆盖区间。
- 统一读取、核查、写回、恢复和删除成本，保留随机同预算对照。报告误遗忘、误恢复、服务覆盖、检索覆盖、最差个体和 CVaR95 的同时区间。
- 补真人纵向留出、真实模型轨迹/计费和撤回残留账后再改变状态。


## review03.md

# R7 组3审查：变点可观测性、反馈延迟与恢复回访

## 状态与证据范围

本轮只读检查 `D:/codex/round15/r7` 的现有合成实验结果和代码。主要数字来自 `experiments/exp02_counterfactual_r7_results.json`，反转门控数字来自 `experiments/exp04_hysteresis_r7.py` 的确定性摘要。结果文件把状态写为 **PARTIAL**，证据状态为 **PARTIAL/BLOCKED**，并明确 synthetic only。没有真人纵向留出、因果干预、生产模型追踪或账单证据。

## 已有数字

`exp02` 使用 24 人、48 步、8 个条目和预算 2。配置为反转窗口比例 `[0.225, 0.675]`，反馈延迟范围 `[2, 3]`，异质性尺度 `0.185`。三臂都报告 24 次 pause 和 24 次 resume。

| 策略 | 增量价值 | 总损失 | 误遗忘损害 | 误恢复损害 | 读取次数 | 最差事件损失 |
|---|---:|---:|---:|---:|---:|---:|
| `dynamic_value` | 1178.054917 | 321.533720 | 17.668595 | 261.625126 | 2112 | 28.678060 |
| `random_budget` | 1127.796457 | 320.552451 | 63.352258 | 214.960192 | 2112 | 33.628087 |
| `full_read` | 1195.897619 | 434.249647 | 0.000000 | 265.289647 | 8448 | 17.154158 |

这些损失是同一未来上的事后合成量。`dynamic_value` 误遗忘损害低于 `random_budget`，但两者读取次数相同，且 `false_recovery_damage` 仍然很高。该表不能单独证明检测到了变点。

## 五项核查

### 1. 变点检测是否可观测

`exp02` 明确把 `reversal_at` 和延迟留在 generation metadata，策略只接收当时可用的 cue、已完成反馈和读取前缀。因而没有把真实变点直接喂给策略。这里仍缺少检测器事件日志。结果只给误遗忘、误恢复和总损失，没有首次检测时刻、持续检测条件、检测召回、漏检率或变点前稳定期误报率。`pause_count=24` 与 `resume_count=24` 只能说明每人各有一次暂停和回访操作，不能说明回访是否由正确的可观测信号触发。

`exp04` 的现有单次摘要把 `change_at` 保留在评估侧，并设置 `change_at_hidden_from_policy=true`。反转场景中，hysteresis 的总错误率为 0.0583，变点后窗口错误率为 0.2333，读取 236 次，回访延迟 17 步。对照 `no_hysteresis` 分别为 0.0542、0.2167、239 次和 13 步。该单个配对只能作为机制示例，不是跨人检测率。

### 2. 反馈延迟与时序泄漏

`exp02` 的反馈延迟范围为 `[2, 3]`。代码和结果声明 reversal 与 delay 是 generation metadata only，同一 `future_id` 由各臂共享。这个设计支持“策略没有收到未来变点标签”的初步检查。仍未提供逐事件可见性账本来证明延迟到达、决策、读取、暂停和 resume 的先后关系。需要对每个时刻记录可用反馈集合，并做改写延迟之后字段的前缀不变测试。

`exp04` 的固定延迟摘要为 3 步，且 `future_feedback_visible=false`。这一性质测试没有替代全时间点、全部策略和全部随机种子的前缀测试。

### 3. 误报和误停

`exp04` 在 stable 控制中的 hysteresis 错误率为 0.0000，读取 240 次，`false_recovery=false`，`false_stop_count=0`。transient_noise 控制中对应为错误率 0.0000，读取 240 次，`false_recovery=false`，`false_stop_count=0`。这些是一次固定随机流的结果，不能当作误报率估计。尤其需要跨人、跨噪声幅度、跨变点位置的误报分母，以及暂停后未恢复造成的服务损失。

`exp02` 的 `false_recovery_damage` 在 dynamic、random 和 full 三臂分别为 261.625126、214.960192 和 265.289647。它是错误线索检索损害，不等同于“检测器误报次数”。

### 4. 恢复回访

`exp02` 只提供每人一次 pause 和一次 resume 的计数，没有 pause 到 resume 的延迟分布，也没有回访后正确率、再次误报或回访失败率。`exp04` 的 hysteresis 回访延迟为 17 步，`no_hysteresis` 为 13 步。该值来自一个确定性 episode。若回访延迟出现负数，说明摘要的回访定义与变点时间不一致，不能解释为提前恢复。

因此本轮不能把低 `false_forgetting_damage` 写成“恢复已验证”。必须补交回访事件的触发证据、可用反馈时间、回访后窗口、再次暂停和最终服务覆盖。

### 5. 反转前后分层

`exp04` 只公开 `post_reversal_error_rate`，没有对应的变点前错误率、变点邻近窗口、恢复后窗口或按反馈延迟的分层。`exp02` 也只报整段总损失。现有数字可以说反转后窗口错误率在该 episode 为 0.2333，不能说变点前没有退化，不能估计适应延迟，也不能比较恢复后的净改善。

`exp19_reversal_timing.py` 有 64 人、48 步，延迟 1、3、6 和预算 2、4、6。延迟 6、预算 6 单元中，`short_probe` 相对 frozen 的平均损失差为 0.012237，`lagged` 为 -0.030459，`random_same_budget` 为 -0.032169，`full_read` 为 -0.098359。该结果仍没有按反转前、反转后及回访窗口给出检测指标。

## 审查判定

本轮保持 **PARTIAL/BLOCKED**。合成实验支持以下有限判断：策略没有在结果字段中直接读取 `reversal_at`，同一未来和同预算随机臂存在，固定延迟字段被显式记录，且可以观察到总损失、误遗忘损害和一次回访计数。它不支持变点检测可观测性、误报率、恢复回访正确性或反转前后分层的充分结论。

开封下一轮前至少需要逐事件 sidecar。sidecar 要含真实变点、反馈释放时间、首个可见冲突、检测触发、暂停、每次探针、resume、回访后窗口和服务状态。结果需同时报告变点前、变点附近、变点后、恢复后四层的错误或效用损失、检测召回、首次持续检测延迟、稳定及 transient_noise 误报率、漏检率、恢复失败率和逐人尾部。没有这些证据，状态不能升级。


## review04.md

# review04 · 十五轮审查记录

审查对象是 `E:\记忆模型\exp06_nonstationary_q.py` 与 `E:\记忆模型\test_exp06_nonstationary_q.py`。本记录只做离线只读审查与本地测试，没有修改源码，没有访问 GitHub，也没有派代理。每轮都写入本文件，最终文件保留十五轮结果。

## 结论摘要

| 要求 | 证据 | P0 状态 |
|---|---|---|
| 读取、信任、写回的 `2^3` 八格覆盖 | 源码只有四个策略类，未发现三个二值轴、组合枚举器、八格结果或测试 | **OPEN** |
| 缓存撤回 | 没有 cache、revoke、撤回删除、索引清理或状态重算接口。`DynamicMemoryPolicy.reset` 只在整集重置 | **OPEN** |
| 版本 | CLI 输出只有配置和汇总，没有代码版本、模型版本或版本锁定字段 | **OPEN** |
| 同预算强基线 | 四个策略在实跑中均为 `horizon` 次决策、更新和读取。Q-learning 是实际奖励反馈更新，另有两种变化点基线 | **CLOSED（运行证据）** |
| 同预算自动断言 | 现有测试逐策略断言，汇总只在每个策略内部比较。没有跨策略预算断言 | **P1 缺口** |
| 潜在结果固定与前缀无未来泄漏 | 现有测试通过 | **CLOSED** |

运行环境是本地 Python。命令 `python -m unittest -v test_exp06_nonstationary_q.py` 返回 6 项通过，0 项失败。命令 `python exp06_nonstationary_q.py --episodes 3 --horizon 12 --seed 7` 返回四个策略，每个策略的预算为 `decision_calls=12`、`update_calls=12`、`memory_reads=12`，且各策略的 `budget_equal` 为 `true`。

### 第 07 轮 · 缓存对象盘点

对两个源码文件做关键词检查，没有 `cache`、`revoke`、`version`、`trust` 或 `writeback` 标识。动态记忆使用 `memories` 列表，属于策略运行时历史，不是带身份、授权和撤回状态的缓存层。

引用 `exp06_nonstationary_q.py:184-195`、`exp06_nonstationary_q.py:197-203`。缓存撤回要求没有实现。P0 状态是 **OPEN**。

## 本轮共用复核数字

完整本地测试为 6/6 通过。三集 CLI 运行的每策略预算是 `decision_calls=12`、`update_calls=12`、`memory_reads=12`。读取、信任、写回八格覆盖为 0/8。缓存撤回和版本字段均为缺失并标 P0 OPEN。四策略同预算运行、Q-learning 奖励反馈、变化点基线、固定潜在结果和前缀无未来泄漏均保留原审查状态。
## 可复核命令与限制

```text
python -m unittest -v test_exp06_nonstationary_q.py
python exp06_nonstationary_q.py --episodes 3 --horizon 12 --seed 7
```

本审查没有看到版本控制元数据，因此没有声称某个 Git SHA。测试只覆盖当前本地文件，不能证明网页端、云端缓存或商业模型的撤回行为。没有缓存或撤回实现时，相关 P0 只能标为 OPEN。



## review05.md

# R7 证据边界复核（组5）

## 范围与结论

本轮只读审查 `D:/codex/round15/r7/experiments` 当前存在的实验脚本、结果 JSON、测试和共享 core。未访问或修改 GitHub。当前发布级别为 **PARTIAL**，`release_gate` 保持 **BLOCKED**。所有结果均是合成轨迹、模拟人或合成反事实，不能写成人格机制证据。
本轮目录当前未见 exp03 的实验文件，因此不把缺失组当作零效应或已完成。
本轮还保留 exp19_reversal_timing.py，其输出同样是合成/PARTIAL。

## 证据等级与可支持范围

| 材料 | 可核对内容 | 等级 | 边界 |
|---|---|---|---|
| exp01 变点策略 | status=PARTIAL，holdout=7。dynamic_gate/reward_q/full_read/no_memory 期望 regret 约 10.771/7.694/14.437/14.528。首个 episode memory_reads dynamic=96、full=4374。 | 合成 PARTIAL | decision/update 相等不代表扫描、核查、写回、token、内存和墙钟同预算，不能推出真人机制。
| exp02 反事实 | people=12，horizon=72，feedback_delay=2，同人同未来=True。learning_incremental_value_mean=-0.4166666666666667，min=-6.0，false-forgetting=114.0，false-recovery=19.0。 | 合成 PARTIAL | 反事实来自生成器，停止读取不是撤回或永久删除，不能外推人格。
| exp04 延迟反馈/滞后 | same-world=True，change point hidden=False，future hidden=False，feedback_delay=3。 | 合成 PARTIAL | 只覆盖少数固定情境，尚无 16×4 联合覆盖和撤回残留审计。
| exp05 三头估值 | status=PARTIAL/BLOCKED，输出三头 calibration、按人收缩、coverage、最差风险和失败反例。 | 合成 PARTIAL/BLOCKED | 标签与人级风险均由模拟生成，不能作为真人损害或人格参数校准。
| exp06 非平稳 Q/BOCPD | interaction budget_equal=True。dynamic regret=13.87375，q_learning regret=12.457499999999998，dynamic false-positive-rate=0.9629415170816444。 | 合成 PARTIAL | BOCPD 混合自适应选臂奖励，预算计数排除 detector work，不能解释为环境或真人变化检测。
| exp07 选择性遗忘 | status=PARTIAL，evidence=synthetic_selective_forgetting_paired_streams，budget_equal=True；discount 污染=0.07516375429340903、新学习损失=0.15680006467764923。 | 合成 PARTIAL/BLOCKED | 没有真实存储撤回、缓存/索引清除和真人服务后果。
| exp08 个性化门 | run_status=PARTIAL，release_gate=BLOCKED；dynamic gate regret=6.50666666666667，read_budget=10，按人风险表仅在源脚本可重建。 | 合成 PARTIAL/BLOCKED | 结果聚合和模拟人风险不能替代真人外部留出或部署安全。
| exp09 恢复探针 | status=PARTIAL，release_gate=BLOCKED，情境数=3，输出误恢复/错失及 Wilson 95% CI。 | 合成 PARTIAL/BLOCKED | CI 只覆盖模拟轨迹抽样，不证明真实用户的恢复风险。
| exp10 强基线 | status=PARTIAL，release_gate=BLOCKED，evidence=synthetic_only，包含逐人 raw/net advantage、risk、coverage 和 trajectory hash。 | 合成 PARTIAL/BLOCKED | 合成逐人风险和成本合同不能替代真实服务或人格机制证据。
| 公开观察 | 本轮没有公开真人原始数据、来源哈希、纳入排除和测量误差账。 | BLOCKED | 不把其他目录或论文的公开观察并入本轮合成结果。
| 真人与人格机制 | 没有真人参与者、跨时间/跨情境独立锚点、干预、机制测量或伦理记录。 | BLOCKED | 不能声称持久人格、人格形成、意识或因果机制。

## 复现、失败和清理

- 本轮逐个执行当前 9 个 `test_*.py` 文件，返回状态 全部 OK。 未把失败脚本的缺失依赖当作通过。
- exp02、exp06、exp07、exp08、exp09 结果 JSON 已保留并带轮次字段。exp01、exp04、exp05、exp10 主要由命令生成或从脚本重建，未统一保存 stdout、锁定解释器/依赖、输入分割哈希与双实现回放。
- 复现一致只说明当前实现和生成器稳定。全轮没有独立真人留出、公开观察测量、真实账单或部署运行时证明。
- 未执行 GitHub、上传、覆盖或删除操作。各轮 `__pycache__`、脚本和结果 JSON 保留以便审计。R1 的 exp04 共享模块导入失败仍未修复，R1 目录中其他旧回执（包括 `r1_output.json`）保留，不能写成已完成清理。

## 放行条件

1. 锁定代码提交、解释器/依赖、输入与 seed ledger，保存 stdout、结果哈希和双实现回放。
2. 冻结读取×信任×写回 `2^3` 八格，同享 person、event_root、source、未来流和完整读/核查/写回/恢复预算。
3. 以真人确认实验与独立公开观察留出验证，按人报告服务覆盖、Q25、最差个体、CVaR95、误遗忘、误恢复、新学习损失和缺答分母。
4. 补齐 16 条件×4 时间层、撤回后 0/1/3/10 轮残留、缓存/派生项/索引清理和同时校正。

**结论**　本轮可作为合成实现与边界反例记录，不能升级为公开观察证据，更不能写成人格机制证据。
