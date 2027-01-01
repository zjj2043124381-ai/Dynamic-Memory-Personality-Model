# R31 文献 4/5：CVaR 尾部风险、逐人不确定性与恢复安全

- 轮次：R31
- 主题：人物层损失、CVaR、最差个体、风险控制和同时置信界
- 证据状态：`PARTIAL`
- 原始链接核验：2027-01-01 UTC（arXiv、ACL、PMLR、GLOBEM 页面已在线打开）
- 发布门：`BLOCKED`

本笔记只给出风险统计的定义和审计协议。R31 的恢复实验是 72 个合成人物、每人 96 步、216 个人物-情境行，使用软件价格向量。它不是现实延迟、存储账单、外部被试或因果安全保证。

## 1. CVaR 定义和人物聚合

Rockafellar 与 Uryasev 的原始论文链接为 [https://doi.org/10.21314/JOR.2000.038](https://doi.org/10.21314/JOR.2000.038)。对损失随机变量 Z，尾部水平 q 的 CVaR 可写为

`CVaR_q(Z) = min_eta [ eta + (1/(1-q)) E((Z-eta)_+) ]`。

DMPM 必须先按人物聚合事件损失，再在人物层计算 CVaR。把所有事件直接混合会让事件很多的人支配尾部。主分析应预注册 q=0.90 或 q=0.95，并给出 q=0.80、0.90、0.95 敏感性。人物数不足以稳定估计 95% 尾部时，只报告 bootstrap 区间并标记 `PARTIAL`。

同时报告 `mean_delta`、`worst_person_delta`、`cvar_person_delta`、受损比例、恢复覆盖率、误恢复和漏恢复。单一排序位置不能冒充 CVaR 尾部均值。

## 2. 本轮恢复实验的描述性读数

| policy | mean loss | mean coverage | mean software cost | false recovery | missed recovery |
|---|---:|---:|---:|---:|---:|
| `always_read` | 0.219659 | 1.000000 | 161.280000 | 0.000000 | 0.000000 |
| `dynamic_gate` | 0.269309 | 0.664641 | 119.329074 | 0.314815 | 0.189815 |

这些值是共享工作区 JSON 的描述性均值，不能当作逐人 CVaR 或统计置信界。`dynamic_gate` 的软件成本较低，但其平均损失、覆盖率和错误恢复指标都需要和 `always_read` 做预注册的逐人配对比较。当前 ledger 没有现实硬件时间、真实删除标签或独立外部人物，因此发布门继续阻断。

## 3. 风险控制和策略学习的边界

Athey 与 Wager 的个体化政策学习原始页为 [https://arxiv.org/abs/1702.02896](https://arxiv.org/abs/1702.02896)。Kallus 与 Uehara 的离线策略评估原始页为 [https://proceedings.mlr.press/v119/kallus20b.html](https://proceedings.mlr.press/v119/kallus20b.html)。这些方法要求样本分割、可识别性或 overlap 等条件。它们估计总体政策价值，不能自动控制每个外部人物的尾部损失。

Bates 等人的 distribution-free risk-controlling prediction sets 见 [https://arxiv.org/abs/2101.02703](https://arxiv.org/abs/2101.02703)，Conformal Risk Control 见 [https://arxiv.org/abs/2208.02814](https://arxiv.org/abs/2208.02814)，异方差分位数回归见 [https://arxiv.org/abs/1905.03222](https://arxiv.org/abs/1905.03222)。这些保证依赖独立校准、交换性或明确的分布偏移条件。人物历史是簇状序列，不能把每个事件当独立校准点。

## 4. 同时置信界和重采样单位

Chernozhukov 等人的高维 multiplier bootstrap 原始页为 [https://arxiv.org/abs/1212.6906](https://arxiv.org/abs/1212.6906)。R31–R36 有多轮、多个策略、多个情境和多个终点，应在查看结果前冻结一个家族，例如平均差值、CVaR、worst-person、受损比例、覆盖率、误恢复和漏恢复。以人物为重采样单位，使用人物簇 bootstrap 或 multiplier bootstrap，针对最大绝对统计量给出 family-wise 同时界。

每个输出至少包含 `family_id, n_person, n_event, q, estimator, point, ci_low, ci_high, simultaneous_ci_low, simultaneous_ci_high, adjustment, seed, runtime_hash`。若只有均值、没有逐人物向量或区间，不能把有利均值写成风险受控。

## 5. 推荐的冻结协议

- 在训练人物上学习阈值和估值网络，在校准人物上确定风险界，在外部人物上只做一次最终评估。
- 同一人物的多个会话保持为一簇，不能随机拆到训练和测试。
- 读取、写入、恢复、序列化和删除成本全部进入同一损失函数，且所有策略共享预算。
- 预注册 q、容忍的最差人物损失、最大受损比例和恢复覆盖下界。
- 同时报告 `always_read`、`dynamic_gate`、`hysteresis_probe`、`pause_on_surprise`，不能看到结果后选择有利基线。
- 把恢复错误按人物和情境分解，不能用总体平均掩盖 reversal 或 transient-noise 尾部。

## 6. 结论

CVaR 是尾部平均损失工具，不是个体安全证明。风险控制预测集是总体条件下的有限样本方法，不自动给出人格外部泛化或持久化擦除保证。R31 的当前数值是合成软件代理，缺乏逐人外部留出、人物簇不确定性、真实成本和明确的错误标签，因此继续保持 `PARTIAL/BLOCKED`。

## 参考链接

- [Rockafellar & Uryasev CVaR](https://doi.org/10.21314/JOR.2000.038)
- [Policy learning](https://arxiv.org/abs/1702.02896) · [Doubly robust policy evaluation](https://proceedings.mlr.press/v119/kallus20b.html)
- [Risk-controlling prediction sets](https://arxiv.org/abs/2101.02703) · [Conformal Risk Control](https://arxiv.org/abs/2208.02814)
- [Conformalized Quantile Regression](https://arxiv.org/abs/1905.03222) · [Multiplier bootstrap](https://arxiv.org/abs/1212.6906)



