# R71 · 省下重复计算后，预测还能保持不变吗？

**PARTIAL / BLOCKED** · [预登记与程序](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/60dff4a99227d5f8bedbbb39e7bc02f8c6df0b7f) · [对照](crossover.py) · [实现](fused.py) · [结果](results.json) · [状态重放](refresh.json) · [核验](verify.py)

**简体中文**　八种方法的 2,136,312 个预测逐位一致。优化后的预扣策略在三国均比原版本便宜，仍未通过与逻辑回归的严格计价对照。

**繁體中文**　八種方法的預測逐位相同。新實作比原版節省成本，仍未通過與邏輯迴歸的費用對照。

**English**　The optimization preserved every forecast and beat the legacy implementation on paired process cost in all three panels. It did not pass the logistic cost test.

**日本語**　全予測を維持し、元の実装より費用を削減した。ロジスティック回帰との比較では費用条件を満たさなかった。

**Español**　La optimización preservó todos los pronósticos y redujo el coste frente a la versión original, sin superar la prueba de coste frente a la regresión logística.

## 一次实现对照

复用 [R68](../round68/README.md) 已经计分的 14,576 人、267,039 次作答。数据来自 [IEA TIMSS 2023 Longitudinal](https://www.iea.nl/data-tools/repository/timsslongitudinal)，© 2026 IEA。没有新增独立学生。对所有方法只遍历一次历史，按第一次出现顺序汇总证据，保持浮点求和顺序。每人最多暂存 32 个键的原值与提议。再次命中时仍按当前个人余额检查能否执行，部分支付不能按上次结果直接放行。

冻结八种算法，再把旧版预扣策略作为第九臂加入同一次计量。相同包、相同拟合、相同环境。三次轮换起点为 0、4、8。服务和训练加服务分别检验，同一国的两种实现共用数据，不能把旧报告时钟作为新配对。重拟合模型表、八个完整分数向量的哈希均与前轮一致。再屏蔽目标标签，逐题比较浮点数表示，零差异。

| 面板及回执 | 服务 CPU 毫秒，优化 / 原版 | 训练加服务 CPU 毫秒，优化 / 原版 | 服务计价单位，优化 / 原版 | 训练加服务计价单位，优化 / 原版 |
|---|---:|---:|---:|---:|
| [约旦](budget_jor.json) | 796.875 / 1031.250 | 1109.375 / 1500.000 | .96289 / 1.22141 | 1.29741 / 1.76249 |
| [韩国](budget_kor.json) | 734.375 / 875.000 | 921.875 / 1187.500 | .85772 / .99638 | 1.08175 / 1.36622 |
| [瑞典](budget_swe.json) | 781.250 / 921.875 | 906.250 / 1125.000 | .89977 / 1.04200 | 1.08738 / 1.31839 |

表内为中位数。162 条独立进程记录按原始轮次检验全部收费与资源条件。相对旧版，服务计价中位分别下降 21.2%、13.9%、13.7%。相对同样优化后的七个不同算法，只有约旦对受限等权融合通过过程条件。所有面板均未通过与逻辑回归的费用比较。三参照沿途越界人数保持 5,544、3,756、4,099，原预测门槛不变。

## 哪些状态可以丢，哪些必须保留？

[合成重放](lifecycle.py)固定 80 个起始档案，交叉低频与高频修订、每期 2 与 24 次查询。每项检查逐条对照即时概率、授权与余额。四种维护策略、八种预测器共 798,720 次对照，一致。以高频修订为例，2 次读时逐写刷新每次查询平均构建 1.344 次，按需与索引均 .458 次。24 次读时相应为 .112 和 .038 次。构建次数没有计入维护索引的额外操作，不能代替进程计时。

高频修订、每期 24 读的故障注入结果如下。重新连接时重置余额导致 40 人最坏标签累计超支，其中 11 人在实际模拟结果上越界。保留失效状态导致 70 人相对当前参考的最坏损失超支，旧账本显示零人。允许旧版本回填恢复了 70 条已撤回记录。正确的索引方案未出现这些错误。在[持续学习修订](https://arxiv.org/abs/2612.51103)和[合并稳定性](https://arxiv.org/abs/2612.49782)问题上，内容、当前访问权限和已消费的个人风险应分别重放。

## 复算

```sh
python -B -m unittest discover -s tests -p "test_r71*.py" -q
python -B -m research.round71.verify
python -B -m research.round71.verify PRIVATE_INPUT_DIRECTORY
```

无输入目录时只核对公开材料与合成测试。提供合法取得的原始输入后重建投影、拟合、逐人误差和费用。核验按已存计量回执重算，未把另一次计量替换为原始时钟。
