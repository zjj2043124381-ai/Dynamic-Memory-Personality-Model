# DMPM · 动态记忆与人格模拟研究

[简体中文](#quick-zh-hans) · [繁體中文](#quick-zh-hant) · [English](#quick-en) · [日本語](#quick-ja) · [Español](#quick-es)

[**在线研究介绍**](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#about-zh-Hans) · [繁體中文版](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#about-zh-Hant) · [English overview](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#about-en) · [日本語版](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#about-ja) · [Presentación en español](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#about-es)

[真人数据验证](PROTOCOL.md#hybrid) · [遗忘与动态更新的收益](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#gains-zh-Hans) · [两次核查实验](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#lab-zh-Hans) · [完整实验室](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/) · [研究方案](PROTOCOL.md)

[六轮研究复核 · 六輪研究複核 · Six-round study · 6ラウンドの検証 · Estudio de seis rondas](six_rounds/README.md) · **PARTIAL / BLOCKED**

[**R101 · 先隔离、后恢复，有多大收益**](research/round101/README.md) · **PARTIAL / BLOCKED**

预登记合成实验，允许恢复相对永久隔离使 52 人改善、1 人受损。其余七项对照的配对尾损未达标。[预登记](research/round101/PROTOCOL.md) · [代码](research/round101/engine.py) · [结果](research/round101/results.json) · [复算](research/round101/verify.py)

[**R100 · 第二次读取究竟能纠正什么**](research/round100/README.md) · **PARTIAL / BLOCKED**

旧数据开发。固定 16,756 次读取，在剔除近邻时优于同额随机，仍输给首槽即停。[事后规范](research/round100/PROTOCOL.md) · [代码](research/round100/engine.py) · [结果](research/round100/results.json) · [复算](research/round100/verify.py)

[**R99 · 一次误读何时变成长期错误**](research/round99/README.md) · **PARTIAL / BLOCKED**

在严格配对的合成情境中，误读回写使稀疏标记键损失增加 0.425338。只读错时无后效。[预登记](research/round99/PROTOCOL.md) · [代码](research/round99/engine.py) · [结果](research/round99/results.json) · [复算](research/round99/verify.py)

[**R98 · 多用户撤回、摘要重放与同额修复**](research/round98/README.md) · **PARTIAL / BLOCKED**

穷举 4,032 条合成轨迹。逐边误许率都为四分之一时，错误相关性改变撤回残留。[事后规范](research/round98/PROTOCOL.md) · [代码](research/round98/study.py) · [结果](research/round98/results.json) · [复算](research/round98/verify.py)

[**R97 · 记忆压缩该保留什么**](research/round97/README.md) · **PARTIAL / BLOCKED**

重用开发数据，四字节计数可以保留逻辑预测，却不能恢复任意来源撤回后的状态。[事后规范](research/round97/PROTOCOL.md) · [代码](research/round97/model.py) · [结果](research/round97/results.json) · [复算](research/round97/verify.py)

[**R96 · 同一人能同时受到两个参照的保护吗**](research/round96/README.md) · **PARTIAL / BLOCKED**

伦敦样本中，硬保个人参照时仍有 436 人实际超过另一参照的安全边界，原双锚法已达到此下界。[事后规范](research/round96/PROTOCOL.md) · [代码](research/round96/boundary.py) · [结果](research/round96/results.json) · [复算](research/round96/verify.py)

[**R95 · 小步个人纠错能否胜过直接使用完整历史**](research/round95/README.md) · **PARTIAL / BLOCKED**

新加坡、摩洛哥共 404 校，7,571 名计分学生。双重筛选优于遮蔽逻辑回归，输给完整模型。严格联合通过 0/16。[预登记](research/round95/PROTOCOL.md) · [代码](research/round95/engine.py) · [结果](research/round95/results.json) · [复算](research/round95/verify.py)

[**R94 · 固定覆盖下的个人损失界**](research/round94/README.md) · **PARTIAL / BLOCKED**

五个已知反例分离个人最坏损失、平均风险、键别名和来源相关性。[事后规范](research/round94/PROTOCOL.md) · [代码](research/round94/examples.py) · [结果](research/round94/results.json) · [复算](research/round94/verify.py)

[**R93 · 删除学校记忆之后，哪些预测必须重算**](research/round93/README.md) · **PARTIAL / BLOCKED**

复用 R81 的 622 校，撤掉一校对同校模型的幸存预测无影响，全系统池却会改动其他学校。[事后规范](research/round93/PROTOCOL.md) · [代码](research/round93/study.py) · [结果](research/round93/results.json) · [复算](research/round93/verify.py)

[**R92 · 个人记忆要同时通过哪两道检验**](research/round92/README.md) · **PARTIAL / BLOCKED**

复用 7,670 名学生的数据。双重筛选优于不改和等剂量错配，但弱于单项筛选和直接融合。[事后规范](research/round92/PROTOCOL.md) · [代码](research/round92/permission.py) · [结果](research/round92/results.json) · [复算](research/round92/verify.py)

[**R91 · 找对对象后，版本核查有没有用**](research/round91/README.md) · **PARTIAL / BLOCKED**

模拟连续 12 期核查。动态策略在双漂移下优于静态择优，但比不付费核查更差。稳定时仍有 49/120 人受损。[预登记](research/round91/PROTOCOL.md) · [代码](research/round91/study.py) · [结果](research/round91/results.json) · [复算](research/round91/verify.py)

[**R90 · 预测改善后的归因反例**](research/round90/README.md) · **PARTIAL / BLOCKED**

已知合成构造的精确枚举，核对名册选择、少学校尾部、相反方向与版本链。[事后规范](research/round90/PROTOCOL.md) · [代码](research/round90/examples.py) · [结果](research/round90/results.json) · [复算](research/round90/verify.py)

[**R89 · 学校与题族交叉隔离**](research/round89/README.md) · **PARTIAL / BLOCKED**

5,577 个缺少原题型支持的预测中，个人信息虽胜过错配信息，却不如只保留题量。[事后规范](research/round89/PROTOCOL.md) · [代码](research/round89/model.py) · [结果](research/round89/results.json) · [复算](research/round89/verify.py)

[**R88 · 核查意图，还是核查记忆内容**](research/round88/README.md) · **PARTIAL / BLOCKED**

相同三次核查名额下，独立意图核验提高平均收益，但 720 份模拟档案中有 376 份相对不核查受损。[预登记](research/round88/PROTOCOL.md) · [代码](research/round88/study.py) · [结果](research/round88/results.json) · [复算](research/round88/verify.py)

[**R87 · 分开学习方向、增益与误伤**](research/round87/README.md) · **PARTIAL / BLOCKED**

已计分样本按学校交叉复算。联合估值优于直接校准 42.29 微 Brier，但 3,836 人受损，去掉题型截距后结果反转。[事后规范](research/round87/PROTOCOL.md) · [代码](research/round87/model.py) · [结果](research/round87/results.json) · [复算](research/round87/verify.py)

[**R86 · 三级记忆怎样找到并用对旧信息**](research/round86/README.md) · **PARTIAL / BLOCKED**

在 4,440 个合成查询中，确定错误一半来自找错对象，一半来自找到后仍然误用。只加缓存未通过与无缓存索引的实际费用对照。[预登记](research/round86/PROTOCOL.md) · [代码](research/round86/network.py) · [结果](research/round86/results.json) · [复算](research/round86/verify.py)

[**R85 · 检索、干预与安全边界的十个反例**](research/round85/README.md) · **PARTIAL / BLOCKED**

已知合成构造的有理数回归。分别检查核查费用、方向、来源依赖、版本和个人风险。[事后规范](research/round85/PROTOCOL.md) · [代码](research/round85/examples.py) · [结果](research/round85/results.json) · [复算](research/round85/verify.py)

[**R84 · 什么时候核查还来得及**](research/round84/README.md) · **PARTIAL / BLOCKED**

固定 240 个名额，反转与稳定条件都只有 21 个回执过期，首次策略的净收益却一正一负。[预登记](research/round84/PROTOCOL.md) · [代码](research/round84/engine.py) · [结果](research/round84/results.json) · [复算](research/round84/verify.py)

[**R83 · 用一条早期记录保护个人预测**](research/round83/README.md) · **PARTIAL / BLOCKED**

两套跨校历史考试样本共 2,683 人。伦敦 855 人无法同时满足两个预测锚点的 .008 上限。化学样本均可行，仍未胜过联合逻辑回归。[预登记](research/round83/PROTOCOL.md) · [代码](research/round83/model.py) · [结果](research/round83/results.json) · [复算](research/round83/verify.py)

[**R82 · 独立核查能否校正偏向成功的日志**](research/round82/README.md) · **PARTIAL / BLOCKED**

480 份合成档案中，偏向成功的日志高估策略收益，独立核查接近均值真值，仍无法识别多数个人的损失。[预登记](research/round82/PROTOCOL.md) · [代码](research/round82/audit.py) · [结果](research/round82/results.json) · [复算](research/round82/verify.py)

[**R81 · 同校记忆能否替代跨校先验**](research/round81/README.md) · **PARTIAL / BLOCKED**

10,054 名学生中，学校修正的三地均值优于原逻辑回归，但挪威跨校汇总更准，三地个人尾损均未过关。[预登记](research/round81/PROTOCOL.md) · [代码](research/round81/context.py) · [结果](research/round81/results.json) · [复算](research/round81/verify.py)

[**R80 · 成功标记与选择性反馈**](research/round80/README.md) · **PARTIAL / BLOCKED**

相同证据预算下，双时间尺度在可靠标记时有利。反馈有偏时，180 份合成档案中 138 份受损。[预登记](research/round80/PROTOCOL.md) · [代码](research/round80/model.py) · [结果](research/round80/results.json) · [复算](research/round80/verify.py)

[**R79 · 恢复价值、旧损害与重新启动费用**](research/round79/README.md) · **PARTIAL / BLOCKED**

2,160 条合成轨迹。平均优于首次即停，未通过同价置换、窗口和动态 Q 及尾损条件。[预登记](research/round79/PROTOCOL.md) · [代码](research/round79/options.py) · [结果](research/round79/results.json) · [复算](research/round79/verify.py)

[**R78 · 知道多少、读到谁和怎样调权**](research/round78/README.md) · **PARTIAL / BLOCKED**

6,899 人、458 校。本人记录平均胜同条件错配，动态剂量在三地均落后直接融合和原逻辑回归。[预登记](research/round78/PROTOCOL.md) · [代码](research/round78/gate.py) · [结果](research/round78/results.json) · [复算](research/round78/verify.py)

[**R77 · 检索正确与使用正确**](research/round77/README.md) · **PARTIAL / BLOCKED**

160 份合成档案，主题索引与扫描的判断相同。分阶段检索取齐相关记录后仍有 364 次误用。[预登记](research/round77/PROTOCOL.md) · [代码](research/round77/retrieval.py) · [结果](research/round77/results.json) · [复算](research/round77/verify.py)

[**R76 · 撤回后的风险余额与重新授权**](research/round76/README.md) · **PARTIAL / BLOCKED**

320 条合成暴露路径中，共同冻结消除了匹配后的预测差异。恢复覆盖增加，受损和最差损失也增加。[预登记](research/round76/PROTOCOL.md) · [代码](research/round76/policy.py) · [结果](research/round76/results.json) · [复算](research/round76/verify.py)

[**R75 · 未知键上的私人证据与默认值**](research/round75/README.md) · **PARTIAL / BLOCKED**

芬兰、智利和日本共 7,670 人、458 校。对原逻辑回归两地变差、一地改善，三地均未通过尾损和安全条件。[预登记](research/round75/PROTOCOL.md) · [代码](research/round75/student.py) · [结果](research/round75/results.json) · [复算](research/round75/verify.py)

[**R74 · 核验预算上限与采用权限**](research/round74/README.md) · **PARTIAL / BLOCKED**

混合环境中，允许少买使平均损失略降，仍有 730 个合成档案受损，其中 587 个只因费用。隐藏复制时覆盖归零。[预登记](research/round74/PROTOCOL.md) · [代码](research/round74/option.py) · [结果](research/round74/results.json) · [复算](research/round74/verify.py)

[**R73 · 撤回与持久化**](research/round73/README.md) · **PARTIAL / BLOCKED**

十次真实 SQLite 试验使用合成数据。重试未重复扣费，撤回后原快照全部留有合成标记。物理擦除仍未验证。[预登记](research/round73/PROTOCOL.md) · [代码](research/round73/store.py) · [结果](research/round73/results.json) · [复算](research/round73/verify.py)

[**R72 · 核验时机和实际剂量**](research/round72/README.md) · **PARTIAL / BLOCKED**

固定每人六次核验。控制真实翻转次数后，历史时机未稳定胜过当前线索。混合环境有 744/2,880 个合成档案没有可改善机会。[预登记](research/round72/PROTOCOL.md) · [代码](research/round72/timing.py) · [结果](research/round72/results.json) · [复算](research/round72/verify.py)

[**R71 · 相同预测下的成本**](research/round71/README.md) · **PARTIAL / BLOCKED**

重放 2,136,312 个概率，八臂输出逐位一致。服务计价中位相对旧版下降 13.7%–21.2%，仍未胜过逻辑回归。[预登记](research/round71/PROTOCOL.md) · [代码](research/round71/fused.py) · [结果](research/round71/results.json) · [复算](research/round71/verify.py)

[**R70 · 重复证据与核验的增量价值**](research/round70/README.md) · **PARTIAL / BLOCKED**

120 个合成底本重放八种情境。核验纠正 756 次、改错 713 次，均值优势区间跨零。[预登记](research/round70/PROTOCOL.md) · [代码](research/round70/evidence.py) · [结果](research/round70/results.json) · [复算](research/round70/verify.py)

[**R69 · 找回旧证据与正确使用**](research/round69/README.md) · **PARTIAL / BLOCKED**

三级索引在交错情境中全数取回，合成请求实际采用仍有 20% 错误。相对全扫描更省，未全面胜出。[预登记](research/round69/PROTOCOL.md) · [代码](research/round69/recall.py) · [结果](research/round69/results.json) · [复算](research/round69/verify.py)

[**R68 · 预算预扣与跨题库风险**](research/round68/README.md) · **PARTIAL / BLOCKED**

三个高年级样本共 14,576 人。相对原记忆无累计超额越界，同时对照三种预测仍失败，三国各 0/7。[预登记](research/round68/PROTOCOL.md) · [代码](research/round68/reserve.py) · [结果](research/round68/results.json) · [复算](research/round68/verify.py)

[**R67 · 判断何时关闭精细匹配**](research/round67/README.md) · **PARTIAL / BLOCKED**

科索沃 4,308 人。选择性调权改善原记忆，但落后于完全关闭精细通道和固定下调。相对原记忆仍有 273 人累计越界，联合通过 0/8。[预登记](research/round67/PROTOCOL.md) · [代码](research/round67/selective.py) · [结果](research/round67/results.json) · [复算](research/round67/verify.py)

[**R66 · 隐藏题号后的精准检索**](research/round66/README.md) · **PARTIAL / BLOCKED**

北马其顿、黑山 8,629 人。保留本人历史有益，关闭最精细匹配通道又改善平均预测。最终损失会漏掉 985 名中途越界者。两国严格成本和联合检验均未通过。[预登记](research/round66/PROTOCOL.md) · [代码](research/round66/anonymous.py) · [结果](research/round66/results.json) · [复算](research/round66/verify.py)

[**R65 · 三级记忆的成本与个人保护**](research/round65/README.md) · **PARTIAL / BLOCKED**

格鲁吉亚与韩国 300 所学校、7,568 人、141,174 次预测。快速读出相对逻辑回归的两阶段成本均通过，平均损失仅在格鲁吉亚下降。两国均未通过联合门槛。[预登记](research/round65/PROTOCOL.md) · [代码](research/round65/fast.py) · [结果](research/round65/results.json) · [复算](research/round65/verify.py)

[**R64 · 一次能修复，就值得再试吗？**](research/round64/README.md) · **PARTIAL / BLOCKED**

约旦与斯洛文尼亚共有 9,619 人、197,806 次预测。205 人获得二次调整，128 人回本、77 人损失增加。两国最差 5% 额外损失都上升，严格门槛各通过 0/7。[预登记](research/round64/PROTOCOL.md) · [代码](research/round64/engine.py) · [结果](research/round64/results.json) · [复算](research/round64/verify.py)

[**R63 · 精准检索与修复代价 · 精準檢索與修復代價 · The cost of repair · 再修正の代償 · El coste de corregir**](research/round63/README.md) · **PARTIAL / BLOCKED**

瑞典 158 所学校、4,646 人、91,165 次预测。修复使受损人数从 421 降到 387，最差 5% 的配对超额损失却从 37.05 增到 43.48 微 Brier。组合键能抵抗随机干扰，仍会误用同名来源。11 项联合门均未通过。[预登记](research/round63/PROTOCOL.md) · [代码](dmpm/transfer_memory.py) · [结果](research/round63/results.json) · [复算](research/round63/verify.py)

[**R62 · 旧记忆该不该用 · 舊記憶的取捨 · When to use old evidence · 古い記憶の使い方 · Cuándo usar recuerdos**](research/round62/README.md) · **PARTIAL / BLOCKED**

236 名留出学生、6,549 次预测。773 次旧答案与最近答案冲突时，按人和按事件的结论相反。59 人固定首动，6 次主动修复没有减少受损人数，最差 5% 配对损失增加。完整版本索引能挡住旧消息并找回有效记录。严格联合比较 0/7 通过。[预登记](research/round62/PROTOCOL.md) · [代码](dmpm/keyed_repair.py) · [结果](research/round62/results.json) · [复算](research/round62/verify.py)

[**R61 · 记得多，用得准 · 精準調用 · Selective recall · 選択的な想起 · Recuperación selectiva**](research/round61/README.md) · **PARTIAL / BLOCKED**

两套教育数据共留出 43 所学校、709 名学生。PISA 固定 101 名干预者，恢复后相对基础模型的受损人数从 50 增至 54，最差 5% 配对损失也增加。合成压力测试表明，高相似度的无关记录会占满候选席位，应先核对情境、来源与版本再排序。真人题组与近期记录重合，尚未证明远期检索优势。严格联合比较 0/14 通过。[预登记](research/round61/PROTOCOL.md) · [模型](dmpm/permission_memory.py) · [结果](research/round61/results.json) · [复算](research/round61/verify.py)

[**R60 · 首次与恢复 · 首次與恢復 · Entry and recovery · 初回と再開 · Inicio y reanudación**](research/round60/README.md) · **PARTIAL / BLOCKED**

在新一届 ECLS-K:2011 留出的 359 所学校、6,442 名学生上，首次干预和恢复分别校准。动态模型相对基础模型平均少损失 2.85 微 Brier，严格联合比较 0/12 通过。短历史组实际干预 448 人，100 人预测改善，348 人变差。降低受损人数可能加重少数人的损失。[方案](research/round60/PROTOCOL.md) · [代码](dmpm/roster_memory.py) · [结果](research/round60/results.json) · [复算](research/round60/verify.py)

[**R59 · 停止与再进入 · 停止與再啟用 · Stop and re-enter · 停止と再開 · Pausa y reactivación**](research/round59/README.md) · **PARTIAL / BLOCKED**

在 413 所留出学校的 7,783 名学生上，预测下次同校数学 T 分是否达到 50。动态模型平均损失低于逻辑回归和校准窗口，主要收益来自新基础模型。动态纠错相对基础平均改善 4.63 微 Brier，短记录组反而多损失 7.34 微。重新进入后 110 人改善、51 人变差，少数人的损失抵消了收益。严格联合比较 0/12 通过。[方案](research/round59/PROTOCOL.md) · [代码](dmpm/school_memory.py) · [主结果](research/round59/results.json) · [复算](research/round59/verify.py)

[**R58 · 记忆怎样安全退出 · 記憶怎樣安全退出 · When to stop correcting · 記憶の介入をいつ止めるか · Cuándo dejar de corregir**](research/round58/README.md) · **PARTIAL / BLOCKED**

按大学校队和赛季留出 1,974 人，以三分球表现检验记忆预测的迁移。动态策略全程比慢基础每步少损失 12.46 微 Brier，但在全季仅有 2–9 场记录的 364 人中多损失 4.33 微。即使固定同一首动作，按决策块与按人统计也会得到相反结论。十二项联合比较均未通过。[预登记](research/round58/PROTOCOL.md) · [代码](dmpm/recoverable.py) · [主结果](research/round58/results.json) · [复算](research/round58/verify.py)

[**R57 · 给记忆多少纠错权 · 給記憶多少糾錯權 · How much should memory change a forecast? · 記憶でどこまで予測を変えるか · ¿Cuánto debe cambiar una predicción la memoria?**](research/round57/README.md) · **PARTIAL / BLOCKED**

在 XES3G5M 留出的 3,613 名学生、140,890 次预测中，前瞻记忆比原滑动窗口每步少损失 916.70 微 Brier，但 96,264 次调整全部向上。只校准窗口先验就能取得更低损失。个人预算降低了累计损失峰值，也让部分人失去恢复机会。十二项联合比较均未通过。[预登记](research/round57/PROTOCOL.md) · [模型](dmpm/forward_memory.py) · [冻结结果](research/round57/results.json) · [事后分析](research/round57/analysis.json) · [复算](research/round57/verify.py)

[**R56 · 记忆何时可以否决 · 記憶何時可以否決 · When memory can veto · 記憶の拒否権 · Cuándo dar veto a la memoria**](research/round56/README.md) · **PARTIAL / BLOCKED**

在学校、学生、题目和模板编号均未与两份旧表重合的 21 校 170 人中，先用校准策略、两次写入后允许否决，比立即否决少损失 353.45 微 Brier，比从不否决多损失 0.19 微。个人累计风险相对原中心未越限，但 1,072 次预测无法同时满足两个原始参照。滑动窗口均损更低，十项联合检验均未通过。[预登记](research/round56/PROTOCOL.md) · [代码](dmpm/authority.py) · [完整结果](research/round56/results.json) · [复算](research/round56/verify.py)

[**R55 · 先模拟再调权 · 先模擬再調權 · Testing a correction before use · 補正を事前に試す · Simular antes de ajustar**](research/round55/README.md) · **PARTIAL / BLOCKED**

[SLP](https://aic-fe.bnu.edu.cn/en/data/index.html) 留出 16 校、1,584 人、15,083 次预测。虚拟干预的含费均损低于固定融合、逻辑回归和动态 Q 学习，十项联合检验均未通过。相对不调权的中心，平均改善 20.27 微 Brier，但 920 人受损。次日才读取反馈时，平均多损失 8.50 微。精简实现保持外验每次预测不变，在同表复测中服务计费中位数下降 27.43%。[登记方案](research/round55/PROTOCOL.md) · [实现](dmpm/virtual_memory.py) · [跨校与新题检查](research/round55/audit.json) · [风险预留](research/round55/reserve.py) · [复算](research/round55/verify.py)

[**R54 · 何时复位 · 何時復位 · When to reset · いつ補正を止めるか · Cuándo dejar de corregir**](research/round54/README.md) · **PARTIAL / BLOCKED**

[Project STAR](https://vincentarelbundock.github.io/Rdatasets/doc/AER/STAR.html) 入组 79 校、5,871 人，4,310 人有后续成绩。动态延续比立即复位的原始误差低 4.42 微 Brier，加入动作费后多损失 1.04 微。10 项联合比较均未通过。事后试验中，首轮只模拟、在反馈支持时才调整，相对基础模型有 509 人改善、163 人变差。仍未证明严格同预算优胜。[预登记](research/round54/PROTOCOL.md) · [模型](dmpm/reset_memory.py) · [独立复算](research/round54/independent.py) · [跨校结果](research/round54/results.json) · [缺测与反例](research/round54/attrition.py)

[**R53 · 记忆何时应持续 · 記憶何時應持續 · When to retain a correction · 記憶の更新をいつ保つか · Cuándo mantener una corrección**](research/round53/README.md) · **PARTIAL / BLOCKED**

佩鲁贾大学 [Unistudium](https://zenodo.org/records/13763175) 四门新课，869 个账号、3,476 次周预测。新基础模型的平均误差低于七日指数衰减和原固定融合，但后者的最差 5% 均损更低。首周入选的 215 人在两组接受相同调整。随后三周持续更新比复位每账号每周平均多损失 244.74 微 Brier，含动作费。15 项联合检验全部未通过。[登记方案](research/round53/PROTOCOL.md) · [实现](dmpm/course_memory.py) · [结果](research/round53/results.json) · [方向与消融](research/round53/diagnostics.json)

[**R52 · 记忆增强、削弱与维持 · 記憶增強、削弱與維持 · Three memory actions · 記憶の強弱と維持 · Tres decisiones de memoria**](research/round52/README.md) · **PARTIAL / BLOCKED**

用巴西 1,267 个账号开发，另用 [ILEDA](https://zenodo.org/records/10114515) 四校八门新课的 554 个账号验证。预先登记的策略调整了 50 人，23 人改善、27 人受损，计入行动费后没有净收益。13 项对照均未同时通过风险和费用门槛。追加分析中，个人历史与同伴规律等权融合降低了平均损失，但加重了最差 5% 的损失。先筛选再计算将详细预测从 554 人减至 135 人，尚未证明节省总费用。[协议](research/round52/PROTOCOL.md) · [参数](research/round52/MODEL_LOCK.md) · [独立验证](research/round52/results.json) · [事后保护实验](research/round52/protected.json)

[**R51 · 有限名额下的个性化 · 有限名額下的個人化 · Who benefits from scarce corrections? · 限られた枠での個別化 · Personalización con cupos limitados**](research/round51/README.md) · **PARTIAL / BLOCKED**

在 [Stanford SNAP 课程活动数据](https://snap.stanford.edu/data/act-mooc.html)上，用早期 3,329 个账号开发，留出后来进入的 2,754 个账号。固定 673 个名额和相同调整幅度，联合估值的平均预测损失低于随机分配和全局固定组合，390 人改善、283 人恶化。即使提前知道结果再选人和方向，原预算下仍追不上指数衰减基线。全部 17 项部署对照均未通过成本与风险联合检验。[协议](research/round51/PROTOCOL.md) · [模型](research/round51/MODEL_LOCK.md) · [主结果](research/round51/results.json) · [计费](research/round51/budget.json) · [追加实验](research/round51/extension.json)

[**R50 · 个性化方向与误判损失 · 個人化方向與誤判損失 · Direction and rare losses · 個別化の方向とまれな損失 · Dirección y pérdidas infrecuentes**](research/round50/README.md) · **PARTIAL / BLOCKED**

使用 [OULAD 公开教学记录](https://doi.org/10.24432/C5KK69)，以 2013J 的 7,009 名学生开发模型，在 2014J 的 6,083 名新学生上预测下一份作业是否在截止日加七天之前（含当天）提交。相同对象和幅度下，按模型选方向优于反向操作，但增加幅度没有稳定收益。相对最优固定权重，选择性干预让 1,984 人预测改善、1,726 人恶化。最差 5% 的平均损失升高，11 项对照均未通过全部风险和计费门槛。一次预测机会无法证明个体长期变化。[预先登记](research/round50/PROTOCOL.md) · [模型冻结](research/round50/MODEL_LOCK.md) · [主结果](research/round50/results.json) · [计费](research/round50/budget.json) · [追加分析](research/round50/extension.json)。数据由 Kuzilek、Hlosta、Zdrahal 提供，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。

[**R49 · 个人记忆强度与退出 · 個人記憶強度與退出 · Matching and abstention · 個別の記憶強度と介入見送り · Intensidad individual y abstención**](research/round49/README.md) · **PARTIAL / BLOCKED**

在 Duolingo 新留出的 5,746 个账号、126,204 次作答中，原个人系数的平均 Brier 损失比同条件错配高 0.000171。选择性干预比等权组合低 0.001749，仍比开发集优化的全局常数高 0.000010。11 项对照均未同时通过风险和成本要求。按预热是否全对重新校准并限制偏离后，平均损失略降，最差 5% 的平均损失却上升。追加分析复用了已计分样本。[预先登记](research/round49/PROTOCOL.md) · [参数锁定](research/round49/MODEL_LOCK.md) · [主实验](research/round49/results.json) · [成本](research/round49/budget.json) · [追加分析](research/round49/followup.json)。数据来自 [Settles 与 Meeder 的研究](https://aclanthology.org/P16-1174/)和 [aravinii 的公开镜像](https://www.kaggle.com/datasets/aravinii/duolingo-spaced-repetition-data/versions/1)，镜像标注 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，独立于代码许可。

[**R48 · 固定个人边界与动态强度 · 個人界限與動態強度 · Personal bounds and memory strength · 個別の安全域と記憶の強さ · Límites individuales e intensidad de memoria**](research/round48/README.md) · **PARTIAL / BLOCKED**

R48 用均一教育平台新留出的 11,143 个账号、608,280 次作答检验动态记忆。相对按步固定九成，预测损失高于先验的账号从 4,480 个降到 3,655 个。开发集选出的固定组合平均误差仍更低。11 项预设对照中，没有一项同时通过统计、个体风险和严格计费要求。后续无序前缀实验复用同批账号。在保留原端点规则时改用完整日估计个人系数，越线账号净少 18 个，仍待新样本复验。Junyi 数据及适用的改编数据遵循 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)，与代码许可分开。[数据隔离](research/round48/PROTOCOL.md) · [预先锁定的方案](research/round48/MODEL_LOCK.md) · [原始汇总](research/round48/results.json) · [成本](research/round48/budget.json)

[**R47 · 保护退出与纠错价值 · 保護退出與糾錯價值 · Exiting protection and valuing repairs · 保護解除と訂正 · Retirada y correcciones**](research/round47/README.md) · **PARTIAL / BLOCKED**

[**R46 · 局部证据与退出 · 局部證據與退出 · Sparse evidence and exit · 証拠不足と保護の解除 · Evidencia escasa y retirada**](research/round46/README.md) · **PARTIAL / BLOCKED**

[**R45 · 记忆可信度与纠错 · 記憶可信度與糾錯 · Trust and corrections on Eedi · 記憶の信頼度と訂正 · Confianza y corrección de memoria**](research/round45/README.md) · **PARTIAL / BLOCKED**

[**R44 · 新账号与新题双留出 · 新帳號與新題雙留出 · Unseen learners and items · 新規学習者と未見問題 · Estudiantes y preguntas no vistos**](research/round44/README.md) · **PARTIAL / BLOCKED**

[**R43 · 有效来源与跨平台复验 · 有效來源與跨平台複驗 · EdNet replication and repeated evidence · 反復記録と外部検証 · Evidencia repetida y validación en EdNet**](research/round43/README.md) · **PARTIAL / BLOCKED**

[**R42 · 未来纠错与低成本蒸馏 · 未來糾錯與低成本蒸餾 · Future correction and low-cost distillation · 将来の誤差修正と低コスト蒸留 · Corrección futura y destilación de bajo coste**](research/round42/README.md) · **PARTIAL / BLOCKED**

[**R41 · 提前预警与增量价值 · 提前預警與增量價值 · Early warning and incremental value · 早期警告と増分価値 · Alerta temprana y valor incremental**](research/round41/README.md) · **PARTIAL / BLOCKED**

[**R40 · 等量调权与退出 · 等量調權與退出 · Matched exit decisions · 同量調整と解除 · Cuándo salir con el mismo ajuste**](research/round40/README.md) · **PARTIAL / BLOCKED**

[**R39 · 何时退出调权 · 何時停止調權 · When to exit · 解除の時機 · Cuándo dejar de ajustar**](research/round39/README.md) · **PARTIAL / BLOCKED**

[**R38 · 何时调权 · 何時調權 · When to reweight · 重みを変える時機 · Cuándo cambiar los pesos**](research/round38/README.md) · **PARTIAL / BLOCKED**

[**R37 · 逐人外部验证 · 逐人外部驗證 · External holdout · 外部検証 · Validación externa**](research/round37/README.md) · **PARTIAL / BLOCKED**

<a id="quick-zh-hans"></a>

**[暂停之后，何时值得恢复？](RENEWAL.md#results)**　固定读取次数后，三个样本中学到的暂停时机都没有胜过均匀随机选择。比较同一批机会，才能看出少出错是否只是少尝试。

**[旧记忆还能帮忙识别复述吗？](RENEWAL.md#copy-value)**　合成实验中，旧答案已经没有预测力，仍可用来判断新消息是否独立。估值网络在来源稳定时超过全读，未胜过十二条滑窗。来源突然变化时，收益转负。

**[按时点对齐恢复名额](RENEWAL.md#matched)**　在转移变化组，收缩模型增加了 108 次恢复。保留原来的选择，再按相同时点随机补足，平均损失更低。慢节奏组只要去掉特定一人，结论就可能翻转。

**[每人只能恢复一次，谁该先读？](RENEWAL.md#paired-time)**　42 人中，两人各有一次机会。学习等待代价后，23 人比按当次收益排序有所改善，平均损失却更高，两种策略都落后于同额抽签。

**[模型有分歧时，抽签更好吗？](RENEWAL.md#agreement-results)**　42 人配对中，三机制模型只在三项判断同意时决定先后，比始终用总分少损失 12.36，但比随机保留同样多次判断多损失 11.79。

**[停读后，值得再等吗？](RENEWAL.md#stopping-results)**　42 人中，连续等待比立即恢复多损失 134.57。最多只等一段少损失 23.75，但只有 16 人改善。

**[错停更少，净收益更大吗？](RENEWAL.md#pause-results)**　42 人中，错失代价下降 25.1%，避免损害也下降了 20.2%。比立即恢复平均少损失 23.61，只有 8 人改善。

**[值得再问一次吗？](RENEWAL.md#review-results)**　42 人中，付费复核 117 次，只改变了 4 个决定。两次有益，两次有害。计费后比只问第一票多损失 7.06。

**[独立研究样本 · 183 人](RENEWAL.md#nspn-results)**　在连续记录完整的 183 人中，付费复核只让 4 人比单用首票好。与情境滑窗的差距主要在复核前就已存在。

**[个人档案有用，为什么还会停读太久？](RENEWAL.md#synthesis)**　183 人中，123 人用本人历史比随机换用他人历史好。另 115 人中，59 人暂停后还有再读机会，只有 7 人恢复。平均损失仍高于动态全读。 [查看每次暂停的得失](RENEWAL.md#timing-results)

**[记忆权重该跟着情境变吗？](GATING.md#stress-results)**　在复用的 42 人样本中，边预测边调整权重并保护强固定方案，让 29 人改善。受损最重的 11 人平均仍有损失。两种方法都持续读取，慢节奏任务没有复现明确优势。 [20 人限幅验证](ACCESS.md#bounded-external)

**[怎么分配有限的记忆读取次数？](ACCESS.md#external-results)**　另一项独立研究有 20 人、每人 5 轮。只用最近 25 次时，恢复档案让 18/20 人比停用获益。但 80 次里有 79 次选择保留旧信息，学到的读法没有超过统一保留。

**[个人记忆何时值得恢复](INCREMENTAL.md#dose)**　在同一研究的 87 人中分开预测误停、漏读和误恢复的损失。第三次任务中，里斯本主组动态策略胜过只读前 50 次，但交换读取时刻表后仍保留 74% 的平均优势。尚不能确认成功匹配个人时机。 [等费用交换检验](INCREMENTAL.md#exchange)

**[连续停读的代价](INCREMENTAL.md#horizon-results)**　训练网络估计未来最多 75 次的净收益。12 组比较中，11 组的平均收益超过只估计接下来 25 次的网络，3 组超过用训练数据选定的停读点。校正区间均包含零。

**[个人档案含有什么信息](LAYERS.md#lisbon)**　在同一研究的 87 人、13,050 次早期选择中，固定读取本人的习惯和经验，在三组都比使用同组其他人的档案好。按需读取在里斯本主组胜过动作滑窗，尚未全面胜过学习转移的模型或状态滑窗。纽约组的简单停读规则仍有竞争力。 [本人档案与错配对照](LAYERS.md#identity)

**[记忆估值网络](REVERSAL.md#block-results)**　在另外 20 人的 3,000 次选择中，三机制比本次 Q 学习基线损失低，和滑动窗口仍难分胜负。网络从未完全停用档案。它相对全开的微小净优势来自假设的读取费折扣。 [为什么会省钱？](REVERSAL.md#block-cost)

**[何时值得调用个人记忆](REVERSAL.md#screen-results)**　同一天的两步任务中，限损后里斯本 40 人中有 34 人预测改善，纽约只有 11/27。另 42 人遇到环境规律变化时，按上一轮成绩停用的 6 份档案中，有 5 份这轮其实能带来净收益。

**[跨周个性化](REVERSAL.md#personal-results)**　24 人一周后再次参加任务。沿用个人行为参数并重置牌面证据，前 80 槽有 21 人在扣除假设费用后预测改善，后半程平均额外收益接近零。Q 学习和滑窗也能获益。

[另一组 16 人](REVERSAL.md#transfer-risk-results)中，统一策略每步都能校准时，保守混合扣费后均值略低于零。按剩余风险预算调权的探索方案恢复正均值，仍需独立验证。

[**阅读研究介绍并操作示例 →**](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#about-zh-Hans) · 模拟中的 A 最初权重为 0.900。B 与 A 没有关联时，遇见 B 后 A 保持不变。把关联调到 0.20 或 0.95，A 分别变为 0.460 或 0.911。三个结果来自同一个假设规则。

不同的记忆结构可能给出相同预测。目前的证据还不能证明人格或意识由哪种结构产生，也不能据此复制一个人。

**同一件新事，为什么会加深一段旧经历的影响、削弱另一段，同时让其余经历保持原样？** 本项目提出一个可以失败的解释。一个人根据已有记忆判断新事件和旧事的关联。每条旧记忆当前的影响力，既参与这个判断，也决定自己是否被更新。后来的行为读出这些变化。

**越不相信，反而记得越牢？** [在五语首页改变同一条消息的背景](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#about-zh-Hans)。一条反对消息让相信程度从 84.5% 降至 70.2%，模拟中的旧权重却从 0.800 升至 0.826。原规则由关联与旧强度决定增减方向。按证据方向修改后，旧权重降至 0.774。[判读、写回、缓存错误与估值网络](REVERSAL.md#interpretation)分别给出稳定和反转时的成败条件。

[旧关联更清楚，新关联会受损吗？](REVERSAL.md#overlap-results) 睡眠中有声音提示的材料与未提示的材料相比，早学关联的正确率高 5.29 个百分点，晚学关联低 8.28 个百分点。14 人同时出现这两个方向的差异。 改动权重只改变评分。按人预测未显示稳定优势。观测差来自不同材料，不能认定同一条记忆被恢复或破坏。

[旧反馈的方向必须保留吗？](REVERSAL.md#switch-results) 27 人的 6,480 个后段位置中，按条件恢复比按选项滑窗预测得更准。只保留冲突总量也取得了相近的分数。两批数据中，让强化学习和滑窗也能切换策略后，记忆模型都没有显示稳定优势。

[真人主动查证](REVERSAL.md#active-results) 50 人的 9,993 次有效决定中，36 人在按条件恢复时比持续隔离预测得更好。但抹掉旧反馈的正负方向也取得了相近成绩。 [现在用不上，值得先留着吗？](REVERSAL.md#reserve)

[选择预测与长期记忆](REVERSAL.md#external-results) 在另一项研究的 24 人、4,800 次选择中，只挡住短期读取，24 人的预测全变差。只阻止冲突记录转入长期，21 人改善。三机制平均损失低于滑窗、高于 Q 学习，两项差异都不确定。

**长期污染来自哪里？** [50 人的选择预测](REVERSAL.md#active-results)显示，固定参数下先去掉冲突的方向，再去掉它们的分母权重，后一步占两步总改善的 94.2%。个人校准后，持续隔离与全部保留的差异却不确定。不能把固定系数的优势直接当成永久删除的理由。

**为什么永久删除有时更好？** [跨参与者、跨访次的反转学习检验](REVERSAL.md#results)先用 24 人开发，再预测另外 16 人第二次来访的 1,279 次选择。固定参数时，仅禁短期读取使损失从 0.388 升至 0.445。阻止冲突记录转入长期统计则降至 0.332，同时限制两条路径时降至 0.320。新组合胜过普通 Q 学习和滑窗，但按人校准后两种对手都略好，差异尚不确定。

**值得再读四票吗？** 在[估值网络实验](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#value-zh-Hans)里，先看六票，只让 5% 的题追加复核。每万题中，解除“末两票一致就不查”的限制多答对 5.24 题，增加该类训练样例又多答对 5.22 题。最后与简单票差规则打平。切换复核费用，比较错率、纠错收益和阈值校准。[精确回放与代码](PROTOCOL.md#value-net)

**换到 6,000 次真人选择，判断仍成立吗？** [提前估计长期记忆的读取价值](PROTOCOL.md#retrieval-value)。同样可调用 1,200 次，网络相对随机每次选择少损失 0.000231 nat，相对简单不确定性规则多损失 0.001164。两项区间均跨零。八项比较中只有从 32 步继续训练至 128 步保留正收益。

**六个智能体需要每次都上场吗？** [ORCA 与协作复核](PROTOCOL.md#orca)比较先分工、分歧再查和按依赖退回。用 10,000 张图片的 511,000 份真人判断回放，先看两票，只有分歧才补四票。平均读 2.31 票，正确率 98.45%。六票全读为 98.59%，同预算随机读取为 96.11% 或 95.49%。在 6,930 种构造依赖图中，复核代码区分必选输入与可替代证据，正确找出了 41,616 次需要重核的下游状态。该检验假设依赖已经写全。两份同源回复可能一起出错，真实模型的费用和纠错率仍待实测。[代码](dmpm/orca.py) · [测试](tests/test_orca.py)

**三种机制合用能否胜过强化学习？** [真人选择与逐项消融](PROTOCOL.md#hybrid)比较可恢复抑制、动态改权和受保护的情境统计。开发组 50 人，三份外部档案共 198 份参与者记录、17,195 次评分。组合平均损失 0.476628，Q 学习 0.481038，普通滑窗加情境统计 0.475274。把训练人群也纳入 999 次重新拟合后，尚无同时战胜各强基线的证据。另一项 230 人任务里，仅在短窗缺少旧选项时读取长期统计，个人校准后的点估计改善，但仍未胜过只用短期抑制与改权。两项研究不能证明人格或意识形成机制。

[查看真人预测对比](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#human-zh-Hans) · [冻结迁移检验](PROTOCOL.md#c4-test)的 20 人、6,000 次预测中，三机制组合胜过对称 Q 和滑窗。对非对称 Q 的优势不确定，情境计数的平均损失更低。

**让对手也动态调权。** [追加检验](PROTOCOL.md#pool-test)让两种 Q 学习、滑窗和计数按以往预测表现共同投票。给这个组合再加三机制，三档等权平均损失仅下降 0.000073，C4 下降 0.000734。两项同时区间均含零。更换开发样本，各做 999 次重选和拟合后，两套数据上与 13 种对照的同时区间全部包含零。网页可切换固定模型和重新拟合两种口径。

**已实现的部分。** [动态记忆模型](PROTOCOL.md#plasticity)分别存储原始经历、持久权重和当下能否提取。当前事件没有直接提到某段旧事，另一条同时关联两者的经历也能让它被更新。合成例中，对同一条初始权重 0.90 的旧记忆，仅把关联经历的权重设为 0、0.20、0.95，结果就分别是 **0.90、0.46、0.91146**。七天后只把这条旧迹换回原值，模型给出的行动概率差分别为 0、−9.47、+0.18 个百分点。这些是程序内的干预结果。

**记忆也可能影响人接下来愿意读什么、先追问什么、看完信多少。** [试着改变阅读成本和正文可靠率](index.html#information)。 [信息选择实验](PROTOCOL.md#information)将这三步与旧迹写回分开。合成例中，读到相同证据后，两种模型的即时判断相同，一周后的追问概率却差 3.71 个百分点。对真实采样行为，28 人的先前按键非常有用。给强习惯对照再加完整的动态记忆，时间外损失从 0.129471 变为 0.129634，只有 7 人改善。另一个[同观测反例](PROTOCOL.md#information)显示，初选错误后，更多查看初选侧的试次有高出 20.48 个百分点的坚持率，但仅凭同一张表，观看方向的真实作用也可能为零。

[单一估值能解释三种回答吗？](PROTOCOL.md#information) 两个合成反例给出相反的警示。把选择性作答改成允许缺失的全体分析，原本 0.20 的最小冲突半径可以降到零。两个各自符合单一排序的人合在一起，平均表反而需要放宽 0.125 才能兼容。检验人格假设时要保留每个人的记录与所有未回答的机会。

**收益要归给哪种机制？** 在[九步合成实验](PROTOCOL.md#tradeoffs)中，行动有 75% 的概率符合规则。规则反转且不回来时，后六步的平均 Brier 损失从 0.308570 降到 0.269520，只需额外淘汰最早的记录，保留最近三条。再加原动态写回，损失反而回升到 0.271978。若旧规律恢复，单独淘汰也会有害。把可靠率调到 90%，试试[方向更新何时回本](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#gains-zh-Hans)。按相同容量、相同反馈和相同情境计数比较，才能判断额外更新是否值得。

**不知道旧规律会不会回来，怎样选策略？** [混合任务的收益边界](PROTOCOL.md#tradeoffs-mix)比较 19 种固定预测器。假设七成任务在反转后保持新规律，三成恢复旧规律。行动可靠率为 90% 时，情境计数加上方向更新的三条短记忆表现最好。降到 75% 时，同样的动态更新会增加误差。这里使用合成数据，尚未计入计算成本。

**为什么要保护罕见的旧经验？** [两槽反例与可执行检查](PROTOCOL.md#tradeoffs-tail)中，腾出位置学习新规则让平均损失下降约 4%，最差 1% 的平均损失却从 4.18 增至 15.54。只看平均数会掩盖这类风险。

**什么时候值得忘记？** [三个情境实验](PROTOCOL.md#forgetting)中，外观回到原情境并不能保证规则也回来了。第一步读出同为 0.808259 的两个系统，接触同一个新事件后，对目标旧迹的强度却分别变成 0.911458 和 0.483750。换成真实选择数据，按反馈是否变号来削弱历史，还没有稳定胜过保留相同总权重的对照。

**忘记和少查一次有什么关系？** [两次核查实验](PROTOCOL.md#routing)固定旧记录当时的可靠率为 80%。在环境以 75% 概率延续、每次查证成本为 0.01 的合成例中，照旧相信的平均总损失为 0.183048，暂不读取为 0.176372，按已知环境降权为 0.165472。环境完全稳定时，照旧相信反而胜过忽略。这里的“暂不读取”仍可恢复，不能据此建议永久删除。

**六个智能体要复制同一份记忆吗？** [共享与分工实验](PROTOCOL.md#coordination)把任务版本和证据来源统一，把各自判断分开。六条独立信号和同一条信号转述六次，即使全员同意，错误风险也不同。若一个代理按相同规则读取全部信号，就能给出相同的答案。[同批更新、串行写入与 Rust 示例](PROTOCOL.md#memory-implementation)展示代码结构如何改变谁能看到哪条记忆。

**真实数据给出的约束。** 目前不能认定这种更新比已有解释更可靠。

| 问题 | 重算结果 | 仍需区分 |
| --- | --- | --- |
| [选择能否改变后来对关联对象的偏好](PROTOCOL.md#revaluation) | 5 个实验共 280 份行为记录。增加动态列后前 4 个实验的平均预测略有改善，按人重拟合的区间都跨零。第 5 个实验 37/56 人变差 | 额外呈现、任务改变与遗忘 |
| [听到改写版后，旧话是否消失](PROTOCOL.md#versions) | 954 次成对作答中，527 次同时认出两个版本。听者和内容一起留出时，二次曲线稍优于非单调代理 | 并存、猜测、来源混淆 |
| [提醒能否影响未提到的对象](PROTOCOL.md#reactivation) | 公开文件中一组缺少可用物件表，另一组 49/49 个匹配编号的分组互相矛盾。不同映射均保留 | 少遗忘、真正增强和检索偏差 |

[真人协商](PROTOCOL.md#conversation)中，在 1,016 场对话上逐轮改写旧句影响，按双方身份留出并学习更新曲线，未稳定优于时间模型。[本人后续自评](PROTOCOL.md#personal-write)中，固定规则使 51 人中 34 人的外向性预测变差，另一组 80 人中有 53 人的健谈单题预测变差。现有结果要求继续检验关联累加是否过强。

[Titans 式线性对照](PROTOCOL.md#associative)把当前预测误差、历史动量和遗忘分开检验。在同一组日历线索下，给误差更新同时加入动量和遗忘后，外向性组 43/51 人、健谈组 51/80 人的后续预测变差。一个三步反例还显示，即使当前事件的预测误差为零，旧的查询也会因动量而改变。这些结果只约束所测的线性版本。

[更简单的对照](PROTOCOL.md#self-shrinkage)只保留本人均值偏离量表中点的三分之一。健谈组逐次预测误差为 0.076172，低于仅误差加遗忘的 0.077706，差值区间跨零。外向性组中直接用个人均值更好。

[弱记忆的恢复边界](PROTOCOL.md#weak-boundary)揭示当前假设的一个限制。默认规则下，旧强度一旦降到 0.40 或以下，就再也无法自行增强。连续六次加入同向新经历后，普通线索的选择概率从 0.632 升至 0.946，原记忆的强度却从 0.25 降到 0.034。需要单独追踪原来源。

[实验性恢复通路](PROTOCOL.md#recovery)允许新事件同时得到直接匹配和过去经历的佐证时，重新增强弱迹。外向性逐次误差从 0.034176 降到 0.033014，仍高于只读对照的 0.031255。反向证据和[同源复述](PROTOCOL.md#corroboration)也可能错误加强旧迹，因而保留该版本作为可否证的备选。

[纠正后的重放实验](PROTOCOL.md#correction-feedback)固定同一批实际发生的合成经历后，完整模型有 41/48 对在纠错后仍有超过 0.01 的概率差，只追加也有 43/48 对。若只看从未进入行动线索的 E、F，则分别是 13 对和 0 对。后者值得另设新样本检验。

**最重要的反例。** [把旧记忆固定在原值](PROTOCOL.md#fixed-readout)，只让人根据过去学到的关系解释新事件，在同一情境下也能产生 +7.63、0、−8.57 个百分点的行为变化。要检验变化是否真的写回了旧记忆，需要交叉改变测试情境和延迟，给各组平衡响应按键，并留出从未提前询问的对照。

“结构决定意识”是研究动机。已训练[逐句读出模型](PROTOCOL.md#turns)并检验了旧迹写回。还没有从一个人的生平材料验证完整人格模型，也未测量意识、验证脑机接口或实施临床干预。

[检验方案与原始文献](PROTOCOL.md) · [真人研究计划](PROTOCOL.md#future) · [本人文字与音视频](PROTOCOL.md#personal-materials) · [PTSD 与机制区分](PROTOCOL.md#trauma) · [离线图表](index.html) · [代码许可](LICENSE)

## 从一个可检验的问题开始

一道新题出现时，预测此人会先点提示，还是先独立作答。模型只能看此前的选择，预测后才能接收本题结果。

在 [ASSISTments 修正数据](https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010)中，用其他学生早期记录拟合。测试 20 所学校的 569 人、34,238 个后期选择。先对每个人求平均，再按人等权。对数损失越小越好。

| 输入 | 损失 |
| --- | ---: |
| 题型、可用提示数与做题量等条件 | 0.379281 |
| 只看前三题中先要提示的次数 | 0.267186 |
| 题目条件、最近四题各自选择、分段计数和本作业求助史 | **0.245005** |
| 在上一行基础上加入更早各段内部的次序 | 0.245137 |

更早时序在 311 人身上改善了预测，平均增益却为 −0.000133。按学校重抽的 95% 区间 [−0.000464, +0.000135] 包含零。对完全相同的 6,857 道题，冻结个人历史时增益为 +0.000745，逐题更新时为 −0.000280。[查看分折、时间顺序与敏感性](PROTOCOL.md#hints)。

## 预测很准，能判断记忆是怎样形成的吗

[指定动作实验](PROTOCOL.md#feedback)给出两个完全不同的生成过程。一种隐状态会自行改变，另一种状态会被刚做的选择改变。只看自然记录，两者对所有序列给出相同的概率。若先指定 12 次动作，再让模型自由选择，预报就会分开。

在[离线演示](index.html)中切换“指定与自主”。五种固定策略的混合能复现前四组模拟结果。只交换第 5 和第 8 步后，这个混合预报不变，写回模型的预报改变了 13.94 个百分点。若指定动作不被写入，这个差异就会消失。未在真人身上测试。

## 当事人已经改口时

如果七天前的“请主动给提示”衰减较慢，今天的“不要提示”衰减很快，只按权重投票，约 7 小时 49 分后就会偏回旧要求。用户这期间没有说过新的话。

[结构化示例](PROTOCOL.md#history)把行为、明确要求和派生摘要区分开。旧要求失效时，引用它的副本也要停止参与。3,600 个构造情形中，只停用原消息仍有 1,332 个偏向旧要求。正确标明来源时都能阻止旧要求复活。漏标来源仍会失败。该结果检验了给定标签下的逻辑，无法说明模型能从文本中识别这些关系。

[评分检查](PROTOCOL.md#rubrics)核对了 Memora 的 600 道模拟对话题。仅从判据分配看，平均 99 分仍可容纳 131 道题各违反一项回避要求。这是数学上界。验收还需单报有效信息的保留率和撤回后的误用。

## 哪些结果能在新任务中保留

按任务单独比较。下表的增益为对照减目标模型的损失，用未舍入结果计算。正值表示改善，不同任务的数值不能相加。

| 研究与复算入口 | 观察到的结果 | 仍然成立的其他解释 |
| --- | --- | --- |
| [真人协商](PROTOCOL.md#human-dialogue) · [CaSiNo 论文](https://aclanthology.org/2021.naacl-main.254/) | 1,016 场首次正式提议后预测接受。近期加权比等权改善 0.009047。两位说话人各自最后一句固定后，仅改变更早发言的权重为 −0.000384 | 接近提交时的话语已表达当下意向 |
| [逐句学习](PROTOCOL.md#turns) · [机制恢复](PROTOCOL.md#turn-recovery) | 双方隔离时，按角色学习快慢比例的损失为 0.277599，加上发言内容为 0.278281。把内容与发言错配，只在测试时改会多损失 0.002037，重新训练后相差 0.000810 | 已学会依赖某条线索，不保证这条线索提升预测。[两项输入](PROTOCOL.md#simple-turns)在探索性简化比较中表现更好 |
| [商品议价](PROTOCOL.md#market) | 在 507 场立即回应的官方测试样本中，全部词类损失为 0.215725，简化为回应者同意减否定后为 0.249414。露营协商中的简化优势未复现 | 双方的表态都重要。只看各自末句也有较强的表现。商品分开后仍无法排除参与者重合 |
| [冻结语言系数](PROTOCOL.md#transfer-text) | 露营转到商品，增益 +0.014982。其中 66.9% 来自没有发言的 12 场，排除后为 +0.005076。反向迁移增益 +0.005737 | 计分改善可来自截距和报价系数。两个方向互换提议者与回应者后点估计反而更好，重赋权范围跨零 |
| [换搭档](PROTOCOL.md#partners) | 179 位重复回应者中，加入跨搭档的个人稳定倾向改善 0.009980。只与两名搭档互动的 77 人中恶化 0.006867 | 跨场顺序不明，仅能评价回顾性一致性 |
| [选联系人](PROTOCOL.md#contacts) · [对话语料论文](https://aclanthology.org/2020.acl-main.353/) | 控制最近联系和次数后，实际顺序在两局留出中恶化 0.003898。校园网络 4,320 条消息等权改善 0.005918，308 位发件人等权恶化 0.007069 | 高频发件人的表现可主导按条均值 |
| [误认新词](PROTOCOL.md#recognition) | 190 人的末段 760 次测试中，加入过去的误认率改善 0.031571。再加过去的真认率为 −0.000487 | 群体中命中下降、误认上升，不能直接用于个体归因 |
| [练习时能否答对](PROTOCOL.md#retention) | 一项公开实验中，长间隔练习在两天后平均多答对 8 个百分点。模拟中两种间隔各自的轨迹完全相同，练习都能成功的题在 6 小时却能出现正负两种效应 | 原实验没有 6 小时测试。应同时保留练习答错后又答对的记录 |
| [跨日提醒](PROTOCOL.md#reminders) | 106 人认出旧图后的 1,279 次后期选择中，加单次经历改善 0.000622，再加所在情境为 −0.000092。两项区间均跨零 | 只分析成功辨认的情况，不能估计分配提醒的效果 |
| [反馈选择](PROTOCOL.md#bandit) | 230 人中，个人单指数损失 0.468633，个人 Q 学习 0.456813。控制各选项最近奖励后，更早奖励增益 0.000698，区间跨零 | 每个选项的最近反馈已能解释大部分差别 |
| [只调置信度](PROTOCOL.md#calibration) | 同折其他人校准后，单指数减 Q 仍为 +0.011722 [0.006774, 0.016469]。在本人、上一动作都相同的题对中，Q 的排序 AUC 也高 0.004150 | 即使借用测试答案，分折单调校准的单指数也追不上原 Q。这个极限只约束现有分数 |
| [个人对奖励的反应](PROTOCOL.md#response) | 两者都能调个人斜率时，单指数减 Q 的损失从 +0.007021 降为 +0.002054 [−0.002411, 0.008138]。118/230 人用 Q 较好 | 两者各自改善，差距缩小的区间含零。本次最低损失 0.449787 来自共用时间档的 Q |
| [逐题调权](PROTOCOL.md#online) | 单指数和 Q 逐题切换，平均改善 0.000827，重拟合区间跨零。给整段 Q 保留一半初始权重后改善 0.002662，但仅 83/230 人受益 | 同样偏向 Q 且不切换的后验改善 0.002859。没有证据说明主动切换是必要的 |
| [重复选择与奖励](PROTOCOL.md#choice-traces) | 两模型都看 12 列选择历史。扣除与选择重合的奖励后，个人换档时 Q 在 154/230 人上较好，平均反而多损失 0.002170。逐档重估后 Q 少损失 0.004199 | 少数人的大误差能改变均差方向。六种比较的区间都跨零 |
| [组合的外部验证](PROTOCOL.md#online-external) | 固定给近期模型 75%、含更早奖励的版本 25%，平均改善 0.002190 [0.001134, 0.003434]。用历史次数和总量代替旧奖励次序并重训，损失只增加 0.000018 | 已知有过哪些奖励可能有用。没有分辨出记录其完整顺序的稳定收益 |
| [镜像奖励实验](PROTOCOL.md#clock-mirror) | 14 步动作不变、奖励镜像。用第一块数据拟合后，按访问次数或按题数衰减的模型在 230/230 组个人参数下给出相反方向 | 未给人施测。两侧概率差都达到 1 个百分点的仅 75 组，奖励幅度缩小时为 52 组 |
| [换三个样本](PROTOCOL.md#transport) | 17,195 次后期选择。按三个样本等权，单指数 0.528296，Q 学习 0.540806，八项近期对照 0.480356 | 任务和奖励尺度改变会影响相对排名 |
| [延迟反馈](PROTOCOL.md#delayed) | 142 人两场共 31,660 次末段选择。分栏场输入总和，正确归到两题前比错归到一题前改善 0.021358，四项同时区间 [−0.000024, 0.042739] | 固定选项的延迟固定，无法检验同一选项的反馈乱序 |
| [外向性自评](PROTOCOL.md#states) · [双向迁移](PROTOCOL.md#state-transfer) | 两个人群后期分别有 51 人和 314 人。累计均值均优于逐人选择衰减时长。跨人群迁移的两项均方误差增益区间都跨零 | 作息和测量日程也能产生周期 |
| [答题节次](PROTOCOL.md#schedule) · [第三组健谈单题](PROTOCOL.md#beck) | 只用同一研究中其他人的早期记录拟合。控制当日第几次作答后，24 小时记忆项在六天样本中改善了预测，六周样本未复现。第三组两周分析也未见稳定增益 | 六天的量表误差改善 4.39，但仅有 175/314 人受益。第三组原定切分下只有 5 人可评 |
| [人格测量](PROTOCOL.md#validity) | 两组分别有 116、136 人完成指定六天。五个维度的三日重测相关比单日高 0.184–0.275。另在有前测的 135 人中，五维同名相关都高于 0.30，但没有一维比同行同列所有异名相关的绝对值高出 0.10 | 平均三天能减少测量噪声。单凭稳定性提高无法确定动态记忆机制 |
| [五维预测](PROTOCOL.md#profiles) | 已知本人整体评分水平后，保留五个维度的相对差异，使两组留出均方误差下降 0.1934、0.1974。再按日期学权重，平均误差却比校准均值高 0.0142、0.0193 | 预测后期同一份量表的均值，未验证旁观者评价或下一刻的行为 |
| [个人更新](PROTOCOL.md#adaptive) | 每次自评后调整 24 小时项。六天组平均误差从 432.04 降至 428.34，314 人中却有 187 人的预测变差。三组人均增益区间均跨零 | [把系数换给别人](PROTOCOL.md#exchange)时，随机换人本身的波动就能造成一部分误差差距。逐人的误差上限也不能保证人人获益 |
| [模拟对话检索](PROTOCOL.md#dialogue) · [更新捷径](PROTOCOL.md#updates) | RealPref 的 600 题中，无衰减检索首位命中 204 个，固定半衰期 32 块命中 77 个。两项更新任务还可利用长度与位置 | 找回原话、推断现时偏好和预测下一步行动是三项不同能力 |

## 快速复现

在仓库根目录运行 Python 3.10 或更新版本。以下命令不需要联网、密钥或 GPU。标准库可以完成基本演示。完整回归需要 NumPy 与 SciPy。公开真假评分表的复算另用 rdata 1.1.0 与 pandas 3.1.1。另用 openpyxl 读取对话再认表、选择实验排除表与人格研究问卷。程序只向终端写结果，测试不会下载数据。

```sh
python -B -m unittest discover -s tests -v
python -B -m dmpm
python -B -m dmpm.plasticity
python -B -m dmpm.information
python -B -m dmpm.forgetting
python -B -m dmpm.coordination
python -B -m dmpm.tradeoffs
python -B -X utf8 -m dmpm.routing --lang zh-Hans --stay 3/4
python -B -m dmpm.plasticity --factorial
python -B -m dmpm.plasticity --transfer
python -B -m dmpm.lineage
python -B -m dmpm.lineage --corroboration
python -B -m dmpm.lineage --source-holdout
python -B -m dmpm.probes
python -B -m dmpm.probes --readout
python -B -m dmpm.coupling
python -B -m dmpm.history
python -B -m dmpm --panel
python -B -m dmpm --savings
python -B -m dmpm --dissociation
python -B -m dmpm.feedback
```

检出仓库后，用浏览器打开 `index.html`。在“新事与旧迹”里调节两段记忆的初始权重，比较全更新、仅追加与只恢复一条旧迹。在“人格测量”中选择一项特质，核对最强异名相关和固定水平模型的预期。可以改变衰减时间、提醒强度和归一化方式，比较同一组真实对话或自评在不同对照下的得分。用“改口与撤回”切换消息类型、经过时间和副本数，检查投票是否违背当前要求。用“跨任务检验”切换预测方向和计分样本，查看无人发言时仍会出现的改善。用“个人更新”比较各组改善人数，改变允许的累计误差和实际答案，查看模型何时会减少调整。图表在本地运行。

复算外部数据时，按上表链接取得对应版本，保持原始文件不变，路径换成文件所在位置。各项版本和筛选规则见[实验方案](PROTOCOL.md)。以下命令分别用于自评、求助、误认、协商和反馈选择。

```sh
python -B -m dmpm --states 0021_gundogdu_ts.tsv set_E.csv --json
python -B -m dmpm --states 0060_beck_ts.tsv --json
python -B -m dmpm.validity /path/to/surveys --bootstrap 4999
python -B -m dmpm.delayed /path/to/df.cleantransform.csv
python -B -m dmpm.hints skill_builder_data_corrected_collapsed.csv
python -B -m dmpm.recognition source_data_UTF8.csv --bootstrap 1999
python -B -m dmpm.negotiation casino-corpus.zip --reweight 999 --partners
python -B -m dmpm.turns casino-corpus.zip
python -B -m dmpm.response NoisyRNN_fulldata_behavior.zip --bootstrap 999
python -B -m dmpm --bandit NoisyRNN_fulldata_behavior.zip --checks --json
```

**两个可核验的设计问题。** [同一个人要答几次](PROTOCOL.md#repeated)给出短记忆策略完全匹配四组平均值的例子，并比较重复作答的检验功效。[摘要要留多少信息](PROTOCOL.md#shared-summary)显示，合成补访中保留所有判断需要七种摘要，恢复最优回访策略需要十种。后者有六种摘要能唯一反推原答。

## 最小模型

```python
from dmpm.memory import Memory, predict

history = [
    Memory("old", -18, -1, 0.95, 0.95),
    Memory("middle", -8, -1, 0.80, 0.85),
    Memory("recent", 0, 1, 0.10),
]
before = predict(history, day=3)
after = predict(history, day=3, cue="recent", multiplier=2.5)
print(f"{before.probability:.2%} -> {after.probability:.2%}")  # 24.74% -> 44.60%
```

[读出函数](dmpm/memory.py)对两次预测使用同一份冻结历史。正效价支持先看提示，负效价支持独自尝试。参数为示例值，19.86 个百分点的差是模型预测。要估计实际提醒效应，需要随机对照。

[个人校准](PROTOCOL.md#individual)、[时间外验证](PROTOCOL.md#dates)、[随机提醒](PROTOCOL.md#cue)和[固定面板](PROTOCOL.md#panel)提供合成对照。可在同样的历史中替换机制，观察什么时候会误判。用[判别实验](PROTOCOL.md#distinguish)检验时距和选择序列能否区分两种解释，再决定是否值得采集真人数据。

## 研究进度与接续

**[256 人、37,350 次选择的预设验证](RENEWAL.md#missed-results)**　恢复时机与净收益两项检验均未通过。相对动态全读，允许放弃试读平均少获益 186.47 微纳特／日历位置。191 人出现净损失，其中 145 人只是多付筛查费。实际暂停的 111 人中，65 人改善、46 人受损，平均仍未胜出。[三组证据与下一步](RENEWAL.md#synthesis) · [复算代码](dmpm/missed.py)

**[哪里值得改](RENEWAL.md#price-results)**　实际日历固定后，动作窗首停后不再恢复，比三机制可选试读少买 128 段，也少恢复 41 次。即使免费，动作窗在本样本均值上仍占优。个人配对区间跨零，不能断言在新样本中也会如此。交叉诊断提示分别检验底层预测和读取时机。

**[外部实验中的回忆增量](RENEWAL.md#event-results)**　用 50 人拟合、83 人检验、125 人另作迁移。只允许用过去轮次的回忆报告。在两组中，加入过往回忆误差的模型均未稳定超越已有行为基线。[计算与复现](dmpm/event_recall.py)

还要分别核验估值器在选中样本上的偏差和团队判断的共同来源。合成写回网络已有逐单元前向核对，真人轨迹的复核购买与停读路径也做了数值复算。共享一部分基础预测代码，仍缺完全独立实现。多智能体部分先检查[六人同步反例](PROTOCOL.md#arrival)，把平票和严格多数分开计数。

下表区分真人观察与合成反例。预测增益按对照损失减去候选损失计算，正值表示预测改善。每项比较使用该行链接中注明的对照与分母。

| 检验 | 已复现的结果 | 下一步怎样推翻当前解释 |
| --- | --- | --- |
| [档案匹配与再读时机](RENEWAL.md#synthesis) | 183 人中 123 人用本人档案优于平均错配。另 115 人中，三机制估值策略比动态全读平均多损失 231.19 微纳特 | 同日历配额交换与动态全读分别计分，分开检验选时与回本 |
| [误停、漏读与误恢复](INCREMENTAL.md) | 在第 3 次任务的里斯本 40 人中，动态读法优于同起始强度的前 50 次停读。时刻表与本人匹配的增量未通过等费用检验 | 优先检验个人时机的净增量、持续漏读和新样本中的最差群体损害 |
| [三层记忆和错配对照](LAYERS.md) | 87 人的早期任务显示本人档案包含可迁移信号。调整读法后，在三个组里都未证明动态策略优于固定调用。两段确认能在模拟反转中暂停旧习惯 | 在全新样本预先固定截止点和恢复标准，对比强基线、误触发与真实读取成本 |
| [调用前估值](REVERSAL.md#block-valuation) | 在留出的慢速组，完整三机制对 Q 学习的预测优势在估值前已存在。网络始终调用至少一部分参数。个人习惯反转时，合成检验发现估值器给错了降权对象 | 用新样本检验多次确认后分项暂停和恢复，加入模型化强化学习，测量分开读取的真实成本 |
| [个人记忆的使用与费用](REVERSAL.md#external-protection) | 两地及另一个变化任务共 109 人、32,700 次第四轮选择。分期开放风险预算让档案影响更多预测，平均收益没有提高。上轮成绩筛查漏掉 5 人 | 用未参与设计的新样本区分人和环境的变化，计入筛查费、恢复代价及漏开机会损失 |
| [判读和写回](REVERSAL.md#interpretation) | 800 组合成条件下，判读偏置使即时概率平均绝对变化 3.91 个百分点，写回后的隔离测验只变 0.065 个百分点。缓存遗漏旧权重使 570 格判读出错 | 单独操纵证据方向、来源独立性和旧状态版本，按真实延迟选择衡量写入净收益。检验在关系改变时能否及时停写 |
| [冲突记录该保留多久](REVERSAL.md#results) | 固定参数下两项删除使损失降低 0.068002，15/16 人改善。让两套模型分别选参后收益为 0.035909，区间跨零。组合 0.280930、校准 Q 0.279071、校准滑窗 0.279035 | 在另一批人上预先锁定冲突延迟转存、同等权重随机阻断与按独立证据恢复。分别检验反转、单次误导和旧规则回返 |
| [复习间隔与测验时间](PROTOCOL.md#spacing-cross) | 96 人词表实验中，隔一天相对同日的回忆率差从 −14 转为 +10 个百分点。324 种符合舍入的计数组合都保留这个反转 | 交叉改变提取线索和测验时间。课堂重读实验的长测差异未显著，不能把某一间隔当作通用最优值 |
| [何时继续查证](PROTOCOL.md#option-check) | 两个条件独立的合成信号下，每次核查费用为 3/64 时，固定查两次净值 −3/128，首次为正才续查净值 +3/512 | 将第二条改为转述，测试估值器是否仍错误追加，并与改查独立来源比较 |
| [行为时序中的读取价值](PROTOCOL.md#retrieval-value) | 20 人 6,000 次选择，等额网络未稳定胜过三项对照，选中处明显高估收益 | 开发期嵌套整人分折、缩减高估、计入长期状态维护费，保留未见样本 |
| [估值、搜索与复核](PROTOCOL.md#value-net) | 5% 预算下增量网络、风险网络和票差规则均净增 32.03 题／万题。校准能大幅降低过度复核 | 以真实时序、相同事前信息和成本检验取回长期记忆的增益，单列未审样本与来源重复 |
| [抽审能否还原复核收益](PROTOCOL.md#joint-audit) | 合成例中，按标称概率加权会把净亏判成净赚。计入额外取答案费用后，两者都亏 | 先核每个来源被选中且有答案的实际联合概率，再比较复核政策。未知时保留范围和未回应项 |
| [ORCA 与按需复审](PROTOCOL.md#orca) | 真人投票回放较每题读六票少读 61.57%，命中率下降 0.134 个百分点 | 保留一致题随机审计，匹配实际成本，区分同源伪一致、异构模型和熟悉证据带来的收益 |
| [三种机制的组合](PROTOCOL.md#c4-test) | 冻结的 C4 共 6,000 次预测。优于对称 Q 和滑窗，未同时胜过非对称 Q 与情境计数，移除长期统计使结果变差 | 保留失败例，改在未见的固定期、反转和旧规律回归任务上测量恢复所需时间 |
| [允许对手自行调权](PROTOCOL.md#pool-test) | 四个对手已经可以按过往表现调权，增加三机制只带来 +0.000073 和 +0.000734 的平均增益，均未排除零 | 固定模型数、存储和调参预算，比较替代第五项、延迟反馈及强度触发的回流 |
| [反馈变号与六种记忆规则](PROTOCOL.md#forgetting) | 198 份记录，17,195 次选择。六种概率平均相对近期基线，按档等权改善 0.002914，按人等权反而损失 0.000172 | 先冻结目标人群和基准，再换一批未见材料及参与者。六种规则没有六份独立证据 |
| [记忆共享和撤回](PROTOCOL.md#coordination) | 六条合成二元证据，只答当前概率需区分 7 种状态，任意撤回一条再答需 64 种 | 等总成本比较独立处理、分工共享及同一模型直接阅读，跟踪纠错后是否还使用过期来源 |
| [区分想看、查证与采纳](PROTOCOL.md#information) | 两个意愿任务中，个人历史相对总体率的损失增益为 +0.00605、+0.05339。只有后者的回访者区间高于零。允许未回访者不同后，两项均不保证获益 | 随机改变题名与阅读成本，交叉提供同一正文。全程记录跳过和未作答，分开检验查看、信念增量和延迟写回 |
| [先读、读过与重新选择](PROTOCOL.md#restudy) | 在两种相反计分表的 69 人中，高分概念多出 38 次访问，36 次来自重选。简答优势仍无充分证据 | 随机改变已读与未读资料的任务价值，分测首选、回访、信念修正和延迟记忆 |
| [重复、相信与辨真](PROTOCOL.md#repetition) | 68,800 条公开评分中，旧题高 0.3701 分。真题更常被判真，假题误报也多 11.96 个百分点。按人与题同时重抽，辨别改善区间跨零 | 比较同一来源复述和独立来源核实，并让部分人先行动、后评分，检验提问本身的影响 |
| [记忆要为哪种选择服务](PROTOCOL.md#valuation) | 枚举 64 种合成记忆分割。容量为四格时，最适合报概率的分法与最适合做选择的分法不同 | 分开观察买不买信息、先问什么和最后信几成，用统一奖励的延迟探测区分存储与临时选择 |
| [旧关联消失，影响还在吗](PROTOCOL.md#trace-audit) | 排除开发示例后，4,032 条合成路径中有 244 条只恢复第一段记忆仍留下差异，22 条的第二段影响后来反向 | 分别比较同一输入下撤销关联、重新选择阅读内容与删除事件。明确未来能问什么，再比较模型需要保留多少信息 |
| [记住内容还是出处](PROTOCOL.md#probe-budget) | 两种已知答题规律下，联合判断最少需 24 次，按差值切分需 27 次，只测一类需 29 次。重复同一答案会破坏保证 | 先测独立题与复述题的相关，分开报告全部测试和作出判断者中的误判比例 |
| [旧文字能否预测新题查证](PROTOCOL.md#writing) | 在预设有稳定倾向的三组合成作者中，只有一组的旧自述增益区间排除零。直接沿用旧题的自述可信度，三组均受损 | 比较同人此前实际行动和文字的增量，隔离作者、题材及版本，校准新情境下的可靠性 |
| [练过与没练过的内容](PROTOCOL.md#selective-practice) | 两项公开实验中，主旨或细节练习对目标要点的优势比其余要点高 13.93–29.96 个百分点。其余要点的区间均跨零 | 控制练习时长和反馈，对同一文本中强、弱及无关联的未练要点分别预测，保留帮助和干扰两种结果 |
| [改变旧权重与关联证据](PROTOCOL.md#plasticity) | 合成交互为 +0.482014。已知更新比值的读取规则也能复现全部 360 个预测 | 第二次事件后最大概率差仅 0.000114。按现有六种合成条件，单一 B 探针达到 80% 检出率、至多 5% 误报率的必要下界约为 6,414 万次独立回答。[换用新线索 Z](PROTOCOL.md#cue-transfer) 后固定参数下的差异增至 0.243，仍需约束新线索读取增益 |
| [预测本人的后续自评](PROTOCOL.md#personal-write) | 外向性 51 人中 34 人均方误差升高，平均增益 −0.002921。健谈 80 人的增益区间跨零 | 先在开发人群冻结规则和获益判据，再在未参与开发的人群上按时间计分，保留两组失败例 |
| [留出整项选择实验](PROTOCOL.md#revaluation) | 第 5 项实验 56 人中 37 人变差，平均对数损失增益 −0.003694 | 用未见过的实验独立改变间隔和重复呈现，检验动态特征改变的方向 |
| [先问旧事会否改变选择](PROTOCOL.md#prior-probe) | 两个合成世界有完全相同的探测后回答。直接测的组间差却分别为 +1/3、−1/3 | 随机改变是否先问。四格设计的 1,296 种观察数组中，有 1,226 种不能确定交互的方向 |

代码现已覆盖合成反例、历史重学曲线、个人反馈选择、跨日提醒、逐句训练、自评、词语再认、求助、对话检索及互动行为。能从历史预测某个人，与能识别此人的遗忘机制，是两个独立问题。当前证据支持在任务内检验个体差异，尚未确立一种跨任务通用的时间权重。

| 下一项检验 | 需要先固定的条件 | 何时收窄结论 |
| --- | --- | --- |
| 近期奖励与较早历史 | 配合[等频十四步镜像](PROTOCOL.md#clock-mirror)和[只交换两步的对照](PROTOCOL.md#clock-position)，检查固定位置策略、反馈接收与动作遵从，再换奖励日程复测 | 优势无法跨日程复现时，只报告该任务的预测结果 |
| 日历时间与访问次数 | 独立改变时间和插入事件数，先用[强制选择序列](PROTOCOL.md#distinguish)检查模型恢复与遗漏机制误判 | 不可区分时报告等价范围，并保留反例 |
| 自主与指定动作 | 先用可控制的写入规则验证[五段等长记录](PROTOCOL.md#feedback)，再独立检验人对指定动作的记忆 | 指定动作未被编码，或替代策略同时通过，不能把预测反转归因于反馈 |
| 人格测量 | 独立观察者或非重叠题目检验同名维度，再预测同一人后续相对本人均值的偏离 | 若只改善跨人排序，不能归因于本人状态的动态更新 |
| 非侵入式个人辅助 | 先记录授权和撤回范围，冻结题目、模型及预测时点。分开测当次帮助和无提示的延迟表现 | 如果只对高频用户有效或更常违背新表态，不能声称普遍受益 |

**下一次收集个人材料时，先保留一次没有提示的预测。** 同一段日记、口述和视频若源自同一事件，按事件分组，只使用预测截止时已经可见且获准使用的版本。对待预测行为先锁定时间、预测值和可见输入，再随机决定是否询问旧事。把首次无提示结果与提问后结果分开计分，避免把模型刚刚给出的提示误当作个人记忆的自然变化。来源隔离可用 `python -B -m dmpm.lineage --corroboration` 复核。

**复现实验时同时保留失败情形。** 在[探测顺序实验](PROTOCOL.md#prior-probe)中，每格最多一条误记和四格合计最多四条误记，都能确定 70 组交互的方向。两种规则允许的观测与真值配对数分别为 234,256 和 771,088。每格改为七人时，连方向结论也可能不同。立项时先明确误差发生在哪一层，再决定哪种结论有数据支持。

**个人材料的留出检查。** [合成来源审计](PROTOCOL.md#source-holdout)固定 16 条新情境测试记录。历史取前三个来源时，每人最多有 24 条。若扩大到全部 48 条，就有 16 条来自测试来源。事件编号即使完全不重合，也只能评估熟悉来源的新情境。下一次在同一来源集合内比较 6、12、24 条等比例历史，单独检验多看历史能否改善预测。

**反馈实验的外推边界。** [配对敏感性检验](PROTOCOL.md#coupling)固定 48 份合成脚本，只改变两路行动的随机配对方式。纠错后预计有 34.32 至 46.40 对仍会分开。两路都没有错误事件、但各自随机行动时，也有 42.85 对。下一步让同一开局对应两种未揭示的后续情境，并对照同样随机条件下从未发生错误的两条路径。

**2026-12-28 进度。** [29 人重叠关联实验](REVERSAL.md#overlap-results)已按人复算并做留一人预测。按睡前两项成绩选择提示没有优于训练组平均。五语首页可调整新旧知识的相对权重。此前的[双选 24 人](REVERSAL.md#external-results)、[主动查证 50 人](REVERSAL.md#active-results)和[规则切换 27 人](REVERSAL.md#switch-results)是不同的预测任务。[三机制及等预算切换](REVERSAL.md#switch-audit)未证实跨任务稳定优势。下一步用新批次区分只读恢复与恢复写回，检查新知识损害、拒绝率和持续污染。

| 哪个问题仍未解决 | 当前证据 | 下一次检验 |
| --- | --- | --- |
| 如何分辨真实恢复和近期反馈放大 | 无符号和纯短期对照都有相近预测 | 使用[六步配对历史](REVERSAL.md#reserve)，独立改变旧规律是否回归，加入同等近期信号的对手 |
| 污染来自什么 | 固定参数下旧记录占据分母的影响很大，校准后分解会变 | 匹配方向、年龄与总质量，另测同源重复、冲突隔离、错删与恢复成本 |
| 记忆怎样改变查证和相信程度 | 近期一致及冲突信息改善查证预测，[判读模拟](REVERSAL.md#interpretation)能改变即时信念 | 自选与随机展示交叉，对相同材料分别测复述、信任和撤掉提示后的选择 |
| 个人材料能否预测本人的变化 | 尚未有同一人的多模态、跨时、独立结果验证 | 先按事件根分组，再生成摘要。留出新事件和未来时间，分开测个人内变化与个人间差异 |
| 多智能体共享什么 | [依赖检查](PROTOCOL.md#orca)能追溯部分失效，真实协作纠错与计算费未确证 | 共享版本化事实并保留各自解释，撤回后检查摘要、缓存、模型残留和重复来源 |
| 人格和意识主张 | 现有证据限于任务表现，无法判明意识形成机制 | 先要求跨任务和独立观察者的预测结果，临床效果与辅助芯片另需独立证据 |

**前期进度，2026-12-27。** 三机制的完整消融、C4 迁移、联合调权和 ORCA 复核回放已接入。程序和独立逐条算法已核对所选参数下的预测。新的[反转学习验证](REVERSAL.md#results)已单独报告。早期实验的独立开发选档复核与受限通信验证仍待完成。合成实验中保留全部历史、按时间衰减和按情境查找各有获胜条件。真人选择预测中，变号衰减相对同质量对照未显示稳定改善。下一项主检验是“过去对来源的判断，能否预报一个人接下来选择哪条证据，并改变阅读后的信念”。按下列顺序接续。

1. **先划清能验证的部分。** [真人阅读](PROTOCOL.md#restudy)有选择、时长与简答成绩，[重复判断](PROTOCOL.md#repetition)有真假评分。两份资料的参与者和任务不同，不可以拼成同一个人的连续经历。[合成作者](PROTOCOL.md#writing)只检查信息隔离和评分，不作为本人预测效果的实证。
2. **锁定下一次预测。** 在揭示新证据前，冻结每人的历史版本、可用来源、阅读成本和两条候选问题。将同源复述或独立复核、是否先询问态度分别随机分配。保留随机指定阅读的对照组。先报选择，再报信念变化与延迟行动。比较[固定旧迹](PROTOCOL.md#fixed-readout)、[提问顺序](PROTOCOL.md#prior-probe)、完整历史重演和动态写回，保留同一时间和来源预算。优先在[未见来源](PROTOCOL.md#source-holdout)及新材料上评分，按初始分配作主分析。主动打开者的结果另列为描述，避免把自选差异解释成阅读效果。
3. **保留能推翻解释的结果。** 若选择改变而共同输入下的后续表现不变，只支持阅读分配变化。若重演与写回对所有合法提问都同律，保留两种解释。只有能独立干预时才使用[内部恢复检验](PROTOCOL.md#trace-audit)。对漏答、来源误标和退出造成的排序反转单独复核。未取得逐项分母或缺独立复算的数字不入表。

**待接续的证据。** 把延迟送达与主动退出分开，检验提问是否改变偏好，检查评分标尺漂移和小群体反向结果。还需验证多模态本人材料相对本人行动历史的增量，并在[相同开局的不同未来](PROTOCOL.md#coupling)中保留无法提前辨别的情形。

**仍待复核的两项比较。** 反馈实验的额外贪心基线还缺选取探针、读出时间和同分处理的完整规则。近似算法还缺分桶合并与提前停止的成本明细。这两项不进入精确上下界的计算。跨材料的线索干预还需分别报告全体与条件分母，并在锁定的未见材料上核验误报与检出能力。不能以某个参数点出现显著差异替代整个范围的保证。

**首页核验。** 五种语言各有研究假设、动态权重示例、数据结果与证据限制。四种屏宽共核对 100 个页面状态和 2,020 个示例参数组合。完整实验目录和详细方案保留中文。

**本轮复核。** Python 3.12.15 完整环境通过 790 项，关闭可选依赖后 370 项通过、420 项跳过。[新增测试](tests/test_overlap.py)覆盖方向、分母、留整人、平手、评分边界和扰动。五语首页核对 425 组交互结果和 20 种语言与宽度组合。原有 Rust 片段尚未编译。

**此前复核。** 2026-12-26 在 Python 3.12.15、NumPy 2.5.4、SciPy 1.18.1、openpyxl 3.1.5 环境通过 631 项测试。Python 3.14.9 用 `python -B -S -m unittest discover -s tests` 通过 327 项，另 304 项因可选依赖跳过。合成反例、公开观测和未能复现的比较分开记录。数据出处、运行命令及未通过的假设见[实验方案](PROTOCOL.md)。

<a id="quick-en"></a>

## English

**[When should reading resume?](RENEWAL.md#results)**　With the same read budget, learned pause timing failed to beat uniform random timing in all three samples. Matched opportunities help distinguish better decisions from fewer attempts.

**[Can an obsolete memory help detect a repeated report?](RENEWAL.md#copy-value)** In a synthetic task, an old answer with no predictive power still helped assess a new report. With stable sources the value network beat reading everything but trailed a 12-observation window. An unannounced shift made its net gain negative.

**[Matching the number of restarts at each decision](RENEWAL.md#matched)**　In the changing group, shrinkage added 108 restarts. Keeping the original choices and filling those slots at random at the same times reduced loss further. In the slower group, omitting one person could reverse the result.

**[One restart per person. Who goes first?](RENEWAL.md#paired-time)**　With one restart each, learning the cost of waiting helped 23 of 42 people compared with ranking immediate gains. Mean loss rose. Both rules lost to an equal-budget lottery.

**[When the scores disagree, should we draw lots?](RENEWAL.md#agreement-results)**　Among 42 people, relying on the model only when all three rankings agreed lowered loss by 12.36 versus using the total score every time. Randomly keeping as many model decisions lowered loss by a further 11.79.

**[Should recall wait another block?](RENEWAL.md#stopping-results)**　For 42 people, repeated deferral cost 134.57 more than immediate recall. Waiting at most one block saved 23.75 on average, but only 16 people benefited.

**[Do fewer harmful pauses improve net value?](RENEWAL.md#pause-results)**　Across 42 people, missed value fell 25.1% and harm avoided fell 20.2% versus the earlier one-step rule. The new rule saved 23.61 on average over immediate recall, yet only 8 people benefited.

**[Is a second opinion worth its price?](RENEWAL.md#review-results)**　Across 42 people, 117 paid reviews changed four decisions. Two helped and two hurt. Including fees, loss rose by 7.06 compared with the first opinion alone.

**[Separate study · 183 participants](RENEWAL.md#nspn-results)**　Only 4 of 183 participants with complete trial sequences benefited from paid review over the first opinion alone. Most of the gap to the state window was already present before review.

**[When does a useful memory stay offline too long?](RENEWAL.md#synthesis)**　For 123 of 183 participants, their own history beat the average mismatched history. In another 115, only 7 of 59 with a chance to resume did so. Average loss exceeded that of continuous access with adaptive weights. [Inspect the costs of pausing](RENEWAL.md#timing-results)

**[When should memory weights change?](GATING.md#stress-results)**　On 42 previously studied participants, sequential mixing with a strong fixed predictor helped 29. The bottom 11 still lost on average. Both policies kept reading. The advantage was inconclusive in the paced task. [Allocation caps in 20 people](ACCESS.md#bounded-external)

**[How should a fixed memory budget be shared?](ACCESS.md#external-results)**　In an independent dataset of 20 participants with five visits each, with a 25-choice window, 18 of 20 people benefited from reopening a profile compared with keeping it off. The rule retained old information 79 times out of 80 and did not beat uniform retention.

**[When should a memory be read again?](INCREMENTAL.md#dose)**　We separated the costs of stopping early, staying off and restarting in 87 people from the same study. At visit three in Lisbon, adaptive access beat stopping at 50 choices. Swapping schedules preserved 74% of that advantage. A benefit from matching the timing to the person remains uncertain. [Equal-cost schedule test](INCREMENTAL.md#exchange)

**[Costs of prolonged suspension](INCREMENTAL.md#horizon-results)**　Training on up to 75 choices improved mean returns over a 25-choice target in 11 of 12 comparisons. It beat a fixed cutoff chosen on training data in 3. All adjusted intervals included zero.

**[Does the archive need to match the person?](LAYERS.md#lisbon)**　Across 13,050 early choices from 87 returning participants, a fixed read of habits and feedback worked better with the correct archive in all three cohorts. In the main Lisbon group the adaptive model beat an action window. There was no general win over learned transitions or a state window. A simple cutoff remained competitive in New York. [Archive substitution test](LAYERS.md#identity)

**[Valuing memory before use](REVERSAL.md#block-results)**　On 3,000 choices from 20 new participants, the three-mechanism model beat this Q-learning baseline. Its lead over a sliding window was uncertain. It always loaded some history. The small net edge over loading everything came from assuming partial reads cost less. [See the cost breakdown](REVERSAL.md#block-cost)

**[When to use a personal history](REVERSAL.md#screen-results)** · With a loss cap and a hypothetical fee, predictions improved for 34 of 40 people in Lisbon and 11 of 27 in New York. In a separate group of 42 facing changing transitions, a rule based on the previous session withheld six profiles. Five would have helped in the next session.

**[Using a returning visitor’s history](REVERSAL.md#personal-results)** · Carrying over personal coefficients while resetting card evidence improved early predictions for 21 of 24 returning participants after a hypothetical charge. The average advantage was near zero after calibration on the current visit. Q-learning and sliding windows also benefited early.

[A separate group of 16](REVERSAL.md#transfer-risk-results) faced a stronger benchmark that adapted every trial. The conservative mixture failed to demonstrate a net benefit. A post-hoc loss cap showed a positive mean and needs a new sample.

**How does memory shape the next choice?** A reminder can strengthen the influence of one experience, weaken another or leave both unchanged. We test whether the strength of each memory and the links a person has learned between cues jointly determine which memories change. Could repeated updates help explain stable preferences? We compare competing models on the same tasks and check what they predict about later choices.

[**Read the overview and try the simulation →**](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#about-en) · In the simulation, cue A starts at 0.900. With no link to B, seeing B leaves A unchanged. Set the link to 0.20 or 0.95 and A moves to 0.460 or 0.911. The same proposed rule produces all three outcomes.

Different memory structures can make the same predictions. The results do not establish how personality or consciousness arises or show that a person can be reproduced.

[A message can weaken belief while strengthening a trace.](REVERSAL.md#interpretation) In a simulation, a contradictory report lowered belief from 84.5% to 70.2%, yet the old weight rose from 0.800 to 0.826. Compare a directional update, a stale cache and a network that estimates the benefit of writing to memory. A reversal can turn that benefit into a loss.

[What happens to the newer association?](REVERSAL.md#overlap-results) For items cued during sleep, accuracy was 5.29 percentage points higher for earlier associations and 8.28 points lower for later ones than for uncued items. Both differences appeared in 14 people. The weight changes the scoring rule. Personalization showed no clear advantage. Different items were compared, so these results cannot establish that a particular memory was restored or lost.

[Do we need the original sign of old feedback?](REVERSAL.md#switch-results) Across 6,480 late trials from 27 people, selective recall beat a separate sliding window for each option. Keeping only the amount of disputed evidence scored similarly. In neither sample did memory clearly win once the competing models could also switch strategies.

[Seeking information](REVERSAL.md#active-results) In 9,993 decisions by 50 people, conditional retrieval predicted 36 people better than continued isolation. A model that discarded the signs of older conflicting outcomes scored similarly. [Is a memory worth keeping even if it would mislead us today?](REVERSAL.md#reserve)

[Predicting choices and long-term memory](REVERSAL.md#external-results) Across 4,800 choices by 24 people, blocking short-term access alone hurt prediction for all 24. Blocking only the transfer of conflicting records to long-term memory helped 21. The three mechanisms had lower average loss than a sliding window and higher loss than Q-learning. Both differences were uncertain.

[When does deletion help?](REVERSAL.md#results) We developed the models on 24 people and predicted 1,279 choices from 16 different people at their second visit. At fixed settings, keeping conflicting records out of long-term statistics helped. Blocking short-term access alone hurt. The combined model beat basic Q-learning and sliding windows but showed no advantage when both rivals received the same personal calibration.

[When is review worth the cost?](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#value-en) · At a 5% review rate, lifting a veto on agreement gained 5.24 correct answers per 10,000. Training on the newly eligible cases added 5.22. A simple vote margin matched the final network. [Methods and code](PROTOCOL.md#value-net)

[Sequential test on 6,000 human choices](PROTOCOL.md#retrieval-value) · Under equal budgets, the network did not reliably beat random checks, a linear model or a simple uncertainty rule. Only the 128 versus 32 training step comparison had a positive simultaneous lower bound.

[ORCA-inspired review](PROTOCOL.md#orca) · On 10,000 CIFAR-10H images, asking for four additional votes only when the first two disagree costs 2.31 votes per item on average. Expected accuracy is 98.45% versus 98.59% with six votes. This is a replay of human judgments. It does not measure agent latency or training effects.

[Human choices and model comparisons](PROTOCOL.md#hybrid) · The combined model did not reliably beat Q-learning, recent windows and context counts together. In 198 held-out participant records, the window plus context summary had lower mean loss than the full update rule. Analysis and commands are in Chinese.

[Compare held-out choices](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#human-en) · On [6,000 frozen predictions](PROTOCOL.md#c4-test) across 20 people, the combination beat symmetric Q-learning and a sliding window. The difference from asymmetric Q was uncertain. Context counts had slightly lower mean loss.

[Open the interactive experiment](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#lab-en) · [Forgetting and updating](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#gains-en) · [Model](dmpm/routing.py) · [Tests](tests/test_routing.py) · [Full protocol in Chinese](PROTOCOL.md#routing)

**Does a memory change, or does the system change how it uses that memory?** DMPM separates a past event, its persistent influence, and its accessibility at a particular moment. Identical forecasts can arise from different internal histories. The project tests predictions on future observations and keeps synthetic examples separate from data about people.

In this synthetic example, an old report was 80% reliable. If the world stays the same 75% of the time, the report is now 65% reliable. With two independent checks and a fee of 0.01 per check, ignoring it costs 0.176372 on average. Keeping its original weight costs 0.183048. Discounting it to the known reliability costs 0.165472. A stable world reverses the comparison between ignoring and keeping. These are model calculations. They do not establish that forgetting is beneficial in general.

Use Python 3.10+ from the repository root. This example requires only the standard library. Omit `--lang` for JSON. A second check adds no evidence when both the source and its processing outcome are copied.

```sh
python -B -X utf8 -m dmpm.routing --lang en --stay 3/4
python -B -X utf8 -m dmpm.routing --lang en --same-source --coupling 1
python -B -m unittest tests.test_routing tests.test_coordination
```

<a id="quick-zh-hant"></a>

## 繁體中文

**[暫停之後，何時值得恢復？](RENEWAL.md#results)**　固定讀取次數後，三個樣本中學到的暫停時機都沒有勝過均勻隨機選擇。比較同一批機會，才能看出少出錯是否只是少嘗試。

**[舊記憶還能幫忙辨認轉述嗎？](RENEWAL.md#copy-value)**　合成實驗中，舊答案已沒有預測力，仍可用來判斷新訊息是否獨立。估值網路在來源穩定時優於全讀，未勝過十二筆滑動視窗。來源突然變化時，收益轉負。

**[按時點對齊恢復名額](RENEWAL.md#matched)**　在轉移變化組，收縮模型增加了 108 次恢復。保留原來的選擇，再按相同時點隨機補足，平均損失更低。慢節奏組只要去掉特定一人，結論就可能翻轉。

**[每人只能恢復一次，誰該先讀？](RENEWAL.md#paired-time)**　42 人中，兩人各有一次機會。學習等待代價後，23 人比按當次收益排序有所改善，平均損失卻更高，兩種策略都落後於同額抽籤。

**[模型有分歧時，抽籤更好嗎？](RENEWAL.md#agreement-results)**　42 人配對中，三機制模型只在三項判斷同意時決定先後，比始終用總分少損失 12.36，但比隨機保留同樣多次判斷多損失 11.79。

**[停讀後，值得再等嗎？](RENEWAL.md#stopping-results)**　42 人中，連續等待比立即恢復多損失 134.57。最多只等一段少損失 23.75，但只有 16 人改善。

**[減少錯誤暫停能提高淨收益嗎？](RENEWAL.md#pause-results)**　42 人中，錯失代價下降 25.1%，避免的損害也下降 20.2%。比立即恢復平均少損失 23.61，只有 8 人改善。

**[值得再問一次嗎？](RENEWAL.md#review-results)**　42 人中，付費複核 117 次，只改變了 4 個決定。兩次有益，兩次有害。計費後比只問第一票多損失 7.06。

**[獨立研究樣本 · 183 人](RENEWAL.md#nspn-results)**　在連續記錄完整的 183 人中，付費複核只讓 4 人比單用首票好。與情境滑窗的差距主要在複核前就已存在。

**[個人檔案有用，為什麼還會停讀太久？](RENEWAL.md#synthesis)**　183 人中，123 人用本人歷史比隨機換用他人歷史好。另 115 人中，59 人暫停後還有再讀機會，只有 7 人恢復。平均損失仍高於動態全讀。 [查看每次暫停的得失](RENEWAL.md#timing-results)

**[記憶權重該跟著情境變嗎？](GATING.md#stress-results)**　在重用的 42 人樣本中，逐步調權並保護強固定方案，讓 29 人改善。受損最重的 11 人平均仍有損失。兩種方法都持續讀取，慢節奏任務沒有重現明確優勢。 [20 人限幅驗證](ACCESS.md#bounded-external)

**[怎麼分配有限的記憶讀取次數？](ACCESS.md#external-results)**　另一項獨立研究有 20 人，每人 5 輪。只用最近 25 次時，恢復檔案讓 18/20 人比停用獲益。但 80 次中有 79 次選擇保留舊資訊，學到的讀法沒有超過統一保留。

**[個人記憶何時值得恢復](INCREMENTAL.md#dose)**　在同一研究的 87 人中分別預測誤停、漏讀和誤恢復的損失。第三次任務中，里斯本主組的動態策略勝過只讀前 50 次，但交換讀取時刻表後仍保留 74% 的平均優勢。個人與時機匹配的效益尚待驗證。 [相同費用的交換檢驗](INCREMENTAL.md#exchange)

**[連續停讀的代價](INCREMENTAL.md#horizon-results)**　訓練網路估計未來最多 75 次的淨收益。12 組比較中，11 組的平均收益超過只估計接下來 25 次的網路，3 組超過用訓練資料選定的停讀點。校正區間均包含零。

**[個人檔案包含什麼資訊](LAYERS.md#lisbon)**　同一研究的 87 人、13,050 次早期選擇中，固定讀取本人的習慣與經驗在三組都優於使用同組其他人的檔案。自適應策略在里斯本主組勝過動作視窗，尚未全面勝過學習轉移的模型或狀態視窗。紐約組的簡單停讀規則仍有競爭力。 [本人與錯配檔案對照](LAYERS.md#identity)

**[記憶估值網路](REVERSAL.md#block-results)**　在另外 20 人的 3,000 次選擇中，三機制比本次 Q 學習基準損失低，與滑動視窗仍難分勝負。網路從未完全停用檔案。相對全開的微小淨優勢來自假設的讀取費折扣。 [費用怎麼算？](REVERSAL.md#block-cost)

**[何時值得調用個人記憶](REVERSAL.md#screen-results)**　同日的兩步任務中，限制風險並扣除假設費用後，里斯本 40 人有 34 人預測改善，紐約為 27 人中 11 人。另有 42 人遇到環境規律改變，依上一輪成績停用的 6 份檔案中，5 份其實能帶來淨收益。

**[跨週個人化](REVERSAL.md#personal-results)**　一週後沿用個人的行為參數並重設牌面證據。扣除假設費用，24 人中有 21 人的早期預測改善。依本次資料校準後，平均額外收益接近零。Q 學習和滑動視窗也有早期收益。

[另外 16 人](REVERSAL.md#transfer-risk-results)的對照方案能逐次校準，保守混合未證實有淨收益。依剩餘風險調權後平均值轉正，仍待獨立驗證。

**記憶如何改變下一次選擇？** 同一句提醒，可能加深一段經歷的影響，減弱另一段，也可能完全沒有改變。我們想檢驗舊記憶的強度，以及從過去經驗學到的線索關聯，是否共同決定哪段記憶會被更新。 這樣的更新一再發生，能否逐漸形成穩定的偏好？我們用後續行為檢驗預測，讓不同機制在相同任務上競爭。

[**閱讀研究介紹並操作範例 →**](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#about-zh-Hant) · 在模擬中，A 的初始權重為 0.900。B 與 A 沒有關聯時，遇到 B 之後 A 不變。把關聯強度調為 0.20 或 0.95，A 的權重分別變成 0.460 或 0.911。三個結果來自同一條假設規則。

不同的記憶結構可能給出相同預測。目前的證據還不能證明人格或意識由哪種結構產生，也不能據此複製一個人。

[讀到反證後，信念與記憶強度可能反向改變。](REVERSAL.md#interpretation) 模擬中，相信程度從 84.5% 降至 70.2%，舊權重卻從 0.800 升至 0.826。首頁可比較依證據方向更新的結果，以及估值網路在環境反轉時的失誤。

[舊關聯更清楚，新關聯會受損嗎？](REVERSAL.md#overlap-results) 比較睡眠中有聲音提示與沒有提示的材料，先學關聯的正確率高 5.29 個百分點，後學關聯低 8.28 個百分點。14 人同時呈現這兩個方向的差異。 調整權重只改變評分。個人化預測未顯示穩定優勢。差異來自不同材料，無法認定同一條記憶被恢復或破壞。

[舊回饋的方向必須保留嗎？](REVERSAL.md#switch-results) 27 人的 6,480 個後段位置中，依條件恢復比按選項滑動視窗預測得更準。只保留衝突總量也取得了相近的分數。兩批資料中，讓強化學習和滑動視窗也能切換策略後，記憶模型都沒有顯示穩定優勢。

[真人主動查證](REVERSAL.md#active-results) 在 50 人的 9,993 次有效決定中，36 人在按條件恢復時比持續隔離預測得更好。但抹掉舊回饋的正負方向也得到相近成績。 [現在用不上，值得先留著嗎？](REVERSAL.md#reserve)

[選擇預測與長期記憶](REVERSAL.md#external-results) 在另一項研究的 24 人、4,800 次選擇中，只阻止短期讀取，24 人的預測全變差。只阻止衝突記錄轉入長期，21 人改善。三機制的平均損失低於滑動視窗、高於 Q 學習，兩項差異都不確定。

[何時刪除才有益？](REVERSAL.md#results) 我們用 24 人開發模型，再預測另外 16 人第二次到訪時的 1,279 次選擇。參數固定時，阻止衝突紀錄轉入長期統計可改善預測，單獨禁止短期讀取反而有害。組合模型勝過基礎 Q 學習與滑動視窗，但對手也採用相同的個人化校準後，優勢消失。

[再讀四票值得嗎？](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#value-zh-Hant) · 限制 5% 的題目可以複核。解除末兩票相同就不查的限制後，每萬題多答對 5.24 題，加入這類訓練樣本再增加 5.22 題。簡單票差規則與增量網路打平。[方法與程式](PROTOCOL.md#value-net)

[6,000 次真人選擇的時序檢驗](PROTOCOL.md#retrieval-value) · 相同讀取次數下，估值網路未能穩定勝過隨機、線性與簡單不確定性規則。

[ORCA 與協作複核](PROTOCOL.md#orca) · 以 CIFAR-10H 一萬張圖片的真人判斷回放。前兩票不同才讀取另外四票，平均每題 2.31 票，命中率 98.45%。六票全讀為 98.59%。尚未測量實際模型成本。

[真人選擇與模型比較](PROTOCOL.md#hybrid) · 三種機制合用，仍未穩定勝過 Q 學習、滑動視窗及情境計數。三份外部資料共 198 份參與紀錄，滑動視窗加上情境摘要的平均誤差更低。

[比較真人預測](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#human-zh-Hant) · [凍結後的遷移檢驗](PROTOCOL.md#c4-test)涵蓋 20 人的 6,000 次預測。三者合用勝過對稱 Q 與滑動視窗，對非對稱 Q 的優勢仍不確定。情境計數的平均損失略低。

[開啟互動實驗](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#lab-zh-Hant) · [遺忘與動態更新的收益](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#gains-zh-Hant) · [程式](dmpm/routing.py) · [測試](tests/test_routing.py) · [完整研究方案（簡體中文）](PROTOCOL.md#routing)

**記憶改變了，還是使用記憶的方式改變了？** DMPM 將事件、持續影響力及當下能否取用分開。不同的內部機制可以給出相同預測。研究以後續行為檢驗假說，模擬結果和真人觀察分開報告。

在合成範例中，舊紀錄當時有 80% 的正確率。若環境有 75% 的機率延續，舊紀錄對現在的正確率是 65%。最多獨立查核兩次，每次成本為 0.01。照舊相信、暫不讀取、依實際可靠率降權的平均總損失依序為 0.183048、0.176372、0.165472。環境穩定時保留舊紀錄反而更有利。這項比較不能證明永久刪除的效果。

在專案根目錄使用 Python 3.10 以上版本，只需標準函式庫。移除 `--lang` 可取得 JSON。若來源和判讀正誤都完全複製，第二次查核沒有新增資訊。

```sh
python -B -X utf8 -m dmpm.routing --lang zh-Hant --stay 3/4
python -B -X utf8 -m dmpm.routing --lang zh-Hant --same-source --coupling 1
python -B -m unittest tests.test_routing tests.test_coordination
```

<a id="quick-ja"></a>

## 日本語

**[いつ記憶の読み出しを再開するか](RENEWAL.md#results)**　読み出し回数を揃えると、どの標本でも学習した休止の時期は一様ランダムな時期を上回りませんでした。機会を揃えて判断の改善と試行の減少を区別します。

**[古い記憶は同じ情報の繰り返しを見抜くのに役立つか](RENEWAL.md#copy-value)**　合成実験では、予測力を失った答えも新しい報告の独立性を判断する手掛かりになりました。情報源が安定しているとき、価値ネットワークは全件読み出しを上回り、直近12件を使う方法を下回りました。予告のない変化で純利益は負になりました。

**[各時点の再開数を揃える](RENEWAL.md#matched)**　遷移変化群で縮小推定により再開が108回増えました。元の選択を保ち、同じ時点で残りの枠を無作為に埋めた方が平均損失は小さくなりました。低速群では、特定の1人を除くと結果が逆転しました。

**[一人一回なら、誰が先に再開すべきか](RENEWAL.md#paired-time)**　待つことで失う利益を学習すると、当日の利益で順位を決める場合に比べ、42人中23人で改善しました。平均損失は増え、どちらも同じ回数の抽選に及びませんでした。

**[判断が割れたら抽選に戻すべきか](RENEWAL.md#agreement-results)**　42人の比較では、三つの順位が一致した場合だけモデルに任せると、総合点を毎回使う場合より損失が12.36減りました。同じ回数だけ無作為に任せると、さらに11.79減りました。

**[記憶の再利用をもう一区間待つべきか](RENEWAL.md#stopping-results)**　42人では、判断を繰り返して待つと即時再開より損失が134.57増えた。待つのを一区間に限ると平均23.75減ったが、改善したのは16人だった。

**[誤った保留を減らすと純利益は増えるか](RENEWAL.md#pause-results)**　42人では機会損失が25.1%減り、回避できた損害も20.2%減った。即時再開に比べて平均損失は23.61減ったが、改善したのは8人だった。

**[追加の審査に費用を払う価値はあるか](RENEWAL.md#review-results)**　42人で117回の有料再審査を行い、判断が変わったのは4回だった。改善と悪化が各2回で、費用込みの損失は一次判定だけの場合より7.06増えた。

**[別の研究での検証 · 183人](RENEWAL.md#nspn-results)**　連続記録がそろった183人のうち、一次判定だけの場合より有料再審査で改善したのは4人だった。状態別の移動窓との差の大半は再審査の前からあった。

**[役立つ記憶の読み出しをいつ再開するか](RENEWAL.md#synthesis)**　183人中123人で、本人の履歴を使うと他人の履歴を使った場合の平均より予測が改善した。別の115人では、停止後に再開の機会があった59人のうち再開は7人だけだった。重みを調整しながら常に読む方式より平均損失は大きかった。 [停止と再開の内訳を見る](RENEWAL.md#timing-results)

**[記憶の重みはいつ変えるべきか](GATING.md#stress-results)**　既存の42人のうち、強い固定方式と逐次的に混合すると29人が改善しました。下位11人は平均で損失が残りました。どちらも毎回読み出し、低速課題では優位性が明確ではありませんでした。 [20人の配分上限の検証](ACCESS.md#bounded-external)

**[限られた記憶の読み出しをどう配分するか](ACCESS.md#external-results)**　別の研究で20人が5回ずつ参加しました。直近25回の予測では、読み出しを停止したままにするより再開した方が20人中18人で改善しました。ただし80回中79回で古い情報を保持し、一律に保持する方法を上回りませんでした。

**[記憶の利用をいつ再開するか](INCREMENTAL.md#dose)**　同じ研究の87人について停止、読み逃し、再開に伴う損失を分けました。第3回のリスボンでは50回後に停止する方法を上回りましたが、計画を交換しても差の74%が残りました。個人に時期を合わせる効果は未確認です。 [同じ費用での計画交換](INCREMENTAL.md#exchange)

**[停止が続くコスト](INCREMENTAL.md#horizon-results)**　最大75回分の純利益を学習すると、25回分だけを学ぶ場合より12条件中11条件で平均利益が増えました。訓練データで決めた固定停止点を上回ったのは3条件で、補正後の区間はすべてゼロを含みました。

**[本人の記憶を使う意味](LAYERS.md#lisbon)**　同じ研究の87人による初期の13,050回の選択を再分析しました。習慣と経験を常に使う場合、3群とも本人の記録が他者の記録より有効でした。リスボン主群で適応モデルは行動窓を上回りましたが、遷移を学ぶモデルや状態窓に対する全般的な優位性は示せませんでした。 [本人と他者の記録を比較](LAYERS.md#identity)

**[記憶を使う前の価値推定](REVERSAL.md#block-results)**　新たな20人の3,000回の選択では、3つの機構を組み合わせたモデルは今回のQ学習より損失が小さかった。移動窓との差は不確かだった。毎回、一部の履歴は利用した。全件利用に対するわずかな純利得は、部分的な読み出しが安いという仮定に依存した。 [費用の内訳](REVERSAL.md#block-cost)

**[個人の履歴を使う条件](REVERSAL.md#screen-results)**　損失に上限を設け、仮の費用を引いても、リスボンで40人中34人、ニューヨークで27人中11人の予測が改善した。遷移規則が変わる別の42人では、前回の成績を理由に外した6人のうち5人は、履歴を使えば改善していた。

**[翌週に引き継ぐ情報](REVERSAL.md#personal-results)**　行動の係数だけを引き継ぎ、カードの証拠は初期化した。仮の費用を差し引いても、序盤の予測は24人中21人で改善した。今回のデータで調整した後の平均的な上積みはほぼゼロだった。Q学習と移動窓でも序盤に改善した。

[別の16人](REVERSAL.md#transfer-risk-results)では、毎回調整する基準に対して保守的な混合の純利益は確認できなかった。損失の残り枠を使う事後分析では平均が正になったが、別の標本での検証が必要だ。

**記憶は次の選択をどう変えるか** 同じきっかけでも、ある経験の影響は強まり、別の経験の影響は弱まります。変わらないこともあります。元の記憶の強さと、過去に学んだ手がかり同士の関係が、どの記憶を更新するかを決めるという仮説を検証します。 更新の積み重ねから安定した好みが生まれるのでしょうか。同じ課題で複数のモデルを比較し、その後の選択を予測します。

[**研究紹介とシミュレーション →**](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#about-ja) · シミュレーションで A の重みは最初 0.900 です。B と無関係なら B を見ても A は変わりません。関連の強さを 0.20 または 0.95 にすると、同じ更新規則で A の重みはそれぞれ 0.460、0.911 になります。

異なる記憶構造でも同じ予測ができます。この結果から人格や意識を生む構造は特定できず、個人を再現できるとも言えません。

[確信が弱まっても記憶の重みは増えるのか](REVERSAL.md#interpretation)　合成実験では、反対の情報を受けて確信が 84.5% から 70.2% に低下する一方、元の記憶の重みは 0.800 から 0.826 に増えた。証拠の向きを使う更新、古いキャッシュによる誤り、環境の逆転による価値推定の失敗を比較する。

[先に学んだことを思い出すと、後の学習に何が起きる？](REVERSAL.md#overlap-results) 睡眠中に音の手がかりを与えた項目では、与えなかった項目より、先に学んだ連合の正答率が5.29ポイント高く、後から学んだ連合は8.28ポイント低くなりました。両方の差が見られたのは14人です。 重みが変えるのは採点方法です。個人別の選択に明確な優位性はありません。比べた項目が異なるため、特定の記憶が回復したか失われたかは判断できません。

[古いフィードバックの向きは必要か](REVERSAL.md#switch-results) 27人の後半6,480試行では、条件付きの再利用が選択肢別の移動窓より正確でした。矛盾する証拠の総量だけを残しても同程度の成績でした。比較モデルにも戦略の切り替えを許すと、どちらの標本でも記憶モデルの優位性は確認できませんでした。

[情報を調べる選択](REVERSAL.md#active-results) 50人の有効な選択9,993件では、記録を隔離し続けるよりも条件付きで読み出す方が36人で予測が改善しました。ただし、矛盾した過去の結果の正負を捨てたモデルも同程度の成績でした。 [今は使えない記憶を残す価値は？](REVERSAL.md#reserve)

[選択予測と長期記憶](REVERSAL.md#external-results) 別の研究の24人、4,800回の選択で、短期の読み出しだけを止めると全員の予測が悪化しました。矛盾する記録の長期記憶への移行だけを止めると21人で改善しました。3つの機構を組み合わせた平均損失は移動窓より低く、Q学習より高いものの、どちらの差も不確かです。

[削除はどんなときに役立つか](REVERSAL.md#results)　24 人のデータでモデルを開発し、別の 16 人の 2 回目の訪問で得た 1,279 回の選択を予測した。条件を固定すると、矛盾した記録を長期統計に加えない方が予測は改善し、短期の読み出しだけを止めると悪化した。統合モデルは基本的な Q 学習と移動窓を上回ったが、同じ個人別補正を適用した比較モデルに対する優位性は確認できなかった。

[あと4票を読む価値はあるか](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#value-ja) · 再確認率5%では、最後の2票が一致した問題も対象にすると1万問あたり5.24問、その例を学習に加えるとさらに5.22問改善しました。票差だけの規則も最終モデルと同点です。[方法とコード](PROTOCOL.md#value-net)

[実際の選択6,000件を順に評価](PROTOCOL.md#retrieval-value) · 同じ呼び出し回数で、無作為、線形モデル、不確実性の規則に対する優位は確認できませんでした。

[ORCA を参考にした再確認](PROTOCOL.md#orca) · CIFAR-10H の1万枚に対する人の回答を再集計しました。最初の2票が割れたときだけ4票を追加すると平均2.31票で正答率98.45%です。常に6票では98.59%でした。実際のモデルの費用は未測定です。

[実際の選択データとモデル比較](PROTOCOL.md#hybrid) · 三つの仕組みを併用しても、Q 学習、移動窓、文脈別の集計すべてに対する安定した優位性は確認できませんでした。外部データ 198 人分では、移動窓と文脈別集計を組み合わせた方が平均損失は小さくなりました。検証手順は中国語です。

[予測結果を比較する](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#human-ja) · [設定を固定した検証](PROTOCOL.md#c4-test)では、20 人の 6,000 回の選択について、併用モデルは対称 Q 学習と移動窓より良好でした。非対称 Q 学習との差は不確かで、文脈別集計の平均損失はわずかに低くなりました。

[実験を開く](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#lab-ja) · [忘却と更新の効果](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#gains-ja) · [モデル](dmpm/routing.py) · [テスト](tests/test_routing.py) · [研究計画の全文（中国語）](PROTOCOL.md#routing)

**記憶が変わったのか、記憶の使い方が変わったのか。** DMPM は過去の出来事、持続的な影響、その時点での取り出しやすさを区別します。異なる仕組みでも同じ予測が得られます。将来の行動で仮説を検証し、シミュレーションと人の観測結果を分けて報告します。

合成例では、当時の正答率が80%だった記録は、状態の継続率が75%の場合、現在の状態を65%の確率で当てます。独立した確認は最大2回、1回の費用は0.01です。元の重みを保つと総損失は0.183048、一時的に無視すると0.176372、既知の信頼度で補正すると0.165472です。環境が安定すると、無視するより保持する方が有利になります。記憶の消去の効果は検証していません。

リポジトリ直下で Python 3.10 以降を使います。標準ライブラリだけで動作し、`--lang` を省くと JSON を出力します。情報源と処理の正誤をともに複製した場合、2回目の確認で情報は増えません。

```sh
python -B -X utf8 -m dmpm.routing --lang ja --stay 3/4
python -B -X utf8 -m dmpm.routing --lang ja --same-source --coupling 1
python -B -m unittest tests.test_routing tests.test_coordination
```

<a id="quick-es"></a>

## Español

**[¿Cuándo conviene volver a leer?](RENEWAL.md#results)**　Con igual número de lecturas, el momento aprendido para pausar no superó al azar uniforme en ninguna muestra. Igualar oportunidades ayuda a distinguir mejores decisiones de menos intentos.

**[¿Ayuda un recuerdo obsoleto a detectar una repetición?](RENEWAL.md#copy-value)** En una simulación, una respuesta antigua sin valor predictivo ayudó a evaluar la independencia de un informe nuevo. Con fuentes estables, la red de valor superó a la lectura completa, pero quedó por debajo de la ventana de 12 observaciones. Un cambio imprevisto produjo una pérdida neta.

**[Igualar las reanudaciones en cada momento](RENEWAL.md#matched)**　En el grupo con transiciones cambiantes, la contracción añadió 108 reanudaciones. Conservar la selección inicial y cubrir esas plazas al azar en los mismos momentos redujo aún más la pérdida. En el grupo lento, excluir a una sola persona podía invertir el resultado.

**[Una reanudación por persona. ¿A quién le toca primero?](RENEWAL.md#paired-time)**　Aprender el coste de esperar mejoró la predicción en 23 de 42 personas frente a ordenar por el beneficio inmediato. La pérdida media aumentó. Ambas reglas perdieron frente al sorteo con el mismo cupo.

**[¿Conviene sortear cuando hay desacuerdo?](RENEWAL.md#agreement-results)**　En 42 personas, usar el modelo solo cuando coincidían los tres criterios redujo la pérdida en 12,36 frente a usar siempre la puntuación total. Conservar al azar el mismo número de decisiones la redujo otros 11,79.

**[¿Conviene esperar otro bloque para recuperar la memoria?](RENEWAL.md#stopping-results)**　En 42 personas, aplazar la recuperación varias veces aumentó la pérdida en 134,57. Esperar como máximo un bloque la redujo en 23,75 de media, pero solo 16 personas mejoraron.

**[¿Basta con evitar las pausas perjudiciales?](RENEWAL.md#pause-results)**　En 42 personas, el valor perdido bajó un 25,1 % y el daño evitado un 20,2 %. La pérdida media bajó 23,61 frente a la recuperación inmediata. Solo 8 personas mejoraron.

**[¿Compensa pedir una segunda opinión?](RENEWAL.md#review-results)**　Entre 42 personas, 117 revisiones pagadas cambiaron cuatro decisiones. Dos ayudaron y dos perjudicaron. Con los costes, la pérdida superó en 7,06 la de la primera opinión sola.

**[Estudio independiente · 183 participantes](RENEWAL.md#nspn-results)**　De las 183 personas con secuencias completas, solo 4 mejoraron con la revisión de pago frente a la primera opinión sola. Casi toda la diferencia con la ventana por estado ya existía antes de la revisión.

**[¿Cuándo conviene volver a consultar el historial?](RENEWAL.md#synthesis)**　En 123 de 183 participantes, el historial propio superó la media de los historiales ajenos. En otro grupo de 115, se reanudó la lectura en solo 7 de los 59 casos en que aún era posible. La pérdida media superó la de la lectura continua con pesos adaptativos. [Ver los costes de las pausas](RENEWAL.md#timing-results)

**[¿Cuándo conviene ajustar el peso de la memoria?](GATING.md#stress-results)**　Al combinar la red con un predictor fijo sólido, mejoraron 29 de 42 participantes ya estudiados. Los 11 con peor resultado aún perdieron en promedio. Ambos métodos siguieron leyendo. La ventaja fue incierta en la tarea lenta. [Límites de asignación en 20 personas](ACCESS.md#bounded-external)

**[¿Cómo repartir un presupuesto fijo de memoria?](ACCESS.md#external-results)**　Otro estudio siguió a 20 personas durante cinco sesiones. Con las últimas 25 elecciones, reactivar el perfil mejoró la predicción en 18 de 20 personas frente a mantenerlo inactivo. La regla conservó la información en 79 de 80 casos y no superó la retención uniforme.

**[¿Cuándo conviene volver a consultar un recuerdo?](INCREMENTAL.md#dose)**　En 87 personas del mismo estudio separamos el coste de detenerse, mantener la pausa y reanudar. En la tercera sesión de Lisboa, la estrategia adaptativa superó al corte tras 50 decisiones. Al intercambiar los horarios quedó un 74% de la ventaja. El valor de personalizar el momento sigue sin confirmarse. [Intercambio con igual coste](INCREMENTAL.md#exchange)

**[Coste de una pausa prolongada](INCREMENTAL.md#horizon-results)**　Al entrenar con hasta 75 decisiones, la ganancia media superó a la del objetivo de 25 en 11 de 12 comparaciones. Superó el punto de corte fijo elegido en el entrenamiento en 3. Todos los intervalos ajustados incluyeron el cero.

**[¿Importa de quién es la memoria?](LAYERS.md#lisbon)**　Reanalizamos 13.050 elecciones tempranas de 87 personas del mismo estudio. Al consultar siempre hábitos y experiencias, usar el historial correcto ayudó en los tres grupos. El modelo adaptativo superó la ventana por acción en el grupo principal de Lisboa. No hubo una ventaja general frente a las transiciones aprendidas ni la ventana por estado. [Prueba de intercambio de historiales](LAYERS.md#identity)

**[Valorar la memoria antes de usarla](REVERSAL.md#block-results)**　En 3.000 decisiones de 20 personas nuevas, el modelo de tres mecanismos superó a esta versión de aprendizaje Q. La ventaja frente a una ventana móvil fue incierta. Siempre usó parte del historial. La leve ventaja neta frente a leerlo todo dependió del menor coste supuesto de la lectura parcial. [Ver los costes](REVERSAL.md#block-cost)

**[Cuándo usar el historial personal](REVERSAL.md#screen-results)** · Con un límite de pérdida y un coste supuesto, las predicciones mejoraron para 34 de 40 personas en Lisboa y 11 de 27 en Nueva York. En otro grupo de 42 personas con transiciones cambiantes se descartaron seis perfiles por su resultado anterior. Cinco habrían aportado un beneficio neto.

**[Qué conservar para la visita siguiente](REVERSAL.md#personal-results)** · Al conservar los coeficientes personales y reiniciar la evidencia sobre las cartas, la predicción inicial mejoró en 21 de 24 participantes tras descontar un coste hipotético. La ventaja media fue casi nula tras la calibración con la visita actual. El aprendizaje Q y la ventana deslizante también mejoraron al principio.

[En otras 16 personas](REVERSAL.md#transfer-risk-results), la mezcla conservadora no demostró un beneficio neto frente a un modelo que se ajustaba en cada ensayo. La media fue positiva con un límite de pérdidas exploratorio que aún requiere validación.

**¿Cómo influye la memoria en la próxima decisión?** Un recordatorio puede reforzar la influencia de una experiencia, debilitar la de otra o dejar ambas intactas. Estudiamos si la intensidad de cada recuerdo y las asociaciones aprendidas entre pistas determinan qué recuerdos se actualizan. ¿Pueden estas actualizaciones repetidas explicar preferencias estables? Comparamos varios modelos en las mismas tareas y evaluamos sus predicciones sobre decisiones posteriores.

[**Leer la presentación y probar la simulación →**](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#about-es) · El peso inicial de A en la simulación es 0,900. Si no hay vínculo con B, ver B deja intacto el peso de A. Con vínculos de 0,20 y 0,95 cambia a 0,460 y 0,911 respectivamente. La misma regla hipotética produce los tres resultados.

Distintas estructuras de memoria pueden producir las mismas predicciones. Estos resultados no explican aún el origen de la personalidad ni de la conciencia, ni demuestran que sea posible reproducir a una persona.

[Menos confianza y más peso para un recuerdo.](REVERSAL.md#interpretation) En una simulación, un mensaje contrario redujo la confianza del 84,5 % al 70,2 %, mientras el peso anterior subió de 0,800 a 0,826. Comparamos una actualización que considera el sentido de la evidencia, errores de caché y fallos de la red de valor al invertirse el entorno.

[¿Qué ocurre con lo aprendido después?](REVERSAL.md#overlap-results) En los ítems con señales sonoras durante el sueño, el acierto superó al de los ítems sin señal en 5,29 puntos porcentuales para las primeras asociaciones y fue 8,28 puntos menor para las posteriores. Ambas diferencias aparecieron en 14 personas. El peso solo cambia la puntuación. La selección individual no mostró una ventaja clara. Se compararon ítems distintos y no se puede afirmar que un recuerdo concreto se recuperara o se perdiera.

[¿Hace falta recordar el signo de la señal original?](REVERSAL.md#switch-results) En 6.480 ensayos finales de 27 personas, la recuperación selectiva superó a una ventana móvil por opción. Conservar solo la cantidad de evidencia en conflicto dio resultados similares. Al permitir que los otros modelos también cambiaran de estrategia, la ventaja dejó de ser clara en ambas muestras.

[Búsqueda de información](REVERSAL.md#active-results) En 9.993 decisiones de 50 personas, la recuperación condicional mejoró la predicción para 36 frente al aislamiento continuo. Un modelo que descartó el signo de los resultados anteriores en conflicto obtuvo una puntuación similar. [¿Vale la pena guardar un recuerdo que hoy nos confunde?](REVERSAL.md#reserve)

[Predicción de decisiones y memoria a largo plazo](REVERSAL.md#external-results) En 4.800 decisiones de 24 personas, bloquear solo el acceso a corto plazo empeoró la predicción para las 24. Evitar solo el paso de información contradictoria a la memoria a largo plazo la mejoró para 21. Los tres mecanismos tuvieron menos pérdida media que la ventana móvil y más que el aprendizaje Q. Ambas diferencias son inciertas.

[¿Cuándo ayuda borrar un recuerdo?](REVERSAL.md#results) Desarrollamos los modelos con 24 personas y predijimos 1.279 elecciones de otras 16 en su segunda visita. Con parámetros fijos, excluir los registros contradictorios de las estadísticas a largo plazo mejoró la predicción. Bloquear solo el acceso inmediato la empeoró. El modelo combinado superó al aprendizaje Q básico y a la ventana móvil, pero perdió su ventaja al calibrar también los dos modelos por persona.

[¿Compensa revisar cuatro votos más?](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#value-es) · Al revisar el 5%, eliminar el veto por coincidencia de los dos últimos votos sumó 5,24 aciertos por 10.000. Incluir esos casos en el entrenamiento añadió 5,22. El margen de votos igualó a la red final. [Método y código](PROTOCOL.md#value-net)

[Prueba temporal con 6.000 decisiones humanas](PROTOCOL.md#retrieval-value) · Con el mismo presupuesto, la red no superó de forma concluyente a la selección aleatoria, el modelo lineal ni la regla de incertidumbre.

[Revisión inspirada en ORCA](PROTOCOL.md#orca) · En 10.000 imágenes de CIFAR-10H, consultar cuatro votos adicionales solo si discrepan los dos primeros requiere 2,31 votos de media. El acierto esperado es del 98,45 % frente al 98,59 % con seis votos. Son juicios humanos y no miden el coste de los agentes.

[Elecciones humanas y comparación de modelos](PROTOCOL.md#hybrid) · La combinación no superó de manera consistente al aprendizaje Q, las ventanas móviles y los recuentos por contexto. En los 198 registros de participantes externos, la ventana con el resumen contextual tuvo menor pérdida media. El protocolo se explica en chino.

[Comparar predicciones](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#human-es) · En la [prueba con parámetros fijados](PROTOCOL.md#c4-test) de 6.000 elecciones de 20 personas, la combinación superó al aprendizaje Q simétrico y a la ventana móvil. La diferencia frente al Q asimétrico fue incierta. El recuento por contexto tuvo una pérdida media algo menor.

[Abrir el experimento](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#lab-es) · [Beneficios y costes del olvido](https://zjj2043124381-ai.github.io/Dynamic-Memory-Personality-Model/#gains-es) · [Modelo](dmpm/routing.py) · [Pruebas](tests/test_routing.py) · [Protocolo completo en chino](PROTOCOL.md#routing)

**¿Cambia el recuerdo o cambia la forma de usarlo?** DMPM distingue el acontecimiento, su influencia persistente y la facilidad de recuperarlo en un momento concreto. Mecanismos distintos pueden dar el mismo pronóstico. El proyecto contrasta las predicciones con observaciones posteriores y distingue las simulaciones de los datos de personas.

En el ejemplo sintético, un informe acertaba el 80 % de las veces. Si el estado se mantiene con probabilidad del 75 %, su fiabilidad actual es del 65 %. Con un máximo de dos consultas independientes a 0,01 por consulta, conservar el peso original da una pérdida total de 0,183048. Ignorarlo temporalmente da 0,176372 y ajustarlo a su fiabilidad conocida da 0,165472. Si el entorno permanece estable, conservarlo supera a ignorarlo. La simulación no mide el efecto de borrar recuerdos.

Ejecuta los comandos desde la raíz del repositorio con Python 3.10 o posterior. Basta la biblioteca estándar. Omite `--lang` para obtener JSON. Repetir tanto la fuente como el acierto o fallo de su lectura no aporta información.

```sh
python -B -X utf8 -m dmpm.routing --lang es --stay 3/4
python -B -X utf8 -m dmpm.routing --lang es --same-source --coupling 1
python -B -m unittest tests.test_routing tests.test_coordination
```

## 许可与数据

[CIFAR-10H](https://github.com/jcpeterson/cifar-10h) 由 Peterson 等发布，数据遵循 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。本仓库仅提供复算程序和研究汇总，不分发图像或标注记录。

项目原创代码按 [MIT](LICENSE) 开放。各数据集适用原许可。详见[数据出处与使用范围](PROTOCOL.md#sources)。仓库不提供个人记录、私密对话或账号日志。


## 最新完工批次深度分析

- [十二组全文分析与实验合同](DEEP_ANALYSIS_2026-12-31.md)


## 完工研究索引

- [按组整理的完成内容、证据等级和缺口](COMPLETION_INDEX.md)


## 证据边界

本仓库是动态记忆与预设选择行为的研究原型。示例和离线结果主要使用虚构或合成历史，用于检验已知生成机制，不构成人格、身份、意识或真人记忆机制的证据。仓库不包含真人私聊、个人身份信息或凭据。


## 下一轮实验合同

- [严格消融、估值网络、强基线和多智能体验收合同](EXPERIMENT_CONTRACT.md)


协议回归测试可运行：

```sh
python -B -m unittest tests.test_lineage_contract tests.test_experiment_contract
```
