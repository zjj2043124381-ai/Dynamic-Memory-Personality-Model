# R31 文献核验 1：严格总成本与在线测试时适应

- **范围**：严格成本、测试时适应、读取机会与恢复触发。
- **对应实验**：R31 `exp01` 为 32 个合成个体、每人 96 个事件，比较 `full_read/no_read/random_read/reward_q/change_point_q/action_window/context_window/dynamic_gate`。代码把读取、写入、队列等待、CPU/内存近似和恢复步骤写入账本，但硬件时间与外部被试尚未测量。
- **证据状态**：方法依据；不据此宣称 DMPM 成功。

## 原始研究

|研究与 URL|样本/指标|可迁移的方法|适用边界|
|---|---|---|---|
|Alfarra et al., *Evaluation of Test-Time Adaptation Under Computational Time Constraints*, ICML 2024，[PMLR 235:976–991](https://proceedings.mlr.press/v235/alfarra24a.html)|在线恒速数据流，多数据集和多种 shift 场景；报告准确率/错误率与适应速度。协议按固定时间让慢方法获得更少样本。|把 `B_total` 定义为 wall-clock 或 CPU 时间，并把读取、估值、写回和恢复都占用同一个预算。报告单位事件吞吐与净损失，不按“每次调用一次”假定等价成本。|原文主要是视觉 TTA，没有外部记忆字节、持久化或逐人公平约束。DMPM 仍需独立 byte/IO 账本和人员分层。|
|Wang et al., *Tent: Fully Test-Time Adaptation by Entropy Minimization*, ICLR 2021，[OpenReview](https://openreview.net/pdf?id=uXl3bZLkr3c)|ImageNet-C、CIFAR-10/100-C、SVHN→MNIST/MNIST-M/USPS、GTA→Cityscapes、VisDA-C；报告错误率/准确率，按 batch 更新 BN affine 参数。|将“在线更新”拆成适应计算、状态写入和预测收益三项。`dynamic_gate` 与 `reward_q` 的更新次数必须计入预算，且保留 no-read 基线。|熵最小化依赖可用的概率输出，可能把错误预测变得更自信。它不提供记忆删除或恢复保证。|
|Niu et al., *Efficient Test-Time Model Adaptation without Forgetting*, ICML 2022，[arXiv](https://arxiv.org/abs/2204.02610)|CIFAR-10/100-C、ImageNet-C 等 corruption/域偏移评测；以准确率、错误率和更新效率比较主动样本筛选。|把“只有可靠且非冗余样本才更新”映射为读取估值器的候选过滤。记录被过滤样本数、反向更新数、延迟和性能，防止少更新被误读为同预算优越。|样本选择阈值依赖模型和 shift，跨个体/跨时间稳定性未保证。|
|Niu et al., *Towards Stable Test-Time Adaptation in Dynamic Wild World*, ICLR 2023，[OpenReview](https://openreview.net/pdf?id=g2YraF75Tj)|ImageNet-C 及混合 shift、小 batch、在线不平衡标签流；报告准确率和模型崩溃情况。SAR 过滤大梯度样本并在熵移动平均触发时恢复初始权重。|为 `change_point_q/dynamic_gate` 定义恢复探针、恢复字节、恢复延迟和恢复后 retain 损失。恢复动作不能免费，恢复前后都需记账。|恢复到初始模型会丢失有用的已学知识。论文没有持久记忆 lineage 或删除后残留测试。|
|Zhao et al., *On Pitfalls of Test-Time Adaptation*, ICML 2023，[PMLR 202:42058–42080](https://proceedings.mlr.press/v202/zhao23d.html)|TTAB 含 9 个 TTA 算法、多种 shift 与两类评估协议；报告准确率、模型质量依赖和超参敏感性。|预注册超参数，按 person/time block 切分校准与测试，保留 mixed-shift、small-batch、低质量初始模型反例。|TTAB 的结论针对视觉模型，不能外推到 DMPM 的人格记忆或长期删除。|
|Yuan et al., *Robust Test-Time Adaptation in Dynamic Scenarios*, 2023，[arXiv](https://arxiv.org/abs/2303.13899)|连续动态流（含 CIFAR-10-C 等）与相关样本；报告平均错误率和长期流稳定性。RoTTA 使用时间感知 memory bank 与 robust BN。|把 memory bank 的候选、淘汰、重加权和缓存命中都计入检索成本，另测 shift 反转后的恢复机会。|memory bank 是模型内部缓存，不等于外部持久记忆。论文不验证逐人最差损失或物理擦除。|

## R31 到 DMPM 的最小方法协议

1. `B_total`、事件顺序、seed、硬件和容错规则在运行前冻结。R31 当前 `PERSON_BUDGET=6.0` 只能作为合成阈值，不能当作真实秒数。
2. 账本至少保留 `wall_ms/cpu_ms/read_items/payload_bytes/write_bytes/serialization_bytes/queue_wait/recovery_steps/recovery_bytes/prediction_loss`。将 raw cost 与 charged/padded cost 分开，不能用 padding 证明真实硬件公平。
3. 对所有策略报告平均损失、最差个体、p95 延迟、p95 payload、预算超支数、读取次数与恢复次数。恒速流原则要求慢策略不能获得更多测试事件。
4. 外部验证应按人留出，并在习惯反转、环境反转、短暂噪声和稳定环境分层。恢复触发应有 false alarm、miss、detection delay，不能只报平均损失。

## 边界与结论

这些研究支持“把适应速度、样本机会、更新和恢复纳入同一成本合同”的方法依据。它们没有证明 R31 的合成账本代表真实硬件，也没有证明 DMPM 胜过全读、Q 学习或窗口基线。R31 仍应保持 `PARTIAL/BLOCKED`，直到真实端到端计时、外部个体留出和持久化擦除证据补齐。

