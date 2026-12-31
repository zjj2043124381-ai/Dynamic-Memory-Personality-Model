# Round 24 literature bundle


## lit01.md

# R24 lit01 — Memory bounds for unlearning
Source: https://proceedings.mlr.press/v291/cherapanamjeri25b.html

This COLT 2025 work studies storage needed for strong deletion guarantees. It gives a lower-bound construction where an unlearning algorithm may need linear storage in the original sample size to later behave as if deleted data were never observed, even for a class with constant VC and Littlestone dimensions.

R24 mapping: a reversible dynamic-memory model must publish the storage needed for rollback, provenance, and derived summaries. If the experiment keeps only a compressed weight, it must label exact unlearning BLOCKED. Compare full event ledger, checkpoint, and compressed state under equal storage. Limitation: theoretical deletion guarantees are not a direct algorithm for personality simulation. Status PARTIAL/BLOCKED.


## lit02.md

# R24 Literature 02 — A-MEM与记忆网络演化

状态：`PARTIAL`; release gate：`BLOCKED`。

- [A-MEM](https://arxiv.org/abs/2502.12110) and its NeurIPS 2025 page describe an agentic memory system that dynamically links notes and updates attributes of existing memories when new memories arrive. The evaluation uses six foundation models and six metrics on long-term conversational data.
- [Mem0](https://arxiv.org/abs/2504.19413) dynamically extracts, consolidates and retrieves salient information and compares six baseline categories on LOCOMO, including full context, RAG variants and memory platforms.

DMPM映射：记忆演化不是遗忘本身。把“新信息改写旧记忆”与“旧记忆降低权重”分开消融，保存原始节点、派生摘要和图连接版本。反转后检测是否是链接更新导致的恢复，还是检索门改变。Mem0/A-MEM 的公开结果依赖特定模型和评估器，不能宣称三机制优于强基线。


## lit03.md

# R24 文献 3/5：checkpoint 顺序检验与错误率

状态：`PARTIAL`，发布门：`BLOCKED`。

Titsias、Sygnowski 与 Chen 的[Sequential Changepoint Detection in Neural Networks with Checkpoints](https://arxiv.org/abs/2010.03053) 用旧参数 checkpoint 在未来数据上打分，通过广义似然比顺序检验检测变化，并讨论 Type-I 错误控制。

R24 把 checkpoint 预测分数作为动态记忆门的独立证据通道。必须保存 checkpoint 时点、分数序列、窗口、显著性界和停止规则。若估值网络用同一测试损失改变 checkpoint 或阈值，会产生自证循环，应标记 `BLOCKED`。稳定条件下的假阳性率要和反转条件下的检测延迟同时报告。


## lit04.md

# R24 literature 4/5 — Bayesian active learning and model uncertainty

## Sources

- Houlsby, Huszar, Ghahramani, and Lengyel, *Bayesian Active Learning for Classification and Preference Learning* (2011): https://mlg.eng.cam.ac.uk/pub/pdf/HouHusGha11a.pdf . Predictive entropy is used to express information gain for Gaussian-process classification and preference learning.
- MacKay, *Information-based objective functions for active data selection* (Neural Computation 1992): https://authors.library.caltech.edu/records/efefp-2j353 . It compares information objectives and explicitly identifies a correct-hypothesis-space assumption as a major weakness.

## Relevance

A memory item can be useful because it distinguishes competing models, even if its direct action prediction is obsolete. Add a `model_discrimination_value` head separate from `action_value`. This supports the project’s observation that old memories may retain source-comparison value after losing prediction weight.

## R24 protocol

Construct an omitted-model test in which entropy gain, model-discrimination gain and decision gain disagree. Freeze the candidate set before selecting intervals. Measure whether a read improves future model recovery without improving immediate action loss, and record both outcomes. Equalize all read and storage costs.

## Limits

Active-learning criteria inherit model and prior assumptions. High information gain can increase trust in a misspecified model. Status `PARTIAL/BLOCKED`.


## lit05.md

# R24 literature 05 — hierarchical reliability and individual parameters

Status: **PARTIAL/BLOCKED**.

Katahira, Oba and Toyama (2024), *Does the reliability of computational models truly improve with hierarchical modeling?*, Psychonomic Bulletin & Review, DOI <https://doi.org/10.3758/s13423-024-02490-8>, open version <https://pmc.ncbi.nlm.nih.gov/articles/PMC11680638/>. Theory and simulations show that hierarchical priors do not automatically make individual reinforcement-learning parameters reliable. Trial count, heterogeneity, intersession variability and pooling choices matter.

DMPM must fit no-pooling, partial-pooling and complete-pooling variants and run parameter recovery under each. Compare shrinkage gain against individual harm and coverage. A hierarchical value head that improves mean loss but destroys person-level calibration should not pass. The source models RL, so mapping to dynamic memory is methodological rather than direct evidence.
