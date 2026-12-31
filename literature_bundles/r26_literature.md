# Round 26 literature bundle


## lit01.md

# R26 lit01 — Replay as a basis for BPTT in the brain
Source: https://pubmed.ncbi.nlm.nih.gov/39787418/

This neuroscience modeling paper proposes a reversible recurrent architecture using forward and backward offline replay between a rapid cache and a consolidator. It reports better sequence learning than random-feedback local online learning and reservoir baselines in simulation.

R26 mapping: add replay/consolidation as a structural baseline. A memory can be rapidly written to an episodic cache, then selectively consolidated into a slow profile after delayed feedback. Test whether delayed consolidation reduces context-reversal damage while preserving new learning. Limitation: simulation is not a biological validation or a personality theory. Status PARTIAL/BLOCKED.


## lit02.md

# R26 Literature 02 — 事件记忆与空间时间关系

状态：`PARTIAL`; release gate：`BLOCKED`。

- [Episodic Memories Benchmark](https://arxiv.org/abs/2501.13121) uses structured event representations with time, space and entities and finds advanced LLMs struggle with multiple related events.
- [MemoryAgentBench](https://arxiv.org/abs/2507.05257) evaluates incremental retrieval, test-time learning, long-range understanding and selective forgetting in multi-turn settings.

DMPM映射：R26 将情境反转改造成同实体、同地点、不同时间的事件冲突。读取估值应区分“同一事件重复叙述”和“新事件反转”，信任估值应利用时间顺序和来源，而不是语义相似度。以事件级未来账本评估恢复延迟、误恢复和跨事件污染。两个基准都不是人格干预，不能支持意识结论。


## lit03.md

# R26 文献 3/5：BOCPD-UCRL2 的可检测性边界

状态：`PARTIAL`，发布门：`BLOCKED`。

[Restarted BOCPD-UCRL2](https://arxiv.org/abs/2304.00232) 研究分段平稳 MDP，显式把 false-alarm rate 和 detection delay 纳入保证，并依赖变点前后 KL 间隔。

R26 应报告不同 KL 间隔、变点间隔和奖励噪声下的结果。小间隔时，策略应承认不可识别，而不是把随机波动解释为情境反转。每个 detector 维护独立 per-arm 或 per-context 后验，防止把不同动作的奖励混在一起。其 MDP 理论不支持人格或持久特质外推，继续保持 `PARTIAL/BLOCKED`。


## lit04.md

# R26 literature 4/5 — doubly robust off-policy evaluation

## Sources

- Kallus and Uehara, *Double Reinforcement Learning for Efficient and Robust Off-Policy Evaluation* (ICML 2020): https://proceedings.mlr.press/v119/kallus20b.html . Cross-fitted q-functions and marginalized density ratios yield a doubly robust estimator and efficiency results for Markov decision processes.
- Kallus and Uehara, *Doubly Robust Off-Policy Value and Gradient Estimation for Deterministic Policies* (2020): https://arxiv.org/abs/2006.03900 . The paper addresses continuous actions where standard importance ratios can fail and proposes kernelized alternatives.

## Relevance

If a memory gate is trained from logs, naive replay can compare policies using only trajectories that the logging policy happened to explore. A doubly robust estimator can diagnose this problem, but only after recording behavior propensities and state/action support.

## R26 protocol

Add behavior-policy propensities to every ledger row. Evaluate candidate read/restore policies with direct, importance-weighted and doubly robust estimators. Check overlap and effective sample size before reporting a policy ranking. Then validate the ranking on a fresh randomized synthetic ledger.

## Limits

DR estimators do not rescue unmeasured confounding or absent action support. Existing human text data do not log counterfactual memory interventions. Status `PARTIAL/BLOCKED`.


## lit05.md

# R26 literature 05 — replication of state–trait interactions

Status: **PARTIAL/BLOCKED**.

A three-sample intensive longitudinal study (<https://pubmed.ncbi.nlm.nih.gov/39570691/>) tested state–trait and state–situation fit with N=194/4,244 observations, N=254/7,667, and N=374/16,418. Complex fit interactions were not consistently reproduced and several apparent effects were spurious.

This is a direct warning for a dynamic personality-memory model. Define a trait endpoint, a state endpoint and an event-level prediction endpoint before fitting. Require replication across samples and report interactions with simultaneous correction. A single setting where historical memory helps is not evidence that memory caused a stable trait. The studies use affective state questionnaires, so the dialogue/personality mapping remains BLOCKED.
