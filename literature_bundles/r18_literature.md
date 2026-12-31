# Round 18 literature bundle


## lit01.md

# R18 lit01 — MemBench
Source: https://arxiv.org/abs/2506.21605

MemBench proposes a broad benchmark for LLM-agent memory, evaluating effectiveness, efficiency, and capacity rather than retrieval accuracy alone. Its value for DMPM is the separation of whether a memory is stored, retrieved, used, and whether it changes the answer. R18 should add the same separation to the context-reversal ledger: storage state, retrieval event, trust weight, action change, and byte/latency cost.

Limitation: a benchmark of agent memory does not establish persistent personality or human-like memory weights. The DMPM experiment must keep person-level counterfactuals and strict future isolation. Status: PARTIAL/BLOCKED.


## lit02.md

# R18 Literature 02 — 增量多轮记忆评估

状态：`PARTIAL`; release gate：`BLOCKED`。

- [MemoryAgentBench](https://arxiv.org/abs/2507.05257) defines four competencies: accurate retrieval, test-time learning, long-range understanding and selective forgetting. It reformats data into incremental multi-turn interactions and reports that current memory agents do not master all four simultaneously.
- [Episodic Memories Generation and Evaluation](https://arxiv.org/abs/2501.13121) represents events with time, space, entities and descriptions. It tests GPT-4/Claude/Llama 3.1/o1-mini and finds failures with multiple related events and spatio-temporal relations even at 10k–100k-token contexts.
- [Benchmarking Continual Agent Memory](https://openreview.net/attachment?id=MSXbrNExax&name=pdf) jointly evaluates system and personal memory across six datasets and proposes multiple specialized stores with a trigger model. OpenReview access was blocked in this run, so details beyond the indexed abstract are unverified.

DMPM映射：R18 的三头估值必须把选择性遗忘作为独立输出，不能用一次召回准确率代替。每个事件固定时间线和实体关系，分别测首次正确读取、重复读取、关联事件误激活和恢复延迟。将测试时学习预算与检索预算分开。失败标准是任何一项能力改善而另两项明显恶化就判定 PARTIAL。上述来源主要是合成或公开基准，不能支持人格机制结论。


## lit03.md

# R18 文献 3/5：情境有效性与非平稳 ICRL

状态：`PARTIAL`，发布门：`BLOCKED`。

[In-Context Reinforcement Learning under Non-Stationarity](https://arxiv.org/abs/2607.11906) 将部署问题拆成策略、上下文管理器和变化环境，区分奖励、动力学、接口变化、周期恢复与上下文污染。其建议用 recovery curves、resource accounting、paired stale/missing evidence interventions。

本轮把情境反转实验重新定义为证据有效性实验。每个个体要有稳定、反转、渐变、回归旧情境四段，记录旧证据的有效期、错误使用率和恢复后的首个正确决策延迟。应把 same-budget random read、no-read、full-read、动态门和历史污染对照成对运行。综述提出的 20-seed 示例不能证明人格机制，R18 仍不能越过 `PARTIAL/BLOCKED`。

[Designing Optimal Behavioral Experiments Using Machine Learning](https://arxiv.org/abs/2305.07721) 强调先冻结可区分模型的设计再观察结果。R18 应预注册反转时间比例和功效，不得按结果选择间隔。


## lit04.md

# R18 literature 4/5 — measurement value and model misspecification

## Sources

- Lindley, *On a Measure of the Information Provided by an Experiment* (1956), bibliographic record: https://www.jstor.org/stable/i312788 . The expected information of an experiment is a posterior-versus-prior quantity. It is a design criterion, not a guarantee that the information improves a decision.
- MacKay, *Information-based objective functions for active data selection* (Neural Computation, 1992): https://doi.org/10.1162/neco.1992.4.4.590 . It compares expected informativeness criteria and explicitly warns that each criterion assumes the hypothesis space is correct.

## Relevance to dynamic memory

Use two labels instead of a single entropy gain. `info_gain` measures posterior uncertainty reduction. `decision_gain` measures paired loss reduction after the memory is read. A stale memory can have high information gain about a wrong model and negative decision gain. The read head should optimize estimated decision gain minus measured payload cost, while retaining info gain as a diagnostic baseline.

## R18 protocol

Freeze the candidate model set and a separate design set. Select read intervals on the design set, then evaluate the frozen grid on new people/seeds containing stable, reversal and transient-noise regimes. Add an omitted-mechanism negative control. Report model-selection error, indistinguishable intervals, paired per-person decision gain, and worst-person loss. The misspecified-hypothesis warning keeps the mechanism claim `BLOCKED` until an omitted model is tested.

## Limits

These papers do not model a memory item becoming false, being written back, or affecting later learning. Synthetic results can demonstrate accounting only. Mark this round `PARTIAL/BLOCKED`.


## lit05.md

# R18 literature 05 — sample-size and recovery power

Status: **PARTIAL/BLOCKED**.

**COMPASS** (Behavior Research Methods 2024, DOI <https://doi.org/10.3758/s13428-023-02165-7>, record <https://biblio.ugent.be/publication/01H6B0N2MJYPGXV9D7GJ68PKV4>) uses simulation-based goodness-of-recovery to determine how many participants and trials are needed for useful parameter estimates in a Rescorla–Wagner model. The relevant output is a true-versus-estimated parameter correlation and power-like recovery curve, not simply average fit. DMPM should run the same curve for read, trust, write, forgetting and recovery heads, varying persons, events per person and reversal frequency. If a head is unrecoverable at the proposed ledger length, any apparent personalization gain is non-identifiable.

The toolbox is one decision model and does not validate dynamic-memory mechanisms or human personality. It also assumes a known generator. R18 should therefore add omitted generators, a fixed future ledger and held-out persons. Report model confusion, parameter rank correlation and worst-person recovery. Synthetic recovery remains PARTIAL, while real-person ledger access and independent fitting remain BLOCKED.
