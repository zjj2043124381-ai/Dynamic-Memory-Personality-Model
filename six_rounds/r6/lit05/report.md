# R6 literature review 05

## Scope
This review focuses on multi-agent debate, conditional triggering, correlated errors, judge bias, and coordination cost. All recommendations are for semi-synthetic or live-model pilots. They do not establish personality, consciousness, or production reliability.

## Primary sources

1. **Debate or Vote: Which Yields Better Decisions in Multi-Agent Large Language Models?** NeurIPS 2025. Official proceedings: https://proceedings.neurips.cc/paper_files/paper/2025/hash/934252acd87f254d5d4672fbde283bd2-Abstract-Conference.html
   - Separates majority voting from inter-agent debate.
   - The paper gives a martingale argument for belief trajectories and reports that a large part of the gain can come from voting. Debate rounds can hurt on some benchmarks.
   - DMPM implication. Every coordination experiment must include independent-majority control, the same agent count, the same output budget, and the same judge. Debate cannot be credited with ensemble gains.

2. **Talk Isn't Always Cheap: Understanding Failure Modes in Multi-Agent Debate.** arXiv:2509.05396. https://arxiv.org/abs/2509.05396
   - Studies harmful debate and heterogeneous capabilities. It motivates measuring conformity, contextual fragility, and harmful belief flips rather than only final accuracy.
   - DMPM implication. Add model-capability heterogeneity, pre/post confidence, harmful flip rate, and token/latency cost. A disagreement trigger must be evaluated against a no-debate arm.

3. **Enhancing Multi-Agent Debate System Performance via Confidence Expression (ConfMAD).** Findings of EMNLP 2025. https://aclanthology.org/2025.findings-emnlp.343/
   - Adds explicit confidence and calibration to debate. Confidence needs calibration across agents because raw confidence is not comparable across models.
   - DMPM implication. Calibrate each agent on a held-out set before using confidence gates. Report calibration error and the trigger policy separately.

4. **ORCA: Orchestrated Reasoning with Collaborative Agents for Document Visual Question Answering.** CVPR 2026. https://openaccess.thecvf.com/content/CVPR2026/papers/Lassoued_ORCA_Orchestrated_Reasoning_with_Collaborative_Agents_for_Document_Visual_Question_CVPR_2026_paper.pdf
   - Uses a thinker, specialists, disagreement stress test, conditional debate, and sanity check. Debate is activated for uncertain or conflicting predictions instead of every item.
   - DMPM implication. Treat ORCA as a routing policy. Compare always-debate, disagreement-only, confidence-plus-disagreement, and provenance-aware gates. Record trigger rate and rescue per triggered item.

5. **Judging with Many Minds: Do More Perspectives Mean Less Prejudice?** arXiv:2505.19477. https://arxiv.org/abs/2505.19477
   - Examines bias in multi-agent judging and meta-judging. More judges do not guarantee less bias.
   - DMPM implication. Keep the judge fixed across arms, blind it to strategy labels, include judge-order permutations, and retain raw judge transcripts.

6. **Official Debate or Vote code.** https://github.com/deeplearning-wisc/debate-or-vote
   - Provides a reproducible implementation reference for voting/debate separation.
   - DMPM implication. Record model identifiers, prompt hashes, decoding settings, response IDs, timestamps, token counts, and failures. A synthetic transcript is not a live API receipt.

## Frozen semi-realistic protocol

### Arms
A. independent majority, no communication
B. always debate, two rounds
C. disagreement-only debate
D. confidence plus disagreement gate
E. provenance gate, debate only when independent answers disagree and evidence sources are non-independent or stale
F. single-agent self-correction control
G. no-memory or no-coordination control when the task includes memory retrieval

### Data and splits
- 300 items from 30 source groups, with item and source holdout.
- Six fixed agents with frozen model IDs, decoding settings, prompt hashes, and seed schedule.
- Calibration split for confidence only. Test items are untouched by gate tuning.
- Error-correlation strata rho = 0, .25, .5, .75, 1.0 generated only in synthetic pilots. Live pilots estimate correlation from independent answers.
- Twenty deterministic scheduling interleavings. Each item has an event log with `item_id`, `source_id`, `agent_id`, `model_id`, `prompt_hash`, `version_read`, `version_commit`, `timestamp`, `response_id`, `confidence`, `answer`, `evidence_ids`, and `withdrawal_state`.

### Metrics
- Final accuracy and log loss
- Trigger rate and average rounds
- Rescue rate on items where the initial independent majority was wrong
- Harmful flip rate on items where the initial majority was correct
- Common-error rate and pairwise error correlation
- Calibration error for confidence-gated agents
- Provenance completeness and stale-read rate
- Lost-update rate and withdrawal leakage
- Mean, p10, worst-agent accuracy, and fraction of people/items harmed
- Token count, wall-clock latency, failed calls, and estimated cost from actual API usage fields. Synthetic `cost_units` must not be called billing.

### Acceptance rules
- `PASS` requires live or legally obtained model responses, fixed model identifiers, complete event logs, independent item/source holdout, stable replay, and a predeclared budget.
- `PARTIAL` is appropriate for deterministic synthetic transcripts, local mock models, or archive-local observation data.
- `BLOCKED` applies to claims of real concurrent agents, API billing, causal memory withdrawal, or personality effects without the corresponding evidence.
- A coordination strategy is provisionally useful only if it improves rescue without increasing harmful flips, maintains calibration, and beats independent majority under the same model count, prompt budget, and judge.

## DMPM-specific predictions
1. Always-on debate will not reliably beat independent majority and may increase harmful flips as rho rises.
2. Disagreement-only and confidence-plus-disagreement should reduce cost and may recover some hard cases, but can fail if confidence is miscalibrated or errors are correlated.
3. Provenance-aware gating should reduce stale-read and withdrawal leakage, while increasing recomputation cost.
4. Shared memory must preserve independent agent judgments and source/version lineage. A single consensus memory can amplify a common error.
5. Coordination gains must be reported separately from personalization and memory gains. No live model, concurrent store, or billing evidence was available in this review.

## Evidence status
`PARTIAL` for literature-backed protocol design. `BLOCKED` for claims about live six-agent execution, real API cost, production concurrency, or personality causality until direct receipts are collected.

