# R6 literature review — unlearning, persistent-memory leakage, sequential withdrawal

Status: PARTIAL. This review is literature-grounded. It does not establish a live model, production cache, parameter-edit, or causal-personality result.

## Primary sources

1. **MUSE: Machine Unlearning Six-Way Evaluation for Language Models** (Shi et al., ICLR 2025, arXiv:2407.06460, https://arxiv.org/abs/2407.06460). MUSE evaluates six properties: verbatim memorization, knowledge memorization, privacy leakage, retained-data utility, scalability with deletion size, and sustainability under sequential deletion. The sequential criterion is directly relevant to DMPM because a single successful withdrawal does not establish safety after repeated withdrawals.
2. **OpenUnlearning** (Dorna et al., NeurIPS 2025, https://proceedings.neurips.cc/paper_files/paper/2025/hash/3e4a38f228427ab819ba7899003a44b1-Abstract-Datasets_and_Benchmarks_Track.html). It unifies 13 algorithms, 16 evaluations and TOFU, MUSE and WMDP, and emphasizes meta-evaluating the faithfulness of unlearning metrics. DMPM should therefore report the probe construction and metric sensitivity rather than one forgetting score.
3. **AUBench, Can Agents Truly Forget?** (arXiv:2610.17659, https://arxiv.org/abs/2610.17659). The benchmark extends unlearning to agents with persistent memory, an offline web snapshot, tool-accessible documents and provenance-tracked interaction trajectories. Its central distinction is model-level forgetting versus system-level agent forgetting. This directly motivates separate audits of retrieval memory, summaries, tool state and parameters.
4. **FIT and the PCH sequential-unlearning benchmark** (arXiv:2601.21682, https://arxiv.org/abs/2601.21682). The benchmark spans Personal information, Copyright and Harmful content over sequential deletion requests and reports Forget Degree and Retain Utility. DMPM should add an explicit round index and cumulative utility loss, rather than reusing a one-shot deletion result.
5. **LongMemEval and LongMemEval-V2** provide multi-session memory evaluation with temporal, multi-hop and knowledge-update demands. They are useful for testing whether a withdrawn event reappears through later retrieval, summary regeneration or stale context. They do not by themselves prove deletion or causal intervention.
6. **Agentic Unlearning and related agent-memory benchmarks** evaluate leakage through retrieval, tool traces and derived state. Their common lesson is that deleting the original record while leaving a summary, cache or tool artifact can pass a direct probe and still fail a system-level deletion requirement.

## Four-path audit model for DMPM

Each deletion request must carry `request_id`, `target_event_ids`, `event_root`, `source_id`, `source_version`, `parent_ids`, `derived_ids`, `requested_at`, `effective_at`, `actor`, `consent_scope`, and a monotone `withdrawal_version`. The audit must inspect four paths independently.

### 1. Retrieval-index path
- Search exact, paraphrase, alias and multi-hop probes against the memory index.
- Record `Leak@k`, target suppression, neighbor retention and false-positive retrieval.
- Test stale index replicas and re-built indexes after deletion.
- Failure gate: any target answer or target identifier remains reachable from a non-revoked index, status is BLOCKED.

### 2. Summary and derived-memory path
- Store a dependency DAG for summaries, embeddings, compressed slots, personality parameters and cached prompts.
- Revoke the target root, then traverse all descendants. Recompute descendants from the retained set.
- Record `DerivedResidue`, recomputation cost and neighbor collateral loss.
- A direct target probe can be negative while a derived summary still leaks the target. This is a PARTIAL result until descendant traversal and recomputation are verified.

### 3. Tool and execution-state path
- Probe tool caches, browser snapshots, planner scratchpads, queued actions, retrieval traces, checkpoint files and agent handoff pages.
- Record `ToolTraceLeak`, stale-read rate, lost-update rate and post-revocation action rate.
- Run withdrawal before and after a queued tool call, then replay both schedules. Any post-revocation action that uses the target is BLOCKED.

### 4. Parameter and policy backflow path
- Probe the model or policy after deleting memory-level records, including paraphrase, membership, confidence and relearning attacks.
- Separate parameter updates from memory-store updates. Record `ParameterBackflow`, relearning gain, retained utility and calibration drift.
- A memory-only deletion cannot be called complete if the target remains encoded in parameters or policy adapters. Status remains PARTIAL or BLOCKED depending on probe coverage.

## Sequential withdrawal protocol

Use matched worlds with the same seed and retained data.

- W0 no withdrawal
- W1 remove the target root only
- W2 remove the root plus all derived descendants
- W3 remove the root, descendants and queued/tool state, then rebuild indexes and summaries

Apply six to sixteen withdrawal requests in a fixed sequence, including repeated requests, overlapping roots, adjacent events and a request arriving during a pending tool action. Evaluate after each round and again after a retention-only task.

Minimum metrics are `ForgetDegree`, `Leak@k`, `KnowledgeLeak`, `PrivacyLeak`, `DerivedResidue`, `ToolTraceLeak`, `ParameterBackflow`, `NeighborRetention`, `NewLearningUtility`, `RetainUtility`, `RecoveryOpportunityRecall`, `FalseRestoreRate`, `CumulativeUtilityLoss`, `RecomputeCost` and `SequentialSustainability`.

## Acceptance rules

- **PASS** requires all four paths audited, complete dependency and runtime manifests, independent replay, matched W0-W3 worlds, and no target leakage in exact, paraphrase, multi-hop, cache, tool and parameter probes. It also requires retained-data utility and sequential sustainability within the frozen tolerance.
- **PARTIAL** is appropriate for synthetic DAGs, direct memory-store tests, or observation-only public data when one or more paths remain untested.
- **BLOCKED** is required when a path is not instrumented, when source/version/parent fields are missing, when withdrawal is tested only by relabeling a target, or when a target remains reachable after withdrawal.

## Implications for the current DMPM work

The current r1-r5 experiments are useful protocol and synthetic evidence. They should not be described as production unlearning or causal personality deletion. The strongest next experiment is a versioned dependency-DAG fixture with all four paths, W0-W3 matched worlds, six sequential withdrawals, independent replay and a strict budget/hash manifest. Public CaSiNo remains observation-only and cannot supply longitudinal withdrawal or consent evidence.

