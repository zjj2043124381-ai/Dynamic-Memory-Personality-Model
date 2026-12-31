# R6 literature review: personality simulation, behavior prediction, and sim2real boundaries

## Sources reviewed

1. **Centaur, Nature 2025**  
   Binz et al., *A foundation model to predict and capture human cognition*, Nature 644 (2025). [Nature article](https://www.nature.com/articles/s41586-025-09215-4) and [arXiv:2410.20268](https://arxiv.org/abs/2410.20268).
   - Psych-101 contains trial-level data from more than 60,000 participants, over 10 million choices, and 160 experiments.
   - The paper reports held-out-participant prediction and generalization to new cover stories, structural task changes, and new domains.
   - It compares against cognitive models including model-based and model-free reinforcement-learning variants. This is evidence for broad behavioral prediction, not proof of a mechanistic memory or personality model.
   - The reported response-time and choice results should be treated as out-of-distribution behavioral prediction under the paper's task formats. They do not establish longitudinal identity, causal memory intervention, or a persistent trait mechanism.

2. **CulturalPersonas, Findings of EMNLP 2025**  
   Dey et al., [ACL Anthology](https://aclanthology.org/2025.findings-emnlp.1101/) and [arXiv:2506.05670](https://arxiv.org/abs/2506.05670).
   - The benchmark contains 3,000 scenario questions across six countries, with human validation and country-specific trait distributions.
   - It reports a reduction in Wasserstein distance to country-specific human distributions and more culturally grounded open-ended expression.
   - This supports evaluating personality expression with culture-grounded scenarios and human ratings. It does not show that a model's internal dynamic memory causes the observed trait behavior, nor that country-level distributions identify an individual over time.
   - DMPM should use country and language as held-out factors, and should report style-only, country-only, and content-only negative controls.

3. **Sim2Real user simulation, 2026 preprint**  
   *Mind the Sim2Real Gap in User Simulation for Agentic Tasks*, [arXiv:2603.11245](https://arxiv.org/abs/2603.11245).
   - The study reports 451 human participants, 165 tasks, and 31 LLM simulators under a full tau-bench protocol. It introduces a User-Sim Index and finds that simulators are excessively cooperative, stylistically uniform, and weak at representing frustration and ambiguity.
   - The result is directly relevant to DMPM. A simulator can score well against a narrow proxy while remaining systematically unlike real users. Human validation, held-out tasks, and disagreement with rule-based rewards are required before claiming sim2real transfer.
   - For DMPM, a model trained on personal text should be evaluated on future tasks and interaction conditions from the same person and on new people, with human raters or real behavioral outcomes. Synthetic-only results remain a development diagnostic.

4. **Model recovery and computational-modeling safeguards**  
   Wilson and Collins, *Ten simple rules for the computational modeling of behavioral data*, eLife 8:e49547 (2019), [eLife](https://elifesciences.org/articles/49547) and [PDF](https://worthylab.org/wp-content/uploads/2025/09/wilsoncollins2019_modelfitting.pdf).
   - The paper recommends simulation, parameter recovery, model comparison, and explicit reporting. Parameter recovery can fail outside favorable parameter ranges, and model mimicry can make distinct mechanisms observationally similar.
   - DMPM must separate predictive accuracy from mechanism identification. A model that predicts behavior better can still be a black-box mimic of another mechanism.
   - Required checks are generator-to-fit recovery, cross-fit mimicry, held-out persons and tasks, parameter sensitivity, posterior predictive checks, and negative controls.

5. **Related personality/user-simulator work**  
   - *Know You First and Be You Better: Modeling Human-Like User Simulators via Implicit Profiles*, [arXiv:2502.18968](https://arxiv.org/abs/2502.18968), uses implicit profiles and reports authenticity/diversity/consistency gains. These are simulator-level outcomes, so real-user holdout and leakage tests remain necessary.
   - CulturalPersonas' public repository [GitHub](https://github.com/limenlp/CulturalPersonas) documents its human-distribution comparisons, but benchmark alignment remains population-level expression rather than longitudinal identity.

## Evidence boundary for DMPM

- **Behavior prediction** can be supported by held-out log loss or accuracy when person, task, time, source, and generator splits are explicit.
- **Persistent personality recognition** requires repeated future measurements, test-retest reliability, intervention or perturbation tests, and separation from short-term state, task framing, language style, and culture.
- **Mechanistic memory claims** require randomized memory interventions, model recovery, cross-model mimicry tests, and evidence that the predicted memory state mediates behavior. Centaur-like predictive accuracy alone is insufficient.
- **Sim2real transfer** requires real-person interaction or behavior held out from all tuning, a human-validated metric, and reporting of systematic simulator biases such as excessive cooperation, low ambiguity, and style homogenization.
- **Cross-cultural claims** require language/country holdouts and culturally matched human validation. Country averages cannot be treated as individual personality labels.
- Current DMPM synthetic experiments should therefore remain `PARTIAL`. Real longitudinal identity, causal memory intervention, audio/video evidence, production retrieval/parameter leakage, and real multi-agent concurrency remain `BLOCKED` until directly measured.

## Proposed final validation matrix

| Factor | Train | Validation | Held-out test | Required negative controls |
|---|---|---|---|---|
| Person | people A/B/C | new sessions from A/B/C | people D/E | shuffled-person, profile-only |
| Time | early events | middle events | future events | reversed-time |
| Task | tasks 1-3 | tasks 4 | unseen task family | task-text only |
| Source | text only | text+audio | unseen modality | style-only/content-only |
| Generator | generators A-C | frozen thresholds | generator D | cross-generator reversal |
| Culture/language | countries 1-4 | country 5 | country 6 | country-only and language-only |

Pass should require pre-specified improvement against all-read, no-memory, online Q, action-window, and context-window under matched budget, plus no significant degradation in worst decile or held-out person coverage. If any factor is synthetic only or lacks direct human validation, keep `PARTIAL` or `BLOCKED`.

