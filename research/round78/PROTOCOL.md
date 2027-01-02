# R78 | Do extra memories improve prediction at a fixed intercept?

**PARTIAL / BLOCKED** · Three school-system panels evaluated separately.
The R75 result reversed across countries for a default intercept change.
A stronger test holds a prediction origin fixed, separates amount from
answer content, and also compares against the original unmodified logistic
head. An adjustment can improve a weak reference while losing to both
ungated fusion and a cheap regression.

## Input lock

R75's [source](../round75/source.py) and [independent projection](../round75/reader.py)
are already published at [dbad997](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/dbad9975d2be50061efbe113e08807576a0d8b05).
The same [pinned workbooks and cohort definition](../round75/PROTOCOL.md)
and all numeric-family exclusions apply unchanged. Use the three SAS
members below in place of the R75 country files. e is the electronic
workbook and p the paper one. Last two numbers before mode are schools
and survey zones. [Source constants](source.py).

```
system ID roster schools zones mode SHA256
HUN 348 4569 154 75 e a84b486b094f7bd82053530bfca129cca81be06b665c43620959f350589058dc
IRL 372 4118 149 75 p 5f48db332488d01c876befa8735c528b387bb084ee088b41e47975a37411ede9
PRT 620 3377 156 75 e 80e02b06a7507600c6e151bf9cd0ae2d37feebcea7ba0d5f9b25ba0e1cb6e483
```

Credit IEA and the participating systems, [TIMSS 2019 grade eight](https://doi.org/10.58150/IEA_TIMSS_2019_G8).
Only eligibility, identifiers for validation, book metadata and the existence
of answers by mode have been inspected for these populations. Their target
correctness has not been computed. Hungary, Ireland and Portugal are new
populations in this transfer series. They share many items with prior
systems. They cannot support an independent *new item bank* claim. Grade
and year shift simultaneously relative to training. Target order is only a
fixed ordering for prefix checks. There is no temporal or causal claim.
An unknown key means an unseen subject-content-cognitive tuple relative
to R68 fit, never simply a different student, item ID or country.

## Common starting point

Use the [development design](DEVELOPMENT.md), [code](gate.py) and
[second calculation](replay.py). R68 Italian fit only. 73 of 91 schools
supply four-fold estimates. The remaining 18 set permission flags. For
each pupil, same-subject answers give q. The amount control uses the
other subject's effective size only. The full control reveals that
subject's signal t with its size. The candidate route moves from q toward
t, with a learned weight fitted separately by sign, subject and evidence
mass. Compare also half, global constant and pre-read cell weights.
Use the same intercept and slope for all seven of those arms. Independent
strength controls fit on all 91 schools: flat, known, logit_center,
memory and, added before registration, **original logit and pooled**.
13 arms. SHA256 of the canonical training-only model table without LF:
`978f3ad2b22bd4a2af95e415c2ab16ae33002f38e104000f0dc5ff0dfefa59b5`.
All four route permissions opened in development. This will prevent a
claim about selective admission even if doses work.

A [fixed retrieval budget](https://arxiv.org/abs/2612.48366), separate
[retrieval and decision evaluation](https://arxiv.org/abs/2612.51072),
[visibility at each boundary](https://arxiv.org/abs/2612.14457) and
[answer-path audits](https://arxiv.org/abs/2612.48888) motivate the controls.
No paper result is transferred. Hide all target labels from the forecast
interface and compare with the regular readout. Count every eligible item
once. No global remapping of aliases from the evaluation answers.

## Failure criteria

* R66 simultaneous mean, paired and marginal tail, incidence, maximum,
  school parity and deletion tests across all twelve comparisons in each
  country. 2,000 school draws with HUN 78001, IRL 78002 and PRT 78003.
  Use the [R75 numerical thresholds](../round75/PROTOCOL.md). Require zero
  observed .008 cumulative breaches against same, flat, logit_center,
  original logit, memory and pooled, including fallback. All short-history
  people (0–4 valid responses) must pass the R66 subgroup guard against
  same, full, logit, logit_center and pooled, with nonempty short support.
  Also apply that guard against memory where history contains conflicting
  responses on one alias. Suppress small score cells and complements as in
  [R75](../round75/release.py) **after** calculating gates.
* For selective opening require actual permission and refusal among
  available signals. For personalization require a positive mean gain
  over replacing only the other subject with a different pupil matched
  on school, target subject, history length and multiplicity histogram,
  no more harmed than helped on that support and paired tail excess ≤.01.
  Assignment order is deterministic, support is partial and no randomized
  treatment effect is identifiable. For dynamic weighting require the
  predictive gates above versus full, constant and pre. Report these three
  conclusions separately. Do not relax a failed requirement.
* For the joint claim also require both R50 measured phases in all trials
  against every comparator. Three fresh-process trials in each phase, starts
  0,4,8. No rebilling or substituting an easier comparison. R75 runtime,
  BLAS single-threaded, full lifecycle equivalence blocked. No observation
  dates or clock of feedback available. Both projection programs must
  agree, refits match within 1e-10 and scores within 1e-12.
* Report on every panel all means, conditional risks, evidence usage,
  history perturbations and unknown-key performance against same, full
  and logistic. Freeze the executable evaluation and lock digest before
  decoding these pupils' target answers. Publish aggregates only.
