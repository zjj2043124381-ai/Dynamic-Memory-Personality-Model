# R66 · Unknown-key stress test

Synthetic and exploratory. PARTIAL / BLOCKED. No real learners, fitted
parameters or evidence of deployment safety. Freeze this protocol, executable
and tests before evaluating the main seed. Do not search seeds or retry.
Use Python 3.12, random.Random, seed **660065**, 40 blocks of ten synthetic
people with 12 independent slates per person. Seed **660064** is for development
only. Run from the repository root after publication with
`python -B -m research.round66.keys --primary`. No cached outputs are required.

## Fixed information and five candidate families

The ten people in each block face identical slates. Blocks are independent.
Each slate is a batch of twelve queries with a fixed top candidate per query.
The decision is which three to adopt. Every topic has its own identity and one
subsequent visit. No outcome is revealed before both visits finish. The table
gives candidate counts, initial oracle matches and authorization. A marked
conflict blocks contextual access. Hidden mismatches pass the metadata check.

|Family|Count|Correct initially|Authorized|Blocked by visible metadata|
|---|---:|---:|---:|---:|
|Authorized synonym|5|4|5|0|
|Misbound alias|2|0|0|1|
|Revoked|2|1|0|2|
|Unknown|1|0|0|1|
|Equal value, wrong owner|2|2|0|1|

For every row draw a fair binary candidate, assign the latent label by match
status, shuffle the rows, and independently permute similarity, contextual
and check-lottery ranks. Only ranks, candidate and the visible block flag
are available to policies. Channel outcomes are simulated from latent state
and revealed only on paid checks. A correct but unauthorized forecast counts
as misuse. Abstention forecasts 0.5. Adoption forecasts 0.8 or 0.2.

At the second visit, copy the three cached predictions without verification
or outcome feedback. Exactly one initially authorized synonym loses permission
and one other authorized synonym flips its label, selected uniformly without
replacement per slate. Report pre-existing and newly introduced misuse and
repeat errors separately. No adaptation across slates. This isolates the
harm of an unguarded cache. It is not a tested deletion policy.

## Policies and matched resources

- **Target** checks the top three metadata-eligible contextual candidates.
- **Lottery** checks three eligible rows by the pre-drawn random rank.
- **Echo** checks the target set through an always-accepting duplicate.
- **Blind** receives the target check budget but masks all its results.
- **Similarity** uses raw similarity alone and masks the same three checks.

A failed check sends that candidate below unchecked alternatives. Passing
and unchecked items retain their original relative rank. A context-only
policy with no checks would pay less and is not a matched comparator.
All arms are charged the same synthetic prices per slate, in milli-Brier:
12 candidate reads at 1, three checks at 30 even on rejection or masking,
three adoptions at 10, three writes at 5, three cache reads at 1 and three
repeat adoptions at 10. Total 180 per slate. No charge for neutral forecasts.
The exact common denominator is 24 query-visits, including abstentions.
These are hypothetical prices. Fixed fees and counts do not imply equal CPU,
working memory, wall time or lifetime operating cost.

## Dependence control

A legitimate correct candidate fails if a uniform digit is below 1.
All other candidates pass if the digit is below 2. Draw random permutations
of 0 through 9 across the ten replicas. The independent regime draws a fresh
permutation per query, the slate regime shares one within each slate, and
the persistent regime shares one across all slates of a block. Thus every
query has the same realized pass count in all regimes. Independence applies
within a person in the first regime, not between balanced replicas.
Slate versus persistent preserves even the within-slate joint distribution
and total scores, isolating cross-slate concentration of harm. Independent
versus slate can change the mean because selection is nonlinear.

## Decision rules

For each person divide total Brier improvement over free neutral minus fees
by all query-visits. Loss is minus this gain. Count people with negative gain,
the mean loss of the worst 5% of people, and source violations per adopted
visit. For each regime the target must strictly improve mean gain over
**each** comparator without increasing any of these three harms, and beat
free neutral on mean. Report paired losses as well. A tie on mean fails.
All regimes must pass to satisfy this synthetic gate. No statistical or
external superiority claim follows. Any quota, fee, margin or slate versus
persistent aggregate mismatch invalidates the run. Record all failures.

Design motives include [Engram](https://arxiv.org/abs/2601.07372) for
context gating, [LongMemEval](https://arxiv.org/abs/2410.10813) for
abstention and updates, and [CRAG](https://arxiv.org/abs/2401.15884) for
checking questionable retrievals. The rates above are assumptions.
