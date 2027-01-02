# R100 | Estimating the value of a second coordinate before reading it

**PARTIAL / BLOCKED.** Development record. The R75 data have been scored
before. No held-out country, prospective trial, new person, causal claim or
strict resource victory. See [findings](README.md).

## Question and sources

[R97](../round97/PROTOCOL.md) priced a second read by expected reconstruction
error. The teacher can be wrong. This study learns the expected reduction in
held-out **answer** loss and checks whether restoring the second coordinate
at fixed volume beats random access, an absolute residual ranker, a simple
linear value model, static heads and stopping.

[TIZSKT](https://arxiv.org/abs/2610.41883) motivates comparing evidence
volume with a performance summary. [GistPilot](https://arxiv.org/abs/2611.40860)
motivates using a condensed trace before optional access. These preprints
address different settings. This test uses prewritten linear states,
without semantic embeddings, language-model memory, gradients at inference
or a generated query. One counter contains the count of valid historical
families in the query subject and one the count in the other subject.
The first principal coordinate already mixes counts and scores. The
comparison tests incremental count access given that trace. It cannot
identify individual psychological memory mechanisms.

## Split and denominators

Credit IEA and the participating systems for [TIMSS 2019 grade eight](https://doi.org/10.58150/IEA_TIMSS_2019_G8).
Keep the [R75](../round75/PROTOCOL.md) use restrictions and [R89](../round89/PROTOCOL.md)
verified projection of Chile, Finland and Japan. The three already scored
panels contain 86,455 history responses, 84,214 valid targets, 7,670 pupils
and 458 schools. Missing and unreached items have no labels here. Time means
the decision to reveal a masked coordinate before scoring. Item order does
not identify a temporal learning process.

1. Reuse R97's five school folds crossed with 43 numeric target families.
   The test cell is the held fold g and focal family f. **Purged**, the
   focus here, excludes f and all direct R89 neighbors from fitting and
   calibration targets and everyone's history. **Family** excludes f
   alone. All 44 history families differ from the 43 target families.
   Direct purging cannot establish full semantic separation. The
   transitive graph connects all 87 families.
2. Sort eligible target families by SHA-256 of the UTF-8 text
   `r100|<integer family>`. Calibration takes indices 0,3,6,... and
   schools in fold (g+1) modulo five. Fit the predictor only on the other
   eligible families and the remaining three folds. These three roles share
   no school or numeric target family inside a cell. Calibration and fitting
   can share aliases. In Purged neither can share either projected alias
   with the focal test cell. An individual can have a different role in
   another fit. Family alias novelty is a post hoc stratum reused under
   both protocols. It uses other school folds and other target families
   before the neighboring-family purge.
3. Give each pupil unit total mass separately within a fit or a calibration.
   Evaluate all held queries once, averaging Brier within pupil then equally
   across represented pupils. No future label count is a controller feature.
   Short means at most four accessible historical families across both
   subjects for that query. The same pupil may occur in multiple strata.
   Suppress all sibling scores if a nonempty stratum covers fewer than ten
   pupils. Never release private rows or keys.
4. Do not transfer numbers from R97. Withholding calibration data reduces
   predictor support. The matched R100 full and static controls use the
   reduced fitting set. All reported comparisons use R100 predictions.

## Writer and reader

Collapse valid subparts within numeric families. Use the R97 four counters,
smoothed with four pseudo-observations centered on .5. Fit the R92
penalized logistic heads with own performance and support, additional
cross-subject volume, or full cross-subject performance. Include full
ridge. The training fold determines the center and leading direction of
the two subject-specific full logits across fitting pupils. Store the
projections on that direction and its orthogonal complement as two
binary16 numbers. The writer sees both. The initial reader sees the first
only. A direct head16 baseline stores two binary16 logits and reads the
queried one. A selected static comparator uses the lowest pupil-weighted
calibration Brier among the four regression heads.

Let p denote first-lane probability, q the two-lane probability and y the
answer. Only calibration rows, where both predictions are logged, can train
the access score. The gross gain equals

```text
G = (p - y)^2 - (q - y)^2 = (q - p) (2y - p - q)
```

For each movement direction estimate its incidence, the joint incidence of
that direction and harm, its positive gain mass, and its harm mass. Include
the absolute displacement as a ninth statistic. For a given direction use
the same pseudo-observation scheme for all four moments. This gives a
consistent decomposition of expected damage into direction probability,
conditional error probability and mean severity given error. No movement
has zero value. At test time the ranker sums across **both possible
directions**. No realized sign, second logit, or current answer enters
ranking.

The full table uses 60 cells. Split the first probability at .30, .45,
.55 and .70, assign equality to the upper bin, cross the five bins with
subject, own count at most four, and other count zero, one to four or
five and above. Shrink each cell to the corresponding global calibration
moments with mass 20. Within each test school fold, family and subject
choose exactly floor(batch size / 5). Resolve ties by a common NumPy
permutation with seed 100061 over all target positions. This is an
offline batch roster with prescribed read volume. It does not promise an
online quota with unknown stream length. Some reads are forced even at
negative predicted utility. Different controllers can choose different
pupils and different step sizes.

| Controller | What is ranked before a second read |
|---|---|
| Joint | Gross positive mass minus 1.25 times gross harm mass |
| Gain | Same table, unit harm multiplier |
| Trace | Joint score from subject and first probability only |
| Volume | Joint score from subject and counts only |
| Residual | Expected absolute displacement, using the full table |
| Linear | Direct ridge regression of G on intercept, centered first probability, two smoothed counts, and their subject interactions |
| Inverted | Joint controller retrained on flipped calibration answers, keeping test answers unchanged |
| Lottery | Common permutation alone |
| Uniform expectation | Analytic mixture of the two losses at the same per-batch inclusion rate |

The linear penalty is 2 except .01 on the intercept. All read decisions
are frozen before applying optional lanes. Stop, all, full logistic,
direct head16 and selected static have unconstrained second-read counts.
Uniform expectation identifies the mean linear loss only. No realized
random tail or harm count is inferred from that expectation. Lottery
provides one realized allocation. The 1.25 multiplier changes selection,
never reported loss.

## Checks and interpretation

The [independent replay](replay.py) shares the R89 projection, graph,
estimated coefficient vectors, principal direction, controller parameters
and tie permutation. Separately rebuild school and family roles, family
totals, stationarity, orthogonal readout, conditional statistics, flipped
calibration, static choice and exact ranks. It checks the compressed
payload, predictions and mask agreement without a separate source-file
parser. The verified table at original precision is used to preserve ties.
A guarded fake second array in [tests](../../tests/test_r100_gate.py)
rejects other indices. Additional tests flip forbidden and calibration
labels separately and tamper with a reported statistic.

Tail means take fractional mass at the upper 5% boundary. Harm uses an
excess Brier above 1e-12 per pupil. Report the upper tail of paired changes
and the difference of separately ranked tails. Delete each school and each
target family without refitting, recalculating pupil means after exclusion.
These are sensitivity checks with overlapping fits and no simultaneous
uncertainty guarantee. Conditional reward audits weight selected queries
equally. They do not use the pupil-average denominator.

Reported bytes count potential policy-specific lane reads. Joint reads both
unsigned count bytes per query plus the first coordinate and an optional
second coordinate. A 60 by 9 binary64 table for each of the 215 fits
occupies 928,800 bytes. A minimal deployed ranker could cache a scalar per
cell, losing the explicit decomposition. The eight-coefficient linear
controller needs 13,760 coefficient bytes. Combined development code also
evaluates all controls, materializes diagnostics and reads every calibration
pair. Counts exclude fitting, writing, synchronization, dispatch, metadata,
ranking, parameter access, school assignment and physical memory traffic.
No strict cost result follows.

## Reproduction

Use the R75 source folder and original private packets, single-threaded
BLAS, from the repository root. The second command emits aggregate JSON.

```sh
python -B -m unittest discover -s tests -p 'test_r100_*.py' -q
python -B -m research.round100.audit .. ../r75
```
