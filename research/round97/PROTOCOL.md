# R97 | Which part of the retained history earns its read?

**PARTIAL / BLOCKED.** Exploratory development on the previously scored
[R75](../round75/PROTOCOL.md) panels. There is no new external sample or
strict cost comparison. The exact four-byte counter matches the full
ten-feature logistic predictor on every held query within numerical error.
Compressing to one readout helped under direct-neighbor exclusion and hurt
under family exclusion. A second read triggered by expected disagreement
with the full model can undo the benefit of compression.

## Why compare these representations?

[R87](../round87/PROTOCOL.md) separated the frequency of errors from their
magnitude. [R89](../round89/PROTOCOL.md) showed that fine aliases can fail
to transfer, and [R92](../round92/PROTOCOL.md) found that even two
permission checks lagged full logistic regression. Can we retain that
strong comparator at lower **state** cost? Does deciding which coordinate
to read help prediction, or only reconstruct a predictor that can itself err?

[MambaMolt](https://arxiv.org/abs/2612.48579) motivates separating the
energy of a recurrent state from its contribution at readout.
[Matched histories in knowledge tracing](https://arxiv.org/abs/2611.32489)
motivates a logistic comparator given the identical visible history.
[Dynamic low-rank state](https://arxiv.org/abs/2612.27979) motivates checking
transfer of a fitted subspace under changed support. [Titans](https://arxiv.org/abs/2501.00663)
motivates treating writing and retrieval as separate operations.
These are preprint-inspired tests of **static** sufficient statistics and
linear projections. No neural model, online subspace tracker, training-time
gradient memory or chronological intervention was reproduced. In particular,
the item partition supplies no meaningful answer order to a recurrent baseline.

## Evidence available to every predictor

Credit IEA and the participating systems for
[TIMSS 2019 grade eight](https://doi.org/10.58150/IEA_TIMSS_2019_G8).
Reuse only Chile, Finland and Japan. Keep R75 use restrictions, R89's
exact projection, omitted/unreached-item exclusions and R87's
country-qualified school folds. The scoring population contains 7,670
pupils from 458 schools, 86,455 history responses and 84,214 valid target
responses. No identifiers, response rows, questions or keys are released.

* Cross 43 held numeric families with five held school folds. Exclude the
  held fold and focal family jointly from estimation. In **Family**, all
  44 history families are disjoint from the targets. In **Purged** remove
  R89's one-hop metadata neighbors too, from estimation labels and from
  every history, including the held school's. A full transitive purge
  removes every family. A direct-neighbor purge does not establish
  semantic independence.
* **Novel** means either projected numeric or normalized semantic alias
  lacks training support under Family. Preserve this descriptive split
  in both branches. Under Purged every prediction lacks both aliases in
  training by construction. Do not use alias, school, system, identity,
  target count or held answers as model features. Each fitting pupil with
  eligible labels has unit mass within a fit. Test and strata average
  within pupil, then across represented pupils. A pupil may appear in
  several strata. Subgroup tables suppress scores across complementary
  cells if any nonempty cell has fewer than ten pupils.
* Each subject has a visible family count n and twice its total success t.
  Average subparts within family. The audited histories have at most two
  visible binary subparts per family. Reject higher multiplicity instead
  of approximating. Two nonnegative counts use six bits each and two
  doubled totals seven bits each. Store the 26 bits in a uint32. This is
  sufficient for this head only. It cannot recover identity, order,
  provenance, or the state after withdrawing an arbitrary source.
* Per subject the state contains (t - n)/(2(4 + n)) and n/(4 + n).
  The complete model uses intercept, subject, own effect, own support,
  other support, other effect, and their interactions with subject.
  Nested models end after intercept and subject (constant), own support
  (own), or other support (amount). Use the R92 fitted equations, ridge
  penalty 2 except .01 on the intercept, zero-centered ridge around .5
  or penalized logistic regression, probabilities clipped to [.01, .99].
  All trained heads are independently checked for stationarity.

## Reading the same state

The two possible full logits are an affine map from four coordinates to
two outputs. The packed **word** recomputes the same outputs. **Head16**
caches the two logits as binary16 separately, then reads just the named
subject. In the following interventions only the stored coordinates are
binary16. Fitting, basis matrices, offsets and reconstructed logits use
binary64. An early implementation pilot retained binary64 input PCs.
The table uses identical precision for input and output PCs.

1. **Energy1/2** center the four state coordinates on fitting pupils and
   keep one or two principal coordinates. Reconstruct the visible state
   and apply the same complete logistic model.
2. **Readout1/2** center the two model logits on the same pupils. Retain
   the leading principal direction or also its orthogonal complement.
   A low-rank direction can regularize an unreliable predictor. More
   faithful reconstruction need not lower prediction error.
3. **Sparse** prices a second read using squared probability disagreement
   between full and one-slot outputs. Estimate it separately by subject and
   coarse logit bins cut at -1.5, -.75, -.25, .25, .75 and 1.5. Add 20
   pseudo-observations at the corresponding subject average. Open only
   above the training 75th percentile (higher order statistic) over
   both possible readouts per fitting pupil. Ties stay closed. No held
   responses are used in the gate. The quantity learned is an approximation
   error and contains no label-based correction utility.
4. **Uniform expectation** randomizes exactly the observed number of second
   reads within each school-fold, family and subject cell, after the fact.
   Combine one- and two-slot losses, never the probabilities, by the
   inclusion probability. Only a linear expected loss is identified here.
   This is a retrospective same-volume reference with no prospective quota,
   no individually matched allocation and no inference on random-policy
   tail risk.

## Development results

Lower pupil-mean Brier is better. Results are descriptive. All candidate
heads are reported together. None was selected for an unscored panel.

| Predictor | Family | Purged |
|---|---:|---:|
| Constant by subject | 0.25037313 | 0.25009958 |
| Own | 0.23211197 | 0.24324708 |
| Amount | 0.23228739 | 0.24537687 |
| Full ridge | 0.22944956 | 0.24040118 |
| Full logistic / exact word | 0.22926265 | 0.23856723 |
| Head16 | 0.22926250 | 0.23856704 |
| Energy1 | 0.22903769 | 0.24873895 |
| Energy2 | 0.22957461 | 0.23714112 |
| Readout1 | 0.22946458 | 0.23678870 |
| Readout2 | 0.22926271 | 0.23856726 |
| Sparse | 0.22937006 | 0.23742818 |
| Uniform expectation | 0.22945262 | 0.23720893 |

The first state PC retains 48.8% / 48.1% of state variance. The first
readout PC retains 96.8% / 95.4% of logit variance. These percentages
have different denominators. In the four-state synthetic challenge
the first input PC keeps 99.75% of input variance yet discards the
entire predictive coordinate, with Brier .25 versus .07234 for the
single output coordinate. High retained input energy cannot certify a
good readout. Nor does high readout fidelity certify a good answer.

* Relative to full logistic, Readout1 has a mean excess of +201.93 /
  -1,778.53 micro-Brier. Its marginal worst-5% Brier falls by .002839 /
  .006211, yet 3,669 / 3,275 pupils lose and the worst 5% of **paired
  increases** average .021629 / .034877. The two tail quantities answer
  different questions. Use fractional boundary mass and a 1e-12 tie rule.
* Under Purged the same head improves by .001834 for queries with at least
  five visible families but loses .001927 with at most four (3,681 pupils,
  24,854 queries). Zero visible families after masking occurs for 972
  pupils on 1,078 queries. This is a masking condition, not a claim of
  chronologically short enrollment. Under Family only 50 pupils supply
  short histories. Do not pool these two conditions.
* On 5,577 novel queries from 3,734 pupils the **amount** baseline scores
  .256329 / .265676 versus .264065 / .273345 for full. Readout1 scores
  .268065 / .270563. Preserving cross-subject success is useful overall,
  yet can be costly when the question context lacks support.
* Sparse requested 15,976 / 18,731 second coordinates. Its expected
  same-volume random contrast is -82.56 / +219.25 micro-Brier. Dropping
  any single school or target family without refitting preserves both
  directions. The reversal can coexist with a smaller paired tail cost
  relative to full than Readout1. This is sensitivity analysis, without
  simultaneous uncertainty bounds or a causal claim.

## Cost and falsification boundary

The reported payload reads assume prebuilt, addressable lanes. The simple
Head16 lookup needs 168,428 selected bytes across all queries, fewer than
Sparse (200,380 / 205,890). Both store four bytes per pupil and fitted view.
Readout1 uses two bytes per view. Precomputing all 329,810 possible
pupil-by-family views costs 1,319,240 bytes for a two-lane cache before
metadata. The Family word can be shared across all 43 heads, needing only
30,680 bytes for all pupils. Under Purged, an eager word per view has the
same 1,319,240-byte footprint. The audit rebuilds per family for checking,
and encodes only the queried pupil views for the readout probes. The
logical read counts are for each policy in isolation. The batch experiment
also reads the other lanes to evaluate controls.

These counts exclude fitting, parameter and source records, indexing,
lookup tables, hardware cache lines, updates, invalidation and deletion.
The sparse branch makes 84,214 gate lookups and requires 3,225 fitted
threshold/cell scalars across the folds. No physical CPU, RAM traffic or
strict system cost advantage follows from payload alone. Two archives
with identical scores in different source families map to the same word
but produce different states after withdrawing one family. Retain a
separate source ledger for safe deletion or rebuild from authorized inputs.
A future locked comparison must charge this maintenance and estimate
expected target correction, separately from reconstruction residual.

## Reproduction

Run from the repository root, using R75's pinned local inputs and private
packet directory. Keep one BLAS thread. Do not upload either directory.

```sh
python -B -m unittest discover -s tests -p 'test_r97*.py' -q
python -B -m research.round97.audit .. ../r75
```

The second implementation shares the R89 projection, graph, fitted
coefficient vectors, reported training gates and first output direction.
It independently rebuilds the partitions, counts, serialized state,
normal equations, gate table, allowed reads and probabilities. It checks
the output direction against the leading eigenvalue, input axes by SVD
when identifiable, and the complete event count. Each branch verified
1,075 fitted heads, 430 input-axis forecasts across 215 folds and every
held response. Maximum disagreement was below 3.3e-15. Degenerate input
spectra can leave an axis unidentified in synthetic fixtures. Such cases
are excluded only from the secondary SVD check and counted separately.
