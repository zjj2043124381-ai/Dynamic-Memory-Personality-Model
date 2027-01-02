# R77 | When a good past outcome points to a bad memory

**PARTIAL / BLOCKED.** This is a synthetic mechanism study, extending
[R69](../round69/PROTOCOL.md). It compares concrete in-memory retrieval
algorithms and bounded posting lists. It supplies no human sample,
neural-model evaluation, production latency estimate or physical erasure proof.

## Question and sources

Can an index ignore a large archive of irrelevant facts and still find
the right older episode, decide whether it is safe to use, and improve
the forecast? [Past Success Can Make Language Agents Overlook Relevant
Memories](https://arxiv.org/abs/2612.44139) motivates swapping only two
historical success labels, including on distractors. [When Memory
Misleads](https://arxiv.org/abs/2612.50226) motivates testing applicability
separately from semantic proximity. [What Does Mamba Forget, and
When?](https://arxiv.org/abs/2612.42536) motivates separating readability
and use. [Knowing the Questions before the Exam](https://arxiv.org/abs/2612.25687)
motivates an early query hint and a misleading counterpart. See also the
[agent-memory survey](https://arxiv.org/abs/2512.13564). A bounded list
here implements a shift register with optional protected eviction. Do
not generalize its failures to trained recurrent architectures.

## Registration

Use Python 3.12.15 and psutil 7.2.2, one BLAS/OMP thread, Windows.
Development 77001–77006. Formal 77071–77090 inclusive, after freezing
this file, [fixtures](retrieval.py), [audit](audit.py), [meter](meter.py)
and [tests](../../tests/test_r77_retrieval.py). No training. Freeze the
primary policy even if a control looks better during development.

Each seed generates eight synthetic archives at 128 unrelated writes.
Each archive has twelve queries presented twice with identical topics,
intents, owners, times, source identities, root groups, trust badges,
versions, values and withdrawal histories. Swap one success and one
failure among live records per topic. Verify the complete live diff,
including its cardinality. For shadow both edits affect inapplicable
records. Count selections, decisions, lost actions, and **unedited**
applicable records displaced. No selector sees case names or labels.

For each query, the matched four-record budget requires four distinct
live, permission-checked references and four real 16-byte payloads, even
on a cache hit. Only byte zero carries information. Each record must
have matching owner, intent and topic and time strictly below its
semantic expiry to vote. Expired facts can be inspected. Withdrawing
permission removes the payload, header, posting and cached references,
and a version floor rejects stale writes. No attempt to delete source
events from the test harness. Other clean sources can store the same bit.

### Nine policies

- **staged** is primary. Look up topic postings and prioritize
  applicability, then a trust badge, then most recent accepted write.
- **scan** reproduces staged decisions and opened sets by scanning all
  live headers. **success** prioritizes success then recency before the
  applicability check. **count** prioritizes applicability, success and
  recency, matching staged's actual applicable count for every request.
- **after** and **naive** must open exactly staged's four references.
  After deduplication, after prefers the successful voters if there are
  at least two. Naive counts every applicable vote, dropping both the
  badge requirement and root deduplication.
- **recent** retains the last four references per topic for lookup.
  **hint** and **wrong_hint** first evict a record missing a signaled
  intent/owner pair. Only these two arms get early hints. Both hints
  omit time, IDs, success, answer and future evidence. The archive
  remains charged even if the bounded index can no longer retrieve it.

The common readout requires at least two trusted roots, latest selected
applicable vote per root, and a strict majority. The naive exception
requires at least two applicable records. Predict .25 or .75, otherwise
.50. A matching source or trust badge alone cannot identify the truth.

### Denominators and falsification

Each archive includes A–B–A distractors, sparse support, mismatched
owner or intent, revised stale evidence, copied sources, untrusted
sources, wrong trusted sources, informative success, withdrawal, no
match, indistinguishable worlds and shadow edits. Report every case.
The normative no-use set covers weak, withdrawn, absent and twins.
Count wrong actions separately even when use was allowed. In twins an
independent fair hidden bit has exactly the same visible archive under
both labels. Forced classification errs with probability .5 and fixed
dose Brier is .3125, against .25 for silence. Average over both outcomes,
exclude these cases from deterministic wrong counts and include
ambiguous actions in unsafe use.

Report support strata across both copies. Separately, count all live
four-record sets once per original request, weighting each applicable
subset by the possible distractor completions. Count correct actions
under the common readout with and without maximizing applicability.
This offline opportunity analysis has access to all values and known
outcomes. It is a feasibility bound, never a policy. Root-pair counts
are only necessary conditions and do not certify a correct decision
under compulsory full support.

Compute paired archive means over 24 requests before comparing policies.
Count worsened and improved archives, mean Brier difference and upper
5% of paired excess, using fractional mass at the boundary. Also report
every leave-one-case-out comparison. Preserve failures. Against each
non-scan alternative, require a lower mean, harmed count at most helped
count, nonpositive paired upper tail, zero primary unsafe use and no
increase in known wrong actions. Require independent reconstruction of
all candidate sets, applicable sets, voters, answers and Brier scores.
Any scan mismatch, payload mismatch, changed mark-blind retrieval or
trace mismatch invalidates the run. No population inference. Preliminary
development showed a reversal against count when removing informative
success. Do not use that omission as the main score.

## Timing and verification

Use two archives per seed, both success assignments, 0/128/1,024
unrelated writes each, all arms and three trials per load. Rotate the
nine fresh subprocesses by 0, 4 and 8 positions. This gives 81 workers
and 80 archive copies per formal worker. Count each archive once in
the accuracy sample, never add timing observations to the sample size.
Each copy includes one pre-withdrawal cache challenge, twelve final
cold reads and twelve hot reads. Check 100 actual payload reads and
1,600 bytes per copy. Independently replay final answers and check the
worker digest across all trials and loads.

Measure phase totals in ns per worker for build, updates, withdrawal,
cold and hot queries. The cache challenge, fixtures, diagnostics and
interpreter startup enter outer wall time. CPU is process time at
worker sampling. Report medians and distinguish peak working set from
the maximum post-read reachable store graph. Header visits count lists
traversed for selection, separate from payload checks, write-time hint
checks and cache hits. No monetary or total-cost equivalence follows
from payload equality. Strict process-cost superiority stays blocked.

```python
from research.round77 import retrieval as r, audit, meter

# Use r.DEV during development. Use r.FORMAL only after registration.
seeds = r.DEV
result = audit.report(seeds)
bill = meter.measure(seeds)
assert meter.verify(bill)
assert meter.check_traces(bill)
summary = meter.summary(bill)
```

The deterministic result should reproduce exactly on the locked
runtime. Process times and memory are measurements, not equality tests.
