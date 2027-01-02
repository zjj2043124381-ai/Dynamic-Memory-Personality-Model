# R64 | Open-set memory access, source-held-out synthetic preregistration

**PARTIAL / BLOCKED.** An engineering stress test of candidate generation and
abstention. The outcome is simulated. It does not measure human memory,
understanding of natural language, physical erasure or causal intervention.

## Locked inputs and failure conditions

Development uses seeds 64001 and 64002 only. Fresh seeds 64071, 64072 and
64073 have separate source namespaces, alias vocabularies and observations.
No development records or fitted parameters are transferred. Each seed has
32 synthetic profiles with 12 requests each. Compare random interference
(2,048 unrelated sources) and its paired clustered variant (three extra
prefix matches per clean request). Never pool the two variants as independent
replications. Run all cells, including failed checks. Thresholds below are
descriptive gates on pooled profiles at each load, without a significance
or deployment claim.

Each profile has six useful requests (clean, unseen alias, wrong alias
pointing to a live foil, ambiguous same-descriptor twin, a second clean read,
an updated fact), plus absent, lookalike unknown, revoked with a surviving
substitute, expired with substitute, forbidden and truly ambiguous requests.
Draw order independently per profile and conceal group and intended key.
Within an archive all keys are independently shuffled. Each source has
five 32-way searchable attributes, one extra eight-way context attribute
and one bit. High-trust useful labels agree with the intended bit with
probability 7/8. Other labels are fair coins. Forecast .75 or .25 for an
accessed bit and .5 on refusal. Context is a synthetic observation, not a
source identifier, a truth label or an external human verifier.

## Three stores and decisions

1. Keep a latest-record archive with version floors, authorization, expiry
   and revocation. Ignore exact retries and delayed old revisions. Replay
   versions after withdrawal and invalidate cached candidates after writes.
2. Maintain triple postings. Use 012, 034, 134. Charge 3 head probes and at
   most 5 posting entries including duplicates. Materialize at most five
   scored identities, refuse overflow. A 16-query FIFO caches candidates,
   never payloads. Compare disabled caching and a 1-slot sensitivity control.
3. Require authorized live winners with at least four matching attributes and
   unique lead. Silent uses the gate alone. An active check filters plausible
   records by a noisy additional context observation before this decision.
   Given a source, the independent sensor agrees with its context with
   probability 7/8, otherwise selects one of seven other values. An unknown
   or ambiguous request gets an independent uniform observation. Repeated
   evidence copies a visible descriptor and adds no independent constraint.
   No updates use the answer to the question being predicted.

Compare silent, always refuse, targeted duplicate, targeted independent
and uniform independent. For each active arm allocate exactly three
purchases per profile from the same twelve-query batch, no replacements.
Use only observable uncertainty before outcomes: prioritize ties, small
positive margins, then clean winners. Ineligible or overflow cases rank
last. Break ties and choose the uniform control by seeded permutations.
This is an offline allocation within a known batch. All arms have the same
upper bound on posting probes and one payload per request. Do not imply
that unused capacity, different numbers of reads or machine times are equal.
Charge .01 Brier per purchase and .001 per payload actually used, retained
in addition to full-denominator raw losses. Report probe counts and actual
receipts separately.

## Judgement

Primary comparison is targeted independent versus targeted duplicate,
uniform independent and silent. At each load require strictly lower mean
charged loss and strictly fewer misuses than each comparator, no worse
worst 5% fractional mean of paired profile excess loss versus refusal,
at least 90% of silent correct uses, at least 50% useful recall, no
unauthorized reads and exactly three purchases per active profile. Also
report per-reference harmed profiles, selective error, absolute worst
profile loss, unknown substitutions and collision refusals. Counts and
gates must not be interpreted as joint statistical inference. Identical
observable evidence with incompatible targets is an irreducible control.

Use timing seed 64071, clustered load. Rotate four variants over four
positions (silent, targeted independent, targeted independent with no
cache and with one slot). Separate real wall and CPU clocks for build,
update, withdrawal and batch lookup/decision. Measure peak Python traced
bytes in a separate untimed pass. Include replay digests, logical work and
retained archive/index estimates. Exclude input construction, outputs
serialization and process startup. Offline checks replay outcomes and
validate receipts, not historical time or host identity. Strict total
resource parity remains blocked.
