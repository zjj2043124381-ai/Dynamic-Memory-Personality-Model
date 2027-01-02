# R70 | Value of independent evidence and conditional verification

**PARTIAL / BLOCKED** · Synthetic only, pre-outcome registration with executable freeze.

[R69](../round69/PROTOCOL.md) found that a correctly addressed record could
still yield an inappropriate answer. Here we isolate the value of root
attribution, context and verification before memory changes a decision.
The following mechanisms and their analytic expectations have already been
examined in development. This evaluates new stochastic realizations of those
assumptions. This is not new empirical evidence about human learners.

## Design and common resources

Use Python 3.12.15. Development seeds 70001, 70002, 70003, total 36
independent underlying profiles. Locked fresh seeds 70071 through 70080
inclusive, twelve underlying profiles each, all eight conditions on each.
Every condition uses the same base draws for its paired comparisons.
Each profile has six waves of four simultaneous questions each. Each wave
opens 20 attributed candidate votes in total, purchases one verification
bit, and takes two actions at dose 1/1600 around .5. The same action slots
are assigned in advance for all except rank. Unverified arms receive but
mask the signal. Every method gets 120 payload reads, six checks and
12 signed actions across 24 requests. Each worst-case cumulative excess
over .5 is bounded by 12×1601/1600² before fees. Do not describe matched
counts as equal CPU, memory or actual lifetime cost.

Run the eight [fixed policies](evidence.py) on independent, weak-copy,
strong-copy, wrong-scope, late-revision, hidden-copy, uninformative-signal
and inverted-signal cases. Cases never enter the decision API. Compare raw
votes, deduplicated roots, scope rules, joint guards, verified joint,
latest arrival, own-response echo and a separate ranking control. Record
the exact observation-based and latent-target contrasts. All forecasts
are made before scoring. The analytic table is derived from the same
generator and carries no empirical validation weight.

## Falsification

Use the eight named pairs in the executable. The primary comparison is
verified versus joint on exactly the same slots. Require a strictly lower
mean observed loss, no increase in harmed fraction or absolute paired
worst 5% versus half, and no more harmed than helped within the pair, in
every scenario. Any failed scenario falsifies universal benefit. The
secondary check joint versus votes uses the same conditions. Preserve
ties and all opposing regimes. Show the no-increase tail check from the
two absolute marginal tails, distinct from the tail of paired excess.
Compare the observed mean with the independent finite expectation in
[oracle.py](oracle.py), where available. Report differences without
selecting successful seeds. Quantify uncertainty by 2,000 resamples of
whole coupled base profiles, seed 70091, preserving all eight conditions
and every observation within a profile. The whole-profile resampling is
descriptive. These bounds and the exact counterexamples do not create a
transfer, clinical or safety claim.

## Sources

[Applicability](https://arxiv.org/abs/2612.10557), [bloc quality and source
dependence](https://arxiv.org/abs/2611.04805), [verification costs](https://arxiv.org/abs/2611.36401)
and [consolidation instability](https://arxiv.org/abs/2612.49782) motivate
the probes. All numerical event probabilities and prices belong to this
simulator only. No fitted neural system is reproduced.
