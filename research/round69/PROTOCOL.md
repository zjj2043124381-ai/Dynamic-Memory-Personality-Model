# R69 | Memory capacity, precision and valid use under increasing distraction

**PARTIAL / BLOCKED**. Fully synthetic mechanism audit. No new human
participants, no neural-network reproduction and no claim about durable
disk sanitization. The coding fixtures, scoring, budget, formal seeds and
stop criteria are locked together before running the fresh holdout.

## Why separate finding a memory from using it?

[LongMemEval](https://arxiv.org/abs/2410.10813) motivates tests of
updates and abstention. [Engram](https://arxiv.org/abs/2601.07372)
motivates indexed recall. [SparseMem](https://arxiv.org/abs/2612.47959)
motivates sparse evidence and structural links. [Decision instability
under consolidation](https://arxiv.org/abs/2612.49782) motivates per-case
comparison. [TCAL](https://arxiv.org/abs/2612.50226) motivates separating
topical relevance from applicability. A full index match need not be the
desired episode, reliable, current or authorized. The recurrent baseline
here is bounded leaky state with source checks, not Titans or a trained
Gated DeltaNet.

## Freeze

Python 3.12.15, NumPy 2.5.4 and psutil 7.2.2 on Windows. BLAS/OMP one
thread. Development seeds 69001 and 69002 only. Formal seeds 69071, 69072,
69073. Each seed contains sixteen synthetic profiles with seventeen
requests per profile. Replay the same base histories with 0, 256 or
2,048 added writes per stream. Pair by profile, not by individual query,
and do not add people across loads or arms. Different roles and case
frequencies are chosen by design. No population inference.

All six arms see identical per-load wire data, never the separate scoring key.
The primary three-level mutable index uses alias, topic and context. Compare
a bounded leaky state, static frequency table, one- and two-level indices,
and exhaustive live-header scan. Same underlying archive permissions,
eight references, eight permission checks and at most eight payloads per
query. An overflowing leaf must abstain, not inspect an extra payload.
Scanning all headers is intentionally an unbounded-work reference.
Preserve version, expiry, tombstones, repeated writes, denials, re-consent,
interleaved A–B–A, incorrect ownership, and common-mode evidence errors.
Permission checks are redone at every query. Every vote must be from an
eligible distinct source, with at least two votes and a strict majority to
act. A source identity is not evidence of independent origin.

Primary outcomes are full valid source recovery on A–B–A, correct use over
actionable requests, wrong and inapplicable uses, Brier on all requests,
people worse than neutral and the fractional worst 5% of paired excess.
Act at .25 or .75, neutral .50. One score unit equals 1/16 Brier. The
observed outcome is noisy by construction, so scoring correctness differs
from intended memory identity. Independently recover every vote and loss.
A study fails on any unverified vote, altered output or archive mismatch.

## Runtime and decision

Use the [meter](meter.py) with this registration commit as lock identity.
Each of 54 fresh processes receives the public wires of all three formal seeds
for one load, arm and trial. Trial starts at positions 0, 4, 2 in the order
three/fast/frequency/one/scan/two. Record wall and CPU time, load and return
bytes, working memory, reference and payload counts, and instrumented build,
write, withdrawal, lookup, authorization, decision. Recompute complete
charges using R41/R50 prices, caps, paired run charges and CPU medians.
Retain timer granularity, even zero readings, and separately report the
stronger all-CPU-pairs check. Worker input creation and offline audit are
excluded. No timing substitutions or fitted-model training. This is one
stream lifecycle test, not a two-phase human training bill.

Require the three-level and full scanner to have identical decisions and
vote sets and non-increasing measured process cost against it. Against
each cheaper representation require strict Brier improvement, no more
errors plus substitutions, no larger harmed count or upper paired loss
tail versus silence and a process pass. Require complete valid A–B–A
recovery and zero unintended substitutions for a safe-use claim.
A gate must pass under every load. Show failures separately even if fewer
metadata visits are needed. A failed safety gate cannot be waived by
matching or beating scan accuracy.
