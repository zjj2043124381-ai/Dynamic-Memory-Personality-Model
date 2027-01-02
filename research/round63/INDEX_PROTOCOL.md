# R63 | Unknown-key synthetic retrieval and decision protocol

**PARTIAL / BLOCKED.** Before scoring the main seeds. Exploratory engineering
control, apart from human school validation. No neural model performance or
semantic understanding claim.

Three seeds (63031, 63032, 63033), 0, 256, 4096 additional distractors by
prefix. 160 probes per seed per load. Ten equal groups of 16 cover complete
features, known aliases, partial observation, close collisions, similar
irrelevant sources, low-trust facts, absent keys, intentional ambiguity,
forbidden access, and withdrawal with an old write replayed. Five discrete
attributes. No source ID, version or outcome in the query. Match counts
after alias normalization, internally ascending ID on ties. Keep the same
version floor across arms. Ignore stale messages and exact retries. Enforce
authorization, applicability and revocation even without a utility gate.

Use exhaustive search for reference only. Compare sparse postings, a single
hash slot and last-eight state. Budget arms score at most eight candidates and
read at most one payload. Index traversal, construction and updates are not
free. With the gate off, use the first choice subject to hard limits. With it
on, require source trust, at least three matches covering at least 75 percent
of the visible attributes and a lead of at least one match. Lock the code
before release. Do not choose a winner by dropping failed cells.

The first five groups are high trust. Low-trust records are retrievable but
less useful. Unknown and ambiguous requests lack a unique answer. Outcomes
for high and low trust agree with the stored bit at rates 7/8 and 1/4 in the
generator. A used bit gives .75 or .25, abstention .5. Score the full Brier
denominator, reported separately from recall of usable records, candidate
recall, top choice accuracy, refusals, inadmissible use and errors.
Primary descriptive contrasts per load are sparse gated versus ungated,
single-slot gated and recent gated. Timing uses seed 63031, four rotations
per load and method. Verify correctness on each run, record build, update,
withdrawal, lookup, use and retained object memory separately. Synthetic
hardware timings do not certify R63 human process cost parity.
