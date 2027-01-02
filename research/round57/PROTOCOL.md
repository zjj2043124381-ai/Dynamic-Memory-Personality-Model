# R57 | Does memory deserve a correction budget?

**PARTIAL / BLOCKED.** Register before fitting or scoring. Metadata inspection
covered file layout, IDs, timestamps, padding, repeated clocks and sequence
support. No independent custodian. Freeze code, fitted parameters and this
revision before opening the test responses.

## External transfer and support

Use the [XES3G5M question-level release](https://github.com/ai4ed/XES3G5M)
([NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/67fc628f17c2ad53621fb961c6bafcaf-Paper-Datasets_and_Benchmarks.pdf)).
Archive SHA256 62d145bd995248f78726a0b6ab69612cf418e3118d0fe01bfe6f4c61b5072f73.
Do not export responses, questions, IDs or individual scores. This is a new
platform for this project. It provides no school identifiers. Evaluation is a
within-platform person and item holdout, without proof of independent schools,
equivalent content exclusion or independent sources.

Train on the official train_valid_sequences_quelevel.csv, even item IDs only.
Order distinct integer user IDs by SHA256 of ASCII R57| followed by the ID,
take 1,024 to fit and the next 1,024 to calibrate. Use all eligible students
in official test_quelevel.csv, odd item IDs only. Enforce no shared users.
Use neither overlapping window files nor expanded KC rows. Ignore padding
and nonpositive timestamps. Within each retained timestamp use the smallest
numeric item ID and then earliest physical occurrence. First 40 retained
times per person in chronological order, require at least two. Use the
smallest coded KC on that question as a conservative grouping proxy. Index
input by retained order. No identity predictor, future length or same-clock
feedback. Assume correctness available before next retained timestamp, since
only start times are available. Short prefixes do not establish transfer to
students who actually stop early. Report both counts.

## Predictions and permission

W uses (1 + last five correct)/(3 + number in window). Protect the first two
forecasts exactly, including fees. Later, require at least three distinct KC
groups already written. Keep the latest result per group, replacing rather
than accumulating same-group evidence. Fuse the prior-smoothed global
group mean with available local evidence. Learn prior on fit people only.
Compare to W, the unconstrained source model, equal source/window fusion,
exponential .25, fitted logistic regression and full-information tabular Q
choosing among those five. All see the same events. No test tuning.

Evaluate the signed correction toward the source model. Calibration estimates
both the current gain and the sum of gains over the current and next two
decisions of a virtual constant-direction .004 policy vs W. Future outcomes
are labels on calibration only. Missing future terms contribute zero. Windows
evolve on observed feedback. Store expected positive gain mass, probability
of loss and conditional magnitude for each horizon. Use shrinkage toward the
same direction's pooled moments. Require both net estimates to clear the
5 micro-Brier probe fee before moving. Every materialized estimate pays it.
Every executed movement costs 25 micro-Brier. The policy reconsiders after
one step. A three-step shadow is a valuation target, not an observed effect
of an intervention on a student.

Before any probe require room for the entire signed step including both fees
under either binary answer. The cumulative per-person excess over W may not
exceed .008 at any prefix. Replenish only from settled gains. Never charge
a rejected pre-screen. Show short and overall harms, worst prefix, action
coverage, both directions, and internal price vs measured cost separately.
No safety claim against other baselines. Compare immediate-only permission,
question or observation counts instead of KC diversity, no account, and
marginal cost of eligibility. Diagnose repeated evidence using synthetic
copy, correction, false correction and independent information. Do not
interpret repeated practice as an observed revision.

## Frozen gates

Co-primary panels: all predictions from observation 2 onward and the first
eight predictions per person. Also report the first two and later periods.
Aggregate within learner then equally across learners. Run R49 simultaneous
one-sided 95% upper bounds across all six references and four charged
endpoints per panel, 2,000 whole-person resamples (seeds 57001/57002).
Even and odd test UID strata check stability, not independent schools.
Require raw improvement, upper mean <0, upper worst 5% marginal CVaR gap
<=.001, paired upper worst 5% <=.01, upper harmed fraction <.50, no increase
in maximum, improvement in both strata and after dropping any individual.
Require both signs, 5% recipient coverage, exact cold protection and zero
prefix breaches. Common items may correlate participants, so resampling
does not certify transfer to other item populations.

R50 two-phase process meter. Six references, three rotations each for service
and fitting plus service. Require all resource caps, every paired bill and
median CPU no higher in either phase. Use no padding or dummy fits.
Preprocessing, upstream collection and platform overhead outside worker bills
remain unresolved. Any failed gate blocks superiority. Distinguish exploratory
adaptations and negative findings. No causal, personality or release claim.
