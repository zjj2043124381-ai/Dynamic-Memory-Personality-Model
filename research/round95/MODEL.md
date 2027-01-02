# R95 | Frozen transfer of the two-screen model

**PARTIAL / BLOCKED.** This file documents the model and the independent
calculation before external scoring. It contains no target-country scores.

### Inputs and fitting

Use the [R75](../round75/PROTOCOL.md) development packets from Chile,
Finland and Japan only. Credit IEA and the participating systems for
[TIMSS 2019 grade 8](https://doi.org/10.58150/IEA_TIMSS_2019_G8).
Retain the original item, missing-value and scoring rules. R89 reconstruction
checks the family join against all 7,670 development pupils and 84,214
target responses. Never distribute the private development packet,
booklets, family identifiers, answer keys or pupil results.

The item map uses the union of both pinned item catalogs. Sort the 87
five-digit families lexically, and independently sort both the 20 projected
key tuples and the 20 normalized subject/content/cognitive triples. All
three IDs are zero-based. The subject is the first projected key coordinate.
The two alias indicators matter because multiple textual triples can share
a numerical code. All historical subparts of a family receive combined
weight one within a subject. None of the four IDs is a fitted item bias.

For each of the 43 target families remove R89's direct neighbors from
training labels, calibration labels and everyone's usable history.
The transitive graph is connected and does not support a stronger
independence claim. Retain the [R92](../round92/PROTOCOL.md) partition:
five R87 development school folds and a secondary split of the remaining
families. Within each focal family and fold g:

* g+3,g+4 modulo five fit the predictors. Use families with sorted
  positions 2 or 3 modulo four in the R92 SHA256 ordering.
* g+1 calibrates expected gain against a masked logistic prediction
  on family positions 0 modulo four. g+2 calibrates gain against
  equal-dose mismatched signs on positions 1 modulo four.
* Fold g is unused for training and calibration in this model.
  For an external school choose g by the first eight bytes of
  SHA256 of ASCII r95|COUNTRY|decimal_school, big endian modulo five.
  Use exactly this g on every target. Do not choose a favorable model
  after observing the outcome.
* As in R92, record the availability of each alias among other target
  families in the two fitting school folds. This admits metadata about
  the presence of purged neighbors, without using their correctness.

Each training pupil with eligible targets contributes weight one. The
three heads use the R92 six-variable within-subject ridge, eight-variable
masked logistic and ten-variable full logistic. Include an intercept,
subject, own smoothed historical deviation from .5, effective mass, and
the two interactions with subject. The masked logit adds the other
subject's mass and interaction. Full adds the other subject's centered
content and interaction. For n historical families with hit sum h use
(h-.5n)/(4+n) and n/(4+n). Penalize intercept by .01 and other coefficients
by 2. Clip the three probabilities to [.01,.99].

### Matching and permission boundary

R95 changes the matching pool from R92. Nobody has to answer the focal
target to be a donor. For each subject and masked history, form groups
within school by the other subject's exact family count and own count
at most four vs longer. Among nonzero content directions, rotate to the
next distinct person in hash order. The hash is only an ordering device.
A person with no peer has no permission. The original R75 development
packets contain only scored pupils. Calibration uses that entire available
school roster. For external scoring include both scored pupils and all
additional unscored roster members provided by the source. The model
never consults any peer's target answers, current or future targets, or
response count to find a donor. This remains a cohort-level comparator,
not a randomized intervention or single-person online deployment.

The direction is the sign of the other-subject content contribution to
the full logit, with an absolute logit dead zone of 1e-10. Use the
eight R92 cells defined by sign, absolute Full-minus-Neutral probability
gap at least .05, and disagreement with the centered own signal.
Calibration A requires improvement relative to no correction after fee.
Calibration B compares the same signed dose against the corresponding
donor direction with the same fee. For each state require at least eight
schools and two represented families, with the school-mean improvement
exceeding one descriptive standard error. Average first within person
and then equally across schools. No claim of finite-sample coverage.

| Arm | Prediction |
|---|---|
| double | Both screens, both aliases present, eligible donor and personal sign |
| matched | Identical recipient, slot and dose, use the donor's sign |
| own_pass | Screen A alone with the same support requirements |
| donor_pass | Screen B alone with the same support requirements |
| always | First two nonzero personal signs without screening or donor requirement |
| logit | Masked logistic origin |
| full | Full logistic prediction |
| own | Within-subject ridge |
| half | Equal mean of masked and full logistic predictions |

The five moving arms shift the masked logistic origin by .0019 for each
of their first two authorized slots, without refunds. Each active slot
incurs .00003 Brier. Other heads never charge movement fees. The .00766722
worst-case prefix bound applies only relative to the masked logistic
origin. Other risk, coverage and budget tests remain necessary.
Recognize that selecting an action already uses historical information.
A rejected action does not demonstrate lower retrieval cost.

### Interfaces and checks

* engine.development(folder, packets) returns the private development
  dictionary. It carries the R89 graph and scored development columns.
  engine.layout(folder, mode) returns the private catalog lookup.
* Test packets use schema r95-transfer-v1, stage test, country, rows
  and optional unscored. Scored rows have school, pupil hash, test,
  history, targets. Extra roster rows have school, hash, history only.
  Each event is [key, binary], where key contains the four integer
  coordinates family, subject, numeric alias, semantic alias.
* engine.fit(dev) returns the nine-arm model set. engine.fit(dev, arm)
  computes only necessary heads and calibration tables. The single-arm
  bytes must match engine.subset(models, arm). All nine comparisons
  agreed during development. The canonical development packet is
  2,989,849 bytes with SHA256
  0295dceb64f3081256ef8ebc5459d988d3f911f3850bc14210ba2bed88de76e0.
  The full model without trailing LF is 785,321 bytes with SHA256
  7189fd7091384f5252efb582e3d337db1e790f341ccb61ffc5ec67b0e8f19981.
* engine.forecast(data, model, arm) and engine.actions return aligned
  lists per person, per target. Both accept [key] with answers removed.
  actions returns signed -1, 0, 1 movements. engine.losses returns raw
  uncharged mean Brier per person. Add the person's movement fees divided
  by target count separately. Compare all eligible people equally.
* The R66 process meter uses engine as its module and the R54 worker.
  The training packet decodes all development inputs. Each requested
  arm fits only its required coefficients and flags. Runtime comparisons
  include this common decoding, no additional claim about preprocessing.
* replay.refit(dev, models) independently solves 645 regressions in 215
  cells and verifies 3,440 flags, support and model layouts. Largest
  coefficient disagreement was 2.10e-13 or less in development.
  replay.check(data, models) uses a separate scalar implementation of
  cohort rotation, history masking, signed actions, forecasts and raw
  losses. It returns aggregates. Shared elements include verified input
  packets, the R89 graph and secondary R92 feature/audit primitives.

~~~sh
python -B -m unittest discover -s tests -p 'test_r95_model.py' -q
~~~
