# R89 | Does a personal correction survive a crossed holdout?

**PARTIAL / BLOCKED.** Retrospective development on the three already scored
[R75](../round75/PROTOCOL.md) panels. No prospective or external validation.
Credit IEA and the participating systems,
[TIMSS 2019 grade 8](https://doi.org/10.58150/IEA_TIMSS_2019_G8).
The R75 data and use restrictions apply unchanged. Only aggregate output
is public. This exercise separates transferable student evidence, form
identity, calibration transfer and action selection.

## What was crossed

Reopen the three pinned SAS files locally. Rebuild both item maps twice.
Check the entire anonymous sequence of retained observations against R75.
Numeric families cannot be recovered reliably from anonymous aliases.
Use R75's item-family split, exclusions, valid responses and pupil
denominators. 7,670 pupils across 458 schools, 86,455 historical responses
and 84,214 scored queries. 44 history and 43 target numeric families.
[Continual knowledge tracing](https://arxiv.org/abs/2612.14457) motivates
recording when a key is available. [Evaluation pitfalls](https://arxiv.org/abs/2108.02497)
motivate auditing correlated units and all fitted transformations.

Use R87's five folds of country-qualified schools. For each target family
and school fold, all training pupils come from the other folds and all
training labels come from other families. Every scored response appears
in exactly one held cell. Use a fresh model in each of 215 cells per
branch. No Italian pretraining. The original Italian numeric vocabulary
supplies a descriptive support flag only. Within each training cell a
pupil with remaining labels has mass one. No forecast sees its own test
answers, future response count, pupil ID, school, system or survey weight.

* **Family** excludes the entire five-digit family, including subparts
  and form variants. It retains other items that may share an alias.
* **Purged** additionally removes all direct neighboring families from
  fit targets, fit histories and evaluation histories. Union metadata
  across electronic and paper maps. Links include equal projected key,
  equal normalized subject/content/cognitive alias, same subject and block
  name, same subject/content/topic area, same four-digit prefix, or
  token-set Dice similarity at least .8 on public workbook labels.
  The latter did not add edges here. Labels are short descriptions.
  Absence of a link does not certify independent wording. Numeric
  proximity can overexclude unrelated questions.
* After the second exclusion, each cell retains 24–38 training target
  families, 6,054–6,205 pupils and 361–370 schools. Both fitted fine-alias
  supports are zero on the held queries. The exclusions themselves use
  metadata for the focal family. This is a validation design, not an
  online retrieval feature.
* Six of twenty projected numerical aliases refer to multiple normalized
  text triples across the two catalogs. Twenty-five numeric families have
  multiple projected aliases across forms or subparts. Three have multiple
  text triples. A shared numeric alias does not uniquely identify content.
  Broad links yield a single 87-family connected component. Enforcing
  transitive closure would remove the entire training set. That stronger
  claim is **BLOCKED**. No inference about semantic independence follows.

## Signals and controls

For each pupil and subject reduce answers within a retained historical
family to one mean. With family count n and sum h, use (h-.5n)/(4+n)
and n/(4+n). Fit a ridge regression of y-.5 with intercept, subject,
signals and subject interactions. Ridge .01 for the intercept and 2
otherwise. Clip probabilities to [.01,.99].

* Own uses same-subject signal and amount. Amount adds the other
  subject's amount only. Direct adds its centered answers. Each refits
  all coefficients. Half averages Amount and Direct. Opposite reflects
  Direct about Amount and clips. Compare an additional numeric or textual
  intercept in the Family branch. The Purged branch fits no alias effects.
* Neutral fixes all Direct coefficients and erases only the other
  subject's centered answers. Up/down totals use this common origin
  and sum across events. Other comparisons aggregate a mean per person
  before averaging across people.
* Donor exchanges the cross-subject signal cyclically within held school,
  held family, target subject, same exact count of other subject families
  and own family count at most four vs longer. Keep each pupil's original
  same-subject history. If no other pupil qualifies, leave the signal
  untouched. Report overlap separately. Cohort composition and booklet
  assignments may still confound this diagnostic.
* Exact support refers to the OTHER families available in the Family fit,
  even when evaluating Purged predictions. The Italian support flag has
  a different denominator. Score both. As a post hoc diagnostic, use
  Amount whenever the Family fit lacked either alias, and Direct otherwise.
  This uses the original training support metadata and cannot be counted
  as a fully purged policy.
* Compare mean, harmed and helped counts, fractional upper 5% of paired
  loss differences, difference of marginal upper tails, maximum, and
  delete-one-school sensitivity holding predictions fixed. In strata also
  remove each whole family and recompute eligible personal means. Omit
  small score cells and their complements. No population survey inference,
  multiplicity control, or inference from item order is attempted.

## Cost-matched negative controls

Use the first available target for each person by workbook order. At
positive other-subject support and nonzero Direct minus Neutral, consider
one signed .002 shift from Neutral with cost .00003 Brier. Match batches
on school, direction, subject, own support at most four vs longer and both
Family support indicators. These indicators and batch sizes are offline
audit inputs. Take floor(batch size / 2) actions with each of four policies.
Use predicted Brier improvement .004 times absolute Direct minus Neutral,
less .002 squared and fee. Compare predicted wrong-direction probability,
a deterministic hash ordering of the roster index, and the exact expected
loss under uniform assignment. All actions share the same dose, fee and
first-slot deadline. No outcome sets selection. The tails of uniform
expected individual losses differ from a realized randomized tail.
Neither observed runtime cost nor safety superiority is established.
The two branches have distinct candidate sets. Compare within branch.

## Results and attempted falsification

| Mean pupil Brier | Family | Purged |
|---|---:|---:|
| Own | .232157 | .244142 |
| Amount | .232443 | .247216 |
| Direct | .229450 | .240401 |
| Half | .230146 | .242754 |
| Opposite | .241835 | .262466 |
| Neutral | .233142 | .247300 |
| Donor | .232764 | .245510 |

With Family exclusion alone the extra numeric and text intercepts yield
.234250 and .236982. Purged Direct improves over Amount by .006815 but
hurts 2,949 people. Its paired upper tail is +.043455. Improvement persists
after deleting any single school. Matched personal evidence also improves
over Donor by .006087 on the 70,006 supported events, averaging within
the 6,997 supported pupils first.

**Mismatch matters.** On 78,637 queries with both Family aliases supported,
Purged Direct gains .007772 over Amount. On the other 5,577 queries
covering 3,734 people it loses .009151 over Amount, loses .015963 over
Neutral, yet beats Donor by .002348. The adverse comparison with Amount
survives all 455 school deletions and each family deletion. Only three
target families support this adverse stratum. Wider replication is needed.
Using the post hoc support backoff improves over always using Direct
by .000507 in Purged, still hurting 1,569 people relative to Direct.
It is possible for one's personal evidence to be more useful than a
peer's without improving over the choice to withhold it.

Under the fixed quota the Family branch uses 3,255 movements and loses
2.74 micro-Brier against uniform. The Purged branch uses 3,518 movements
with fee sum .10554 and improves 50.62 micro-Brier against uniform and
48.40 against predicted wrong-direction ranking. The latter comparison
still harms 1,495 and helps 1,261. The two comparisons against uniform
retain opposite signs under every school deletion. Full adaptation
and fixed-quota selection have different origins and denominators.

## Reproduce

Use R75's local input directory and private packet directory. The code
opens only the three R75 SAS files, their packets, training vocabulary
and pinned metadata. No per-person output or model files are written.

~~~sh
python -B -m unittest discover -s tests -p 'test_r89*.py' -q
python -B -m research.round89.audit .. ../r75
~~~

The secondary implementation uses collapsed family means, square-root
weights and Cholesky solves. It shares the verified inputs and graph and
checks the three primary refits in each branch. 505,284 checks, maximum
absolute difference below 9e-14. The additional aliases, donor and
budget diagnostics have synthetic checks only. New countries, a genuinely
independent item bank, timing and strict cost comparison remain blocked.
