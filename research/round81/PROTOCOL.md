# R81 | Is the school really the helpful piece of memory?

**PARTIAL / BLOCKED** · Target systems not yet scored. Conditional on an
intake roster and prior subject answers, predict masked target answers.
No causal peer effect, universal personal-risk guarantee, representative
estimate or longitudinal claim.

## Input and access

Credit [IEA TIMSS 2019](https://doi.org/10.58150/IEA_TIMSS_2019_G8)
and the participating systems. Reuse [R75's workbook pins and whole
numeric-family split](../round75/PROTOCOL.md). Paper p or electronic e.
The sampled grades from IDGRADE are 8 in Australia and Türkiye and
9 in [Norway](https://timssandpirls.bc.edu/timss2019/encyclopedia/pdf/Norway.pdf).
Country ID, complete roster, school count, zones, mode and bsa member
SHA256 are below. Only metadata, grade, response presence and schema
were checked in these files. New people and sampled schools in this
series, **not** a new bank, a verified cross-file person deduplication,
or a later cohort. The same 2019 questions also occur in R75/R78.

```
AUS 36 9060 284 75 p 57678003d65436a2d57215dece5426fa969ab0b7405f75f1d5d546bfcc135858
TUR 792 4077 181 75 e d20ed7ff80b7a715dd05e4e7196f6160be841a63a536ff35388006f13b55371d
NOR 578 4575 157 75 e 8ec4d7c69e1a40dbd29c44fda0612236f48be7e6e5fd03c632342c16e7a184f8
```

The [paired projection](source.py) rechecks every history with a
column-first pass. Include everyone's permitted responses whether or not
a target exists. Check a census of all school/pupil pairs independent of
scoring. Score only valid answers as in R75. Bind the peer index at this
snapshot. The focal pupil contributes no votes to their own peers.
Never use target availability, target answers or future identifiers for
peer selection. The anonymous code is only a join key. School codes are
group labels. The wrong-school controls rotate schools in hash order.
The analyst can derive query exposure from a pupil's valid items. Do
not infer behavioral chronology or school membership prior to enrollment.

## Frozen comparisons

[Peer-informed recalibration](https://arxiv.org/abs/2612.17188) motivates
a within-school test against deliberately misassigned history.
[Answer-path auditing](https://arxiv.org/abs/2612.48888) motivates census
and target-flip tests. The source papers do not validate this estimator.
[Development failure cases](DEVELOPMENT.md) on R75 are known. In particular
the same support matched to evidence outside the school can do as well
or better. Preserve that comparison.

Use all 17 [heads](context.py) and the [independent refit](replay.py).
Fit only the 2,614 R68 Italian pupils, no evaluation labels. Model table
digest, canonical encoding without LF:
`f9bbac55478f18626ee728e8523617b23ea4ce9b67df2b1ca097812350b66614`.

Primary **raw_mixed** adds to the original R75 logit an increment from
matching peers. A peer voting on exactly the key supplies its key
residual rather than another subject vote. The remaining subject peers
supply at most one subject-level residual each. More distinct personal
keys reduce the dose. For n subject peers and u personal keys within
subject, use 4 times the combined sum divided by (4+u)(8+n), cap movement
at .05, clip to [.01,.99]. Distinct anonymous people may remain dependent.
The separate raw_route additionally requires ≥3 and ≥4 votes with both
disjoint group sums above .5 in absolute value and agreeing signs.
Compare exact-key-only, subject, controls with different intercepts, original
logit and its centered alternative, rotated schools, pooled-other-person
and pooled-other-school, as well as fixed-support foreign means.

## Checks before a claim

1. Use R66 common simultaneous bounds (2,000 draws per panel, seeds
   AUS 81001, TUR 81002, NOR 81003) and [R75 thresholds](../round75/PROTOCOL.md)
   for all 16 comparisons. Require no .008 cumulative breach at any prefix
   vs logit, logit_center and personal, independently replayed. R66 short
   guard vs those three, raw_pool and raw_elsewhere, including nonempty
   support. Also require this guard against logit on queried conflicting
   history aliases. All evaluation and replication arms must agree to
   1e-10 on fits and 1e-12 on scores. The score on every item must be
   unchanged when the scored labels are hidden or reversed.
2. To claim school-specific help require strict mean superiority to
   raw_sham, raw_pool and raw_elsewhere with all prior predictive checks.
   Keep the plug-in foreign control at each pupil's actual counts. Require
   full support, strict negative excess, harm probability at most .5 and
   paired upper 5% excess at most .01 for this further contrast. This
   falsifier does not match the actual directions or sizes of movements.
3. Use the complete [R66 meter](../round66/meter.py) and R75 runtime,
   starts 0/4/8, 17 heads × two phases × three trials per panel, billing
   all score-producing peer index builds. All heads receive the complete
   packet. Plain regression could be cheaper with a specialized file,
   which is outside this common-input experiment. No timing substitution.
   Report the result of omitting nonresponders as a negative control.
   Each comparator must clear prediction, safety, mechanism and process
   checks in all three panels. Retain any failed test. No full-lifecycle
   equivalence.
4. School deletion, parity, job costs and survey-weight diagnostics are
   conditional on the frozen peer roster. They do not include propagation
   when shared indexes change. A secondary audit can rebuild the index
   without changing this result. Report own and other-school support
   separately. Small subpanels under ten people and their complements
   have scores suppressed after gate computation. Efficacy is estimated
   within each school system. No pooling of these decisions into one win.

Publish this plan and the estimator before fitting the registration-bound
packet. Commit the executable checks and lock before projecting target
labels. No person-level artifacts leave the private evaluation directory.
