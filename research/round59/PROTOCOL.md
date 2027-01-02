# R59 | When should a correction stop and earn permission again?

**PARTIAL / BLOCKED**. Register before fitting or extracting test scores.
Only documentation, layout, counts, missingness, keys and hashes inspected.
Self custody. Freeze executable, fees, analysis and parameters before test.
No change to primary rules after scoring.

## Transfer

[NCES ECLS-K K–8 public child catalog](https://nces.ed.gov/ecls/dataproducts.asp)
and [layout](https://nces.ed.gov/ecls/data/ECLSK_Kto8_child_SPSS.sps).
Keep the five Childk8p.z01–z05 files with original names and rename
Childk8p.zip to k8.zip, outside the repository. In order their SHA-256 digests are

    9cf70c0684b39474f092d7cc0df241af989535eeb7305f0e883abbd79a4f8e92
    792866be9375d28f0dbdcb8d258f013355a6f7b435ffb39f1d76d1597cf16441
    f769fb1685d893239c3ad96595ede0cf8493f183db0620239dbf5f0eab876c98
    334cb3957552350a0a4c23e9bf3a76bcf4a88cfde2051c607a348bd3a570ee7f
    02447a794637d997bd5370385f8ad080a6ec97a8fa8b08e100a709b97422d227
    f7cd3a0e2700ef43d2b315a448098c61c75b306d4063c2eb2c90f2d2717c026c

Take CHILDID's four-digit sampling school s (1–9989). Keep waves 1–7
with Sx_ID identical to s and positive CxR4MTSC, in order, no imputation.
Require at least two. No theta fields ([erratum](https://nces.ed.gov/pubs2010/2010052.pdf)).
First byte SHA256 of ASCII R59| followed by the four digits modulo five:
0,1 fit, 2 calibration, 3,4 untouched test. Order people as in archive.
All test students and the subset with only 2 or 3 qualifying waves are
co-primary. Also report long and first predictions. Duration never a feature.
This is observed short support, potentially driven by transfers or survey design.
Conditional on next measurement, predict T >= 50 using only prior math scores,
survey waves and target wave. Release each score after its forecast. School,
future availability, other pupils and demographics are forbidden features.
Retrospective transfer among schools, no claim of a prospective time split,
distinct items, actual feedback timestamps, national inference or educational effects.

## Decision and attribution

Fit a regularized interaction model of stable level, recent evidence, elapsed
time and measurement depth. Competitors use the same past score stream:
multivariable logistic regression, calibrated last-two window, exponential
trace, equal fusion of logit and window, and a dynamic full-feedback expert
learner. Treat the new base as the sixth comparator. Fit parameters on fit
schools. Learn the correction direction from shrunk base residuals in disjoint
calibration schools, downweighting frequent pupils. Consider the first prediction
immediately with reduced dose. Require positive estimated net gain. While
active stop on conflicting direction or insufficient evidence or risk.
After at least one unmodified forecast require a new supporting outcome to
re-enter. Keep writing observed scores when inactive. Test no re-entry, forced
one-step exit, continuous unrestricted reselection (same safety), and base-only
risk as diagnostic counterfactual full paths. Recompute account states.

Pay 30 micro-Brier per move, no simulated fee for abstention with the compiled
rule. Charge all lookup, including refusals, in the process bill. Try .004,
.002 and .001 in descending order, ceiling .002 on first prediction. Before any
move require signed cumulative excess including fees under BOTH binary outcomes
<= .008 versus each of base, logit and window. No borrowing from future recovery.
If none qualifies always return the base. Only the base has an unconditional
prefix guarantee. Track infeasibility, comparator overruns on fallback and
coverage explicitly. A breach against any of the three blocks a joint safety win.
Compare even a clairvoyant zero-fee version of the bounded predictor with
the references as a feasibility check on calibration and test.

## Failure rules

Inherit [R58](../round58/PROTOCOL.md) performance and process criteria without
loosening. Equal-person mean of within-person averages. R49 whole-school
bootstrap 2,000 draws with seeds 59001/59002 across six contrasts and four
metrics simultaneously per panel. Use even/odd school ID parity for stability.
Require raw improvement, charged upper mean gap <0, upper marginal worst 5%
difference <=.001, upper paired worst 5% <=.01, upper harm rate <.50, maximum
no worse, both parity means and every leave-one-school-out mean improving.
Two directions and >=5% moved coverage in each panel. Require all safety gates.
R50 billing, three rotated fresh-process pairs for serving and refit plus
serving, all resource caps and every paired price and median CPU no higher
on both. No claim about upstream costs or isolated short-panel serving.
No release if any gate fails. Only code, aggregate statistics and digests.
