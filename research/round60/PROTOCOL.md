# R60 | When is it safe to move again?

**PARTIAL / BLOCKED**. Prospective analysis lock within a retrospective dataset.
Registered before fitting or decoding outcomes. Inspected public layout, IDs,
flags, wave support and checksums. No independent custodian. Commit code and
fitted lock before generating test predictions. Never publish record-level data.

## Separate cohort and schools

Use NCES [ECLS-K:2011](https://nces.ed.gov/ecls/dataproducts.asp), NCES 2019-050,
not the R59 kindergarten cohort. Keep [ChildK5p.zip](https://nces.ed.gov/ecls/data/2019/ChildK5p.zip)
and [layout.sps](https://nces.ed.gov/ecls/data/2019/ECLSK2011_K5PUF.sps) outside git.

    5ea3967415752fa6c94a5faae5961608b6de117435c3aa6114a319d277a5ddc6
    f4cfa044bd57e6177ffc2d51c660c3dca64294228a22cebe4e01b44703d106ea

Use first valid 0001–8999 school in S1_ID, S2_ID. Keep matching school waves
1–9 with XnMTHFLG=1 and valid XnMSCALK5 (0–206). No interpolation. First byte
of SHA256(ASCII R60| plus four-digit school) modulo 5 assigns fit 0/1,
calibration 2 and test 3/4. Preserve input order. Include singletons in peer
summaries only. Use strictly preceding survey wave, excluding self, shrunk by
10 neutral peers. No future participation filters on peers. Use fit-only wave
means and population SD. Predict a score at least its wave mean, conditional
on the next observed wave. Reveal the previous score before the next prediction.
No later duration, pupil identifiers or school-specific coefficients as features.
Score everyone with >=2 observations. Co-primary whole and short (2–3 observations),
also report first, one forecast and long. Attrition and subsampling affect duration.
[Manual](https://nces.ed.gov/pubs2019/2019051.pdf) pp. 59–65, 235–237.
Linked retrospective IRT scores. No prospective timing, new-item, national,
causal or independent-institution replication claim.

## Fixed service and attribution

Compare a fit-only multiscale logistic base including lagged school evidence
with logistic, calibrated two-score window, calibrated exponential, equal
logistic/window mixture and online full-feedback Q expert weighting. Same
available stream, no test tuning. Include a compact soft-target student trained
on teacher probabilities, charging teacher construction on refit. As diagnostics
neutralize school context and substitute cyclically displaced schools. Also
refit without context. Report distillation fidelity and cost separately.

Within each target survey wave's first forecast batch admit exactly floor(n/4)
by increasing SHA256(order60| plus original eight ID bytes). Never use later
duration. Same roster for every correction variant. Fixed first absolute move
.002, fee .000030 Brier per move, no fee on abstention. Initial direction forced
by quota even when unfavorable. Others never enter. Force one off observation
before re-entry. Use separate calibration schools for first and post-pause
estimates, learn direction-specific expected positive gain, harm incidence and
conditional severity with shrinkage. Subsequent absolute move .001, require
positive net value, confirmed residual direction on the last observation and
no continuation across sign reversal. Track all costs including lookup/refusal
in the process bill. Compare one-step only and no further re-entry after first
recovery, matched sign inversion, fair-sign expectation and half-dose. The last
three condition on the observed action schedule and do not learn new policies.

Track an individual signed fee-inclusive cumulative excess cap .008 versus
base under both labels before every decision. Also limit cumulative positive
excess without refund to .008. Report inherited base error vs logistic and
window separately from the controllable increment. Keep original absolute
three-anchor .008 realized prefix veto including inactive people. Never infer
absolute safety from satisfying the incremental budget. Report how often even
a free prediction in [0,1] cannot meet all three at zero balances.

## Failure criteria

Inherit [R59](../round59/PROTOCOL.md) without loosening. Equal pupil mean of
within-pupil mean losses. Whole-school 2,000-draw simultaneous R49 bootstrap
over six pairs and four metrics in each panel, seeds 60001 and 60002. Require
raw improvement, charged upper mean gap <0, upper marginal worst 5% gap <=.001,
upper paired worst 5% <=.01, upper harm rate <.50, maximum no worse, both
school parity means and every school deletion improving. Require both directions,
>=5% reached per primary panel, fulfilled quota and all three prefix gates.
R50 three rotated fresh processes per arm and phase (serve and full refit +
serve), all caps, each paired price and median CPU no higher in both phases.
No claim about upstream collection or isolated short-panel serving. Failure
on any gate blocks joint success. Controls and subgroup analyses descriptive.
