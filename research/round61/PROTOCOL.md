# R61 | Broad storage, narrow permission

**PARTIAL / BLOCKED.** Registered after inspecting source descriptions,
digests, field names, missingness, identifier overlap and support only.
The R reader materializes all columns. No outcomes inspected, fitted or scored
before registration. Self-custody. Freeze the executable and a private refit
fingerprint before calculating any test losses. Publish aggregates only.

## New data and estimands

Use the Austrian PISA 2009 M3 and R7 item subsets distributed in
[sirt 4.2-133](https://cran.r-project.org/package=sirt) and the London Junior
School Project in [lmeresampler 0.2.4](https://cran.r-project.org/package=lmeresampler).
Use original binary members from these public CRAN source archives:

    data.pisaMath.rda  5d6b61747f54a11a9bb6d6063567338c814ea4826b15ceedd4cc1d2cfa24c3ca
    data.pisaRead.rda  1d9d10d14f70049e59f89c4a8c02ab5f89254dd02ec05f720a4a56d71c4bc188
    jsp728.RData       1694ff187a43d5cfdff1ffcc2c8cbdacf3ae0424240084cbf9b90f2e1333828b

Use all math pupils. Exclude overlapping IDs from reading (99 matches).
Use item metadata column order as an imposed reveal order. Predict each next
binary credited response after observing one, using only earlier columns.
No claim about actual timestamps, feedback, disjoint questions or causal
effects. JSP is the separate natural short-history test, predicting age 11
math at or above its fit-school mean given age 8 math. No recovery possible
there. No personal linkage across datasets. No demographics or school ID
features. Public teaching subsets are not nationally representative.

Assign schools by ordering SHA256 of ASCII R61|, panel P or J, separator |,
then decimal school ID, separately per country. First floor(35%) fit, next
up to floor(50%) first calibration, next up to floor(65%) recovery calibration,
remainder test. PISA subjects use the same school split. Test schools and
pupils excluded from all fitting. JSP uses source row position as private
key. Hash-order seats by subject and select floor(n/4) at the first forecast
only. Person reach is fixed. A short-prefix view of PISA is descriptive.

## Frozen decisions

Fit regularized logistic heads with equal person mass. Compare a lagged
context base with a logistic head, calibrated two-response window, exponential
trace, equal logit/window and online full-feedback dynamic Q. Use testlet and
subject keys for retrieval. Only allow school context via lagged leave-self-out
summaries of the same subject. Test an evidence-count and agreement gate,
neutral input, always-on and mismatched schools. Keep school permission
distinct from the admission roster. Measure the effect of unrelated memory
and adversarial near-matches separately on synthetic queries.

First action ±.0012 with 30 micro-Brier fee. Choose the higher estimated
net gain less a 50 micro penalty times probability of loss. First-stop
uses the identical forecast and then base forever. Mandatory pause on
forecast two. Only forecasts 3,5,7,9 can resume, for one step each. Calibrate
separately on schools not used for initial directions, only shadow opportunities
meeting the same prospective direction and support filter. No outcome used
to choose its own opportunity. Require at least five calibration observations,
positive estimated net, modeled harm probability <=.45 and two-label maximum
increment <=.0011 for a .00045 move, same fee. Do not grant a probability
guarantee from the model. Enforce nonrefundable cumulative positive excess
<=.0035 against both base and paid first-stop, reserving the worse binary
outcome in advance. Track the R60 .008 signed and nonrefundable limits too.
Retain absolute realized .008 vetoes against logistic and window even on fallback.

Use the same people, slots, dose and fees to evaluate alternate recovery signs.
Also report if any gain survives actual extra actions and process costs relative
to first-stop. Timing-matched diagnostics cannot replace a full policy replay.
To call protection improved require lower harm incidence and lower paired worst
5% excess against base than first-stop, with no larger maximum excess, for
the panel and for the people reached. Empty actions and ties do not pass.

## Failure criteria

Co-primary PISA and JSP, seven paired controls each. Equal pupils after
within-person averaging. Use R49 simultaneous upper bounds across seven pairs
and four statistics per panel, 2,000 whole-school draws, seeds 61001/61002.
Preserve [R60](../round60/PROTOCOL.md) raw, paid, tail, incidence, maximum,
parity, deletion, both directions and reach gates. Require safety, quota,
new dual protection test and R50 actual paired prices, resource limits and CPU
medians in both serving and full fit plus serving. One shared workload on
both domains for all arms, no isolated cost inference. No retuning or substitution.
If short-path identity makes a win impossible, report the tie and keep it blocked.
