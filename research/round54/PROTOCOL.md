# R54 | When should a correction stop affecting a forecast?

**PARTIAL / BLOCKED**. Frozen before extracting score labels. File hashes, schema,
calendar support, row counts, kindergarten roster and site counts inspected.
The analyst can access both files. This is procedural separation, without third-party custody.

## Population and clock

Develop only on [US Sustaining Effects / mlmRev egsingle](https://vincentarelbundock.github.io/Rdatasets/doc/mlmRev/egsingle.html)
([CSV](https://vincentarelbundock.github.io/Rdatasets/csv/mlmRev/egsingle.csv),
SHA256 8015a2222197dfdaab6bae8f6c45f3a12679a2829f55b5aee19a8e6a7faa6462).
Order the 60 schools by SHA256 of R54| followed by the original school key.
First 40 fit, next 20 calibrate, separately normalized. Use waves −1.5 to 2.5.
Hold out the entire [Project STAR public study / AER](https://vincentarelbundock.github.io/Rdatasets/doc/AER/STAR.html)
([CSV](https://vincentarelbundock.github.io/Rdatasets/csv/AER/STAR.csv),
SHA256 0e8b179ea3d883730b25008ca1293c4c8f886aa8d5d299c03ab6ff05d0123ae6).
Freeze all 5,871 kindergarten math records with a baseline school, 79 schools
and 42 systems. No shared ID space or claim of linked identities. No pooling,
retuning, class assignments or demographics. Forecast grades 1 to 3.

Use the midrank of math within the baseline roster observed that wave.
Target is midrank fraction ≥ .50 at the next wave. Ties can unbalance the classes.
The next cross-section is available only to the scorer, then for updating.
Make every forecast on the original roster. Missing targets are unknown,
never zeros. Clear the fast correction on a gap and report exclusions, full
follow-up sensitivity and worst-case paired bounds for missing outcomes under
the observed reference ranks. No complete-case filter at entry. This measures
relative performance, not weekly activity, learning effects or personality.

## Mechanism and controls

Freeze executable coefficients before STAR scoring. Use a recent rank and a
slower accumulated state. Fit logistic forecasts on development only. Fixed
equal fusion, 65% recent base, exponential rank decay, recent only, two-wave
window and a fitted multivariate logistic combination are mandatory.
The primary readout starts from the base. Consider ±.004 movements separately,
using directional evidence learned outside the test panel and a .000025 Brier
fee. Compare both binary labels against both base and fixed fusion. Every
accepted correction must add strictly less than .008 loss including fee
against each. Report infeasibility and unsafe **fallbacks** separately.
Never remove an infeasible person or count a fallback as a safety success.

Test whether to reuse a correction after feedback. Compare with immediate
reset, persistence of the initial direction, and a fresh decision. Match
initial selections and charge actual actions. Include a paired fixed-dose
replay against continued direction and the exact matched random retention
expectation. Report failures in both directions, missed helpful retentions,
harmful continuations and short histories. No quota filling, no credit for
abstention alone. Only original recipients may continue. A stopped correction
cannot restart in the primary arm. Historical observations remain available
to the base. This is a readout reset, without erasing recorded information.

## Joint gates

Equal-person mean over observed future waves, raw and fee-inclusive. Also
worst 5% fractional CVaR, maximum, paired tail and harmed fraction. R49
simultaneous one-sided bounds across all primary contrasts and four charged
endpoints, 2,000 whole-system bootstrap draws, seed 54001, baseline system
fixed throughout. Report system-equal and omission checks. Require raw and
charged improvements, charged mean upper <0, tail upper ≤.001, paired upper
≤.01, harm upper <.50, maximum no higher and favorable system-equal and all
leave-one-system-out means. Require both directions and actual continuation
across multiple systems. Rank coupling, attrition and few waves limit inference.
No unqualified safety claim if any fallback exceeds the second cap.

R50 tariff, three rotations each for frozen service and fit plus service.
Each paired bill and median CPU must be no higher in each phase, all caps
respected. Common information, clocks and zero test-time tuning. No padding.
Record unpriced preprocessing and outside-worker costs. No total lifecycle
claim. A failure keeps the result exploratory. Publish aggregates and code
only. Any new rule after opening STAR is post hoc.
