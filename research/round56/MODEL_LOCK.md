# R56 executable freeze

[Design](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/21c3803578f7cf9882ff8e14f3b94c2268a1ca99) · **PARTIAL / BLOCKED**.

This commit fixes extraction, all prediction arms, prices, simulator seeds and
trained coefficients **before held-out scoring**. Retain R55 head definitions,
including the smoothed five-write baseline. Same single subject for every row.
Calibration keys use the current center bin, seen subject, available history
and sign of fast-minus-slow. A probe is bought on every decision where affordable
and safe for at least one direction, including negative-prior abstentions.
Use the best feasible calibrated direction only if its expected improvement
net of movement exceeds the probe charge. Check worst-case affordability
before the veto. Compare staged with early and never both under reservation
and on the common unbounded probe stream. One- and four-write thresholds and
single-rate vetoes are secondary. Raw scores go to workers. Fees apply offline.

Settle financial exposure after arrival even if a write is delayed. A write
updates history in write order with its original event index. All Q updates
from the same write batch bootstrap at the next decision in that same order.
This is an explicit delayed adaptation of R55, not an estimate of intervention
effects. Report open items immediately before settlement at the final step
and distinguish end-of-step backlog. Compute R49 block-resampling bounds by
splitting ordered school IDs at their median rank for descriptive bank means,
without dividing any school. If an endpoint is degenerate use the R49 ceiling.
The all-person requirements must also hold on the long suffix. Never restart
memory or accounts at the suffix boundary.

The synthetic control fixes eight actions per simulated individual, forcing
the third opportunity in a block when earlier choices were vetoed. It tests
timing under identical fees, not the primary human safety gate.
