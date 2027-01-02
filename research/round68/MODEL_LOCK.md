# R68 implementation and private training lock

**PARTIAL / BLOCKED** · [Registration](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/f5d8630314e4d5dfef825bea324aeff86bac93ae).

The code is locked before scoring any of the grade 8/9 countries. Use the
[R65 runtime](../round65/MODEL_LOCK.md), three new worker runs per arm
per phase. All eight arms refit on the same lower-grade Italian fit schools
if the full phase is requested. All inputs are separately pinned by this
[reader](source.py) and [catalog](catalog.py). No grade 8/9 participant
is involved in fitting or selecting a candidate.

| Private object | SHA256 |
|---|---|
| Projected training data | 7444f3a712e8413af70338da73898fdd37187ad32eaeeee65f775a10751a43b4 |
| Model subsets | 9468c56586243e33f2f28df1160c91efd80c1cfd6f63617fcd9a6995c2245d41 |
| Canonical fit envelope plus LF | 5644ed6615fa6e8dacf7a51230c822045c41e65a4f621e78c9159b30cc9d9c68 |

2,614 people from 91 schools with 48,207 prior and 51,356 forecast responses.
All 140 permitted lower-grade questions may now inform training. The 131
upper-grade questions and both catalog mappings were inspected in advance.
[Aggregate catalog overlap](catalog.json) is descriptive. Earlier research
used other cohorts in these countries. All three tests share one upper
bank, so shared item effects can recur across systems.

The registered model is [reserve](reserve.py). For each move relative to
memory q the exact debit in 10^-15 ticks is the ceiling of the larger
of the two possible increases in squared loss. Hence the sum of actual
extra losses for any label sequence and prefix is at most the sum of the
debits, which cannot exceed .008. This proof concerns the supplied reference
only. [Joint feasibility](certificate.py) is a separate retrospective
audit and the magnitude of errors versus other references remains a veto.
[Transfer](transfer.py) always follows complete streams before stratifying.
[Replay](replay.py) independently prices the worst label, with a tolerance
of 10^-12 on pupil averages and exact breach counts.

[Study](study.py) retains R67 conflict and R66 evaluation rules, drops the
static-key interpretation for the stateful arm, and verifies the unchanged
short-history and unfamiliar-key decisions explicitly. The support-matched
open policy is a diagnostic only. Do not assert a causal benefit or an
online deployment cost from any individual counterfactual.
