# R55 executable lock

[Registration](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/c3cad7ed782af6f5937a40eea5a4463a03d1e913)
precedes score parsing. This specification precedes test scoring. Development
support and diagnostics were inspected. Status **PARTIAL / BLOCKED**.

- Eight fit schools, 613 people, 8,366 forecasts. Eight calibration schools,
  675 people, 7,939 forecasts. No use of held-out scores. Invalid denominators
  on development were marked n.a. Omit those items. Conflicting duplicate
  ratios are averaged as registered. Track exclusions.
- Forecasts start after one valid access. Three ridge-logistic heads have the
  same access gap, subject, prior subject success and count features. Fast and
  slow use EMA rates .55 and .09 from 1/3. Fixed uses their mean probability.
  Logistic fits both together. Dynamic Q chooses joint, fixed, fast, slow or
  last-five smoothed history, default joint on ties. State is same subject,
  fast head higher, and fixed above .5. Update all five returns on observed
  feedback with rate .25, discount .8, reward relative to joint. Online within
  student, fresh values per student. Outcomes are exogenous to predictions.
- Lower anchor l, higher h. The minimax center c=(l²+2h−h²)/2 equates the
  two worst excess losses. The free radius is c²−l². Pay .000005 even on
  the first shadow step. A ±.004 action costs .000025 more. Check the exact
  worst case against both raw anchors at both labels, <=.008 with 1e−14
  numerical tolerance. If impossible stay at c, record the failure.
- Conditional calibration by center fifth, same subject, long history and
  fast trace above slow. Shrink each cell by 50 pooled observations.
  For each sign estimate positive mass minus adverse probability times mean
  adverse magnitude, using fee-inclusive incremental benefit relative to
  staying after the common simulation charge. Fast and slow track matured
  hypothetical gains with the same EMA rates, initially zero. Never feed back
  a chosen correction as evidence. Primary virtual requires both positive
  calibrated net value and positive .35 fast + .65 slow evidence. No effect
  until at least one scored shadow matures. The charge always applies.
- Development revealed that the two sign priors sum to −82 micro-Brier.
  The hard gate allows only a veto. Distinguish raw preference conflict,
  differing decisions and outright sign opposition. For the registered
  conflict requirement use opposite raw signed preferences (fast and slow
  positive-minus-negative values) where both actions are safe. Additionally
  require reported evidence before claiming actual policy reversals.
- Secondary probes, excluded from superiority tests. Fast or slow confirmation
  alone, no confirmation, and an additive route where each trace mixes 85%
  prior and 15% shadow. Compare its .35/.65 readout, fast, slow and consensus
  (both must favor the same action). Delay stress withholds all same-day
  labels until the next day. Cost-neutral direction replay flips only safe
  actions with both signs allowed. Charge identical doses. Unreachable
  best-sign bounds are diagnostic. No test optimization.

SHA256, LF bytes. Input digests are in source.py.

| Artifact | SHA256 |
|---|---|
| source.py | 169c66036a57c67d9dd395e9b09ddd9f06668e3d4be111401eb8733055a06343 |
| cost.py | d3331ed5bf9fcedd88fc5bd15e9224747493f768352ab8a4044ac491bd23796c |
| dmpm/virtual_memory.py | 13f1a4a5b99a2963ca0cbf538122b1706ac7d04fdf6b51a10bb6a6767adbbf1b |
| lock.json | c956ea4c0c853b8c677016ee6276f5708bcf049dbc3a1331584a59c1d12cc279 |

Python 3.12.15, NumPy 2.5.4, psutil 7.2.2, Windows, one BLAS thread.
