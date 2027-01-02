# R66 | Anonymous-topic implementation lock

**PARTIAL / BLOCKED** · [Human registration](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/8457bab4a2fb0960952e17a7b8c338ce24db60c8) · [Separate synthetic registration](KEY_PROTOCOL.md)

The new target countries have not been scored. The model is fixed.
Italy fit schools alone supply 2,611 eligible private histories, 2,597 with
44,045 allowed training labels in total. All 20 held questions share some
visible key with the training catalog, although their four complete topic
families are absent. Two of the five aliases can single out a target item.
We distinguish unknown topics, ambiguous keys and truly novel keys.

The six heads are in [anonymous.py](anonymous.py). Models and per-pupil
records stay private. Training uses history-only priors with pseudo-counts
2/4, offset penalty .08 and slope penalty .20. Equal-pupil weights are
constant within a pupil. No target-year feedback occurs at scoring time.
The visible history is a multiset. Held rows with the same multiset
and the same current alias get the same probability. Service workers
load the same sanitized projected test frame for all arms. Fields in the
frame that allow alignment are not inputs to a head.

| Private value | SHA256 |
|---|---|
| Italian projected development packet | f08e767ff70a6d6c5d216842780df5be106c0a2a85ccb404747d07e020c74fd5 |
| Six models, canonical encode | 7e08283f599398d6150d1c2bfd6f294f6615d8f93a5ed17bcd7688fe972f8d9f |
| Full fit envelope, canonical encode plus LF | 997eea271a1d29f64b1f6a94fa09ab266f77f6dcf7106f4df5b0f2db3594bcc3 |

Italian validation is development evidence. The 1,718 pupils contribute
4,804 targets. Memory, logistic, pooled, subject, alias and equal scored
.234776, .235906, .234940, .234959, .244956 and .236035. Known limitations
include two-label collisions in 449 pupils and large prefix differences
under reordering. Do not choose a new model using target data.

Use the [R65 environment](../round65/MODEL_LOCK.md). Both the [primary
evaluator](evaluate.py) and [cost meter](meter.py) are fixed. Short-history
and prefix failure veto all comparisons. Interpret the historical
workbook order as a stress test, never as recorded time. The [independent
replay](replay.py), [input collisions](identifiability.py), [order
sensitivity](ordering.py) and [ablations](ablate.py) are audits only.
The two external countries will be reported separately.
