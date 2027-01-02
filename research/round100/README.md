# R100 · 第二次读取究竟能纠正什么

**PARTIAL / BLOCKED** · [事后规范](PROTOCOL.md) · [实现](engine.py) · [结果](results.json) · [复算](verify.py)

剔除直接邻居后，联合估值选择的第二次读取相对等额随机期望改善 100.82 微 Brier，但相对第一次读出即停，按人平均多损失 733.30 微，3,462 人受损、3,099 人改善。为决策读取的额外计数使总载荷超过无条件全读。两组分析复用了同一个 R75 开发样本。复算可用 `python -B -m research.round100.verify ..`。

**PARTIAL / BLOCKED.** [Design, limits and reproduction](PROTOCOL.md).
On previously scored TIMSS 2019 development data, ranking by predicted
gain and harm beat equal-volume random access under direct-neighbor
exclusion. It still lost to stopping at the first coordinate. Under
family exclusion alone it also lost to random access.

| Pupil-mean Brier, lower is better | Purged | Family |
|---|---:|---:|
| Stop at first coordinate | .24356619 | .22989816 |
| Read both | .24775716 | .23031329 |
| Full logistic | .24775729 | .23031323 |
| Full ridge | .25259510 | .23072743 |
| Calibration-selected static | .25034968 | .23045995 |
| Uniform expected, same read volume | .24440032 | .22998073 |
| Absolute residual | .24458973 | .23014289 |
| Linear value | .24405605 | .23003627 |
| Trace only | .24425112 | .22992782 |
| Volume only | .24429556 | .23006637 |
| Unpenalized value | .24429290 | .23003632 |
| Joint direction and damage | .24429949 | .23001876 |
| Inverted calibration labels | .24446420 | .23005183 |

Every quota policy made 16,756 second reads across 84,214 queries.
In Purged, joint selected 6,561 of 7,670 pupils. Against stopping,
3,462 lost and 3,099 improved. The worst 5% of paired increases
averaged .025466. The separate upper tail rose from .338829 to .342501.
For queries with at most four accessible families the mean rose from
.245545 to .246243. Removing any one school or one target family
preserved the advantage over random and the loss to stopping in Purged.

**The expected value changed sign.** The Purged controller forecast
+.002334 per selected read before its risk surcharge. Observed gain was
−.002652. Upward errors cost .03441 on average versus .02291 forecast.
Downward errors cost .03050 versus .02070 forecast, and occurred on
53.64% of downward reads versus 46.81% forecast. Under Family, 8,500
reads helped and 8,256 hurt, yet their summed gain was −5.085 Brier.
Direction counts alone miss the magnitude of harm.

Two control bytes matter. Reading the first coordinate, both counts and
the requested second coordinates uses 370,368 logical payload bytes.
Reading both coordinates unconditionally uses 336,856. Trace-only uses
201,940. No runtime superiority was established. Replay verified 860
fitted regressions and all held queries per branch, with maximum
numerical discrepancy below 2.1e-14.

A next locked test should give the controller permission to leave slots
empty. Charge for side information, test a held-school lower bound on
expected correction and match the realized number of reads in random
and linear controls. Separate the value of access from the value of
using the accessed coordinate.
