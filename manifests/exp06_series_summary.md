# Exp06 R16-R29 continuous lane

Status: PARTIAL; release gate: BLOCKED

This is one continuous experiment lane, not 14 independent replications. Each round reuses the same dependency-free implementation with a changed seed and stress parameter. The lane must not be counted as 20-agent concurrency.

|round|dynamic regret|reward-Q regret|full-read regret|dynamic FP|delay|
|---:|---:|---:|---:|---:|---:|
|16|7.840000|5.623333|6.113333|106|3|
|17|20.393333|20.160000|21.886667|65|3.88888889|
|18|20.883333|20.486667|21.536667|75|2.88636364|
|19|25.106667|19.250000|20.370000|84|2.51111111|
|20|21.116667|20.976667|22.330000|69|2.76086957|
|21|20.766667|19.600000|21.910000|68|2.34090909|
|22|21.863333|19.646667|22.096667|72|3.61363636|
|23|23.613333|21.046667|21.910000|81|2.84444444|
|24|25.223333|22.726667|22.960000|90|2.89130435|
|25|22.306667|19.926667|23.543333|73|2.34782609|
|26|21.723333|21.186667|23.426667|69|2.4893617|
|27|22.283333|20.136667|21.910000|74|4.74468085|
|28|24.033333|20.183333|21.560000|75|2.67391304|
|29|24.850000|20.556667|22.376667|71|2.82978723|

Each round freezes a future ledger, reports read/write/payload/detector budgets, same-prefix hidden-switch control, stale replay, recovery protocol stress, per-person regret, detection delay and false positives. Payload cost is an explicit proxy, not wall-clock measurement. No human or persistent-personality claim follows.

