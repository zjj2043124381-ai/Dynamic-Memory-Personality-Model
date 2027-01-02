# R73 | Durable individual accounts and version withdrawal

**PARTIAL / BLOCKED**. Synthetic-only, pre-outcome implementation freeze.
Use [store.py](store.py) in new temporary directories with SQLite WAL and
synchronous FULL on the R68 runtime. Source floors, individual balances,
cache generation and idempotency receipts must survive reconnection.
Old backup contents enter only as proposed updates subject to the live
floor. Whole-store rollback and adversarial tampering are out of scope.

Development 73001–3. Formal 73071–80 exclusively through [meter.py](meter.py)
with this commit as registration. Record one fresh worker per seed.
For every seed require exact agreement with the in-memory replay, rejected
duplicates or safe original retries, rollback before commit, durability
after commit, no second debit, no unauthorized read and maximum .008
personal expenditure. Check prior snapshots, invalid revisions, cache TTL
and synthetic canary visibility in main, WAL, SHM and old backup before
withdrawal, just after commit, after reopen and after checkpoint. Report
both positive and negative observations. The primary failure is any state,
prediction, authorization, balance or retry mismatch. Physical erasure
always remains unverified. A worker exit is not a power failure.

Elapsed time includes subordinate fault-injection processes. CPU, RSS and
I/O of those children or the launcher are not included in the worker
counters. No all-in cost claim. Report sampled coexisting logical sizes and
worker usage separately. Never replace a failed or recorded run. Verify
from frozen counters and the independent model without new measurements.
See [SQLite isolation](https://sqlite.org/isolation.html),
[WAL](https://sqlite.org/wal.html) and
[selective forgetting](https://arxiv.org/abs/2507.05257).
