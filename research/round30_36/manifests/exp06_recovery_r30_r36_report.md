# exp06 R30-R36 recovery summary

All seven rounds are continuous synthetic pressure variants, not independent replications. Each keeps `status=PARTIAL` and `release_gate=BLOCKED`.

| round | persons | horizon | always loss | dynamic loss | dynamic cost | coverage | worst | CVaR95 | false recovery | missed rate | delay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R30 | 64 | 80 | 0.218238 | 0.261448 | 100.617 | 0.6762 | 0.344278 | 0.333717 | 0.3438 | 0.3438 | 0.2031 |
| R31 | 72 | 96 | 0.219659 | 0.269309 | 119.329 | 0.6646 | 0.361466 | 0.339806 | 0.3148 | 0.3889 | 0.1898 |
| R32 | 80 | 88 | 0.217982 | 0.26665 | 109.83 | 0.6687 | 0.346452 | 0.335481 | 0.3583 | 0.3 | 0.15 |
| R33 | 64 | 120 | 0.216332 | 0.270414 | 149.049 | 0.6638 | 0.351195 | 0.340985 | 0.3594 | 0.4062 | 0.1979 |
| R34 | 96 | 80 | 0.220002 | 0.26539 | 100.033 | 0.6705 | 0.343665 | 0.328227 | 0.3854 | 0.3333 | 0.1597 |
| R35 | 48 | 72 | 0.218823 | 0.262758 | 90.363 | 0.6743 | 0.33816 | 0.329705 | 0.4306 | 0.2292 | 0.1111 |
| R36 | 112 | 100 | 0.218062 | 0.269479 | 124.356 | 0.665 | 0.352308 | 0.338234 | 0.3869 | 0.1964 | 0.0893 |

Each round uses stable, hidden context reversal at step 40, and transient noise, with always-read, pause-on-surprise, hysteresis probe, and dynamic gate. The cost ledger includes read, payload, detector, recovery, serialization, write and queue terms. SHA-256-derived person/scenario seeds and prefix-only decisions are recorded in each JSON.

Across all seven rounds, dynamic gate lowers proxy cost and coverage but has higher mean and tail loss than always-read. It is not evidence that dynamic memory wins. No round validates real person-level external holdout, hardware cost, Rust parity, physical durable erasure, or causal personality claims.
