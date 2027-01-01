# R31 exp06 handoff

Status: `PARTIAL`
Release gate: `BLOCKED`

Synthetic context-reversal recovery pressure run with 72 persons, horizon 96, seed 203106. Policies use prefix-only observations. Cost vector includes read, payload, detector, recovery, serialization, write and queue. Future features used: False.

| policy | mean loss | mean cost | coverage | worst loss | CVaR95 | false recovery | missed recovery rate | delay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| always_read | 0.219659 | 161.28 | 1 | 0.2667 | 0.259847 | 0 | 0 | 0 |
| pause_on_surprise | 0.258649 | 75.773 | 0.3827 | 0.309124 | 0.301413 | 0.25 | 0.0833 | 0.2222 |
| hysteresis_probe | 0.264959 | 104.965 | 0.5718 | 0.335014 | 0.327494 | 0.2824 | 0.375 | 0.25 |
| dynamic_gate | 0.269309 | 119.329 | 0.6646 | 0.361466 | 0.339806 | 0.3148 | 0.3889 | 0.1898 |

Direct test command: `python -m unittest -v test_exp06_recovery_cost_r31.py` (3 tests, 0 failures).

Read-pausing policies reduce software proxy cost but no policy beats always-read on mean or tail loss in this synthetic run. This is not human-data validation, causal evidence, Rust parity, or durable-erasure evidence. The release gate therefore remains `BLOCKED`.

