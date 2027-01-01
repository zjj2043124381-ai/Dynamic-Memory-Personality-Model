# Third-round multi-agent cost audit

Status: `PARTIAL`

`multiagent_grid.py` records a transparent synthetic cost proxy. Each case has
six first-pass reports. `vote` costs 6 units and latency 1, `critique` costs 12
units and latency 2, and `gated_debate` costs 18 units and latency 3. This is
useful for reporting cost-normalized outcomes because the policies do not have
equal raw budgets. The values are protocol units, not provider tokens, wall
clock, or billing records.

The same case IDs and seed are used in all nine memory-by-coordination cells.
This supports paired comparisons. It does not make the cells equal-budget.
Any claim that a coordination policy improves accuracy must report both raw
accuracy and accuracy per token unit, or rerun with a fixed total budget and
fewer debate rounds for the more expensive policy.

Memory scope does not currently add a maintenance or storage charge. The
reported cost therefore omits indexing, provenance validation, conflict
resolution, recovery, and write amplification. Net-benefit conclusions remain
`PARTIAL` until those costs are measured. Provider model identity, runtime,
latency, and API billing are unavailable, so platform-level claims remain
`BLOCKED`.

Recommended follow-up is a fixed-budget arm with a common cap, explicit
`read_cost`, `write_cost`, `verify_cost`, `recovery_cost`, and `storage_cost`,
plus a separate sensitivity curve over the cap.
