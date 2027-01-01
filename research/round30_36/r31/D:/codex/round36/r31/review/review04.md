# R31 review04: worst-person risk, CVaR, coverage, and recovery safety

Status: `PARTIAL`. Release gate: `BLOCKED`.

## Scope

This audit combines `exp01` strict-total-cost output and `exp06` recovery-cost output for R31. `exp01` has 32 synthetic people over 96 steps. `exp06` has 72 synthetic people in 3 scenarios, with `n=216` person-scenario rows. Both manifests state synthetic data, software-proxy costs, and no external person-level causal validation.

## Numeric audit

### Exp01 person loss

| policy | mean loss | worst person | reported cvar90 order statistic | raw mean cost | budget violations |
|---|---:|---:|---:|---:|---:|
| `full_read` | 0.250000 | 0.250000 | 0.250000 | 1.379422 | 0 |
| `reward_q` | 0.246902 | 0.266385 | 0.260589 | 11.087922 | 32 |
| `dynamic_gate` | 0.249304 | 0.257879 | 0.252053 | 10.450944 | 32 |

The field called `cvar90_individual_loss` is a single sorted-loss order statistic. It is not a tail mean and has no uncertainty interval. In this round dynamic gating is lower than `full_read` on mean loss by 0.000696. Its mean-loss difference versus `reward_q` is 0.002403. The comparison is therefore baseline-dependent.

### Exp06 recovery and coverage

| policy | mean loss | worst person | CVaR95 | coverage | false recovery | missed recovery | mean recovery delay | mean cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `always_read` | 0.219659 | 0.266700 | 0.259847 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 161.280000 |
| `dynamic_gate` | 0.269309 | 0.361466 | 0.339806 | 0.664641 | 0.314815 | 0.388889 | 0.189815 | 119.329074 |
| `hysteresis_probe` | 0.264959 | 0.335014 | 0.327494 | 0.571759 | 0.282407 | 0.375000 | 0.250000 | 104.965185 |
Dynamic gating loses to `always_read` on every safety metric shown in this round. Its mean loss is higher by 0.049650, worst-person loss by 0.094766, and CVaR95 by 0.079960. Coverage falls by 0.335359, false recovery is 0.314815, missed recovery is 0.388889, and recovery delay is 0.189815. The lower proxy cost, 119.329074 versus 161.280000, cannot compensate for these safety losses without a prespecified utility and a valid measured-cost contract.

## Missing statistical evidence

1. **No simultaneous confidence bounds.** Neither experiment reports a person-clustered interval for mean loss, worst-person loss, CVaR, coverage, false recovery, missed recovery, or recovery delay. Six rounds, several policies, three scenarios, and multiple endpoints require one predeclared family-wise procedure such as a whole-person multiplier bootstrap with a max-|T| statistic. Selecting the favorable `exp01` baseline after looking at the table is not valid inference.
2. **No paired per-person treatment effects.** `exp01` stores only aggregates in its JSON. `exp06` stores person-scenario rows, but the summary does not publish paired dynamic-minus-baseline vectors, harmed-person fraction, or a person-clustered tail. The `n=216` denominator counts scenario rows, so repeated scenarios for one person are not independent observations. The reported `worst_person_loss` is also the maximum row loss, not a person-aggregated maximum across scenarios.
3. **Coverage is not a release guarantee.** The `exp06` coverage average is a synthetic read/service fraction. It does not state a lower confidence bound, abstention policy, denominator exclusions, or whether a missed recovery is charged at the same level as an answered event. A mean of `0.664641` cannot establish minimum service coverage.
4. **False forgetting and false restoration are not identified.** `false_recovery_rate` and `missed_recovery_rate` are useful synthetic proxies, but the ledger has no explicit ground-truth labels for a deleted fact, a retained fact, or an incorrectly restored fact. `exp01` only reports `stale_residual_bytes=64` and marks secure erase as `BLOCKED`. These counters cannot be renamed to false forgetting or false restoration.
5. **Recovery latency is not time to correct recovery.** `exp06` `mean_recovery_delay` is a unitless model counter. `exp01` reports `mean_recovery_steps=4` and `mean_recovery_bytes=512` for dynamic gating, but it does not record the first correct recovery timestamp, censoring, or a delay distribution. No latency interval is available.
6. **Cost comparison remains non-identical.** `exp01` equalizes `charged_cost` with accounting padding while raw means differ and dynamic gating violates the individual raw budget for 32 of 32 people. The manifest says hardware and wall-clock equality are false. `exp06` uses a software price vector with no hardware or durable-storage measurement.

## Round decision

The recovery-cost line is a direct counterexample to a dynamic-policy win against the strong always-read baseline in R31. The strict-cost line can show a small average improvement against `full_read` in this synthetic fixture, yet its tail field is only a point quantile, its raw cost is not comparable, and it omits simultaneous uncertainty and service-risk accounting. The round therefore cannot establish that dynamic memory beats a strong baseline. Keep `PARTIAL/BLOCKED` until the same person-level future ledger supplies paired effects, explicit false-forgetting and false-restoration labels, time-to-correct-recovery, coverage lower bounds, and a family-wise simultaneous interval across R31-R36.

