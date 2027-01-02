# R78 execution lock

**PARTIAL / BLOCKED** · [Protocol and all three raw input pins](https://github.com/zjj2043124381-ai/Dynamic-Memory-Personality-Model/commit/490f34804ed463767d0dd078e34b3911304258d4)
precede any scoring of the target systems. [Development](development.json)
covers all thirteen arms. [Earlier development notes](DEVELOPMENT.md)
describe the first eleven. Original logit and pooled were added to both
implementations before registration.

Using the R68 development projection, the canonical training lock including
the registration and trailing LF hashes to
`2a9924d6dd142a1bc0d54a3e1f652be95d7a44638bd1f53a24d6cd17459d935e`. The model-only hash is in [PROTOCOL.md](PROTOCOL.md).
Worker environment as in [R75](../round75/MODEL_LOCK.md), using R66 meter.
One receipt per arm, phase and rotated trial. Each system has 78
measurements. Item and response projections use
[R75](../round75/source.py) and [its second parser](../round75/reader.py).
The historical conflicting-key guard is restricted to aliases that are
queried. No cohort has contributed a target answer to the estimator.
The same person can contribute to both seen and unseen subpanels. A
failure on selective reading stays a failure irrespective of effect size.
