# CaSiNo observational proxy experiment

Status: **OBSERVATIONAL_ONLY / PARTIAL**

## Question

Can a simple adaptive update rule improve an online sequence-prediction proxy compared with a full-history mean and a short action window?

This is a diagnostic translation of the Titans-style fixed/surprise/value update comparison. It is not a memory intervention and it does not estimate personality, consciousness, or causal reading value.

## Frozen procedure

- Input: the public CaSiNo `casino.json` downloaded at the same retrieval as the ledger.
- Prediction target: character length of the next utterance within a dialogue.
- Unit of evaluation: 13,267 next-turn predictions across 1,030 dialogues.
- `full_read`: mean character length of all previous turns in the dialogue.
- `action_window`: mean of the last three turns.
- `fixed_eta`: exponential update with eta=0.25.
- `surprise_eta`: update rate 0.1 to 0.9, increased by the current prediction error after that target is observed.
- `value_eta`: a conservative error-gated online update. It is a heuristic proxy, not the value network proposed for the P0 experiment.
- Every update occurs after the target is observed. No future turn is used for the current prediction.

## Results

| estimator | MAE | MSE |
| --- | ---: | ---: |
| full_read | 52.9325 | 4705.7306 |
| action_window | 49.4716 | 4409.5843 |
| fixed_eta | 50.6384 | 4410.6196 |
| surprise_eta | 48.9724 | 4662.4008 |
| value_eta proxy | 48.4910 | 4196.1356 |

The value proxy had lower per-dialogue MSE than full_read in 756 of 1,030 dialogues and lower MSE than action_window in 716 of 1,030. A deterministic 2,000-resample dialogue bootstrap gave paired MSE differences of -513.13 versus full_read (95% interval -586.91 to -441.98) and -222.29 versus action_window (95% interval -265.48 to -182.97).

## Interpretation boundary

This result is useful as a software and hypothesis check. It suggests that an error-gated update can be a promising candidate for the next experiment. It does not show that a dynamic memory strategy beats reinforcement learning or a sliding window, because there is no randomized memory access, no same-person execute/skip branch, no stable cross-dialogue participant identifier in the imported release, no cost ledger for policy arms, and no independent implementation. The value proxy was designed after the target family was chosen and therefore requires a new pre-registered holdout before it can be evaluated as a confirmatory result.

The result remains **PARTIAL/BLOCKED** under the P0 gates. The next confirmatory experiment should freeze the proxy before scoring, add dynamic-Q and context-window baselines, use person/event closure where identifiers permit, and require a registered same-person intervention for causal value labels.

