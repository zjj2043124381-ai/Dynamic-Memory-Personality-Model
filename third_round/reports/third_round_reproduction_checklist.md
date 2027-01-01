# Third-round independent reproduction checklist

Generated 2026-12-31 from the shared worktrees. This file records observed runs and does not upgrade BLOCKED or PARTIAL claims.

## Test runs

| Target | Command | Result |
|---|---|---|
| dmpm-r2-src | `python -B -m unittest discover -s tests -p test_*.py -q` | 459 passed, 253 skipped, exit 0 |
| dmpm-main-src default Python | `python -B -m unittest discover -s tests -p test_*.py -q` | 1060 total, 5 NumPy import errors, 652 skipped, exit 1. BLOCKED/PARTIAL |
| dmpm-main-src climate Python | `D:\miniconda\envs\climate\python.exe -B -m unittest discover -s tests -p test_*.py -q` | 1102 passed, exit 0. Environment is not dependency-locked |
| dmpm-main-src targeted manifest/compatibility/retraction/value_target | `python -B -m unittest tests.test_experiment_manifest tests.test_compatibility tests.test_retraction_closure tests.test_value_target -v` | 29 passed |
| D:\codex\exp06 | `python -S -B -m unittest discover -s exp06 -p test_*.py -q` | 22 passed |
| E:\记忆模型\exp07 | `python -B simulate.py --cases 96 --seed 20261231 --json D:\codex\exp07_replay_check.json` | exit 0, 12 arms, 96 cases each |

## Hashes

- Original HTML: `D856B42F268A4E213A47C2FC759A692487E7C0D588799E9A9B351DAE74413E12`
- AGENTS.md: `D4D37F1387EA9BCA43340C12922DC61E335A362AB05630FFD58EDF2EBBD7DCCE`
- Current exp07 result and replay JSON: `2E9FFB0CF3FD5CEC17AA49F5AF25DBD41C6021376BAB9E7B4901F1D084DCBAF9`

## Reproduction caveats

- The default environment still lacks NumPy. The climate environment passes the current suite, but no lockfile pins it.
- Rust compiler is unavailable. Rust-like fixture bytes were checked without compiling Rust.
- Quantization collision tests remain a BLOCKED/PARTIAL replay issue.
- CaSiNo remains observational. No valid paired_future timestamp ledger was imported.
- Retrieval `dynamic_q` still shares a frozen scorer with `query_value` and has no full cost ledger.
- The six-agent output is synthetic and does not establish external agent runtime or model tier.

## Cleanup recommendation

After all agents stop writing, retain the isolated D:\codex source and reports. Remove E:\记忆模型\exp06 and E:\记忆模型\exp07 plus generated __pycache__ and temporary audit logs. Preserve only the original HTML and AGENTS.md in E:\记忆模型. Do not delete the original HTML.
