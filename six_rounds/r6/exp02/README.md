# Round 6 EXP02 final CVaR matrix

This experiment freezes the CVaR-10 threshold on generator A training participants, then evaluates A/B/C/D generator holdouts. Each arm reports mean loss, p10 loss, CVaR10 loss, worst-10 mean loss, harmed participants, service coverage, mean gain against no-memory, and mean reads under a budget of 8.

The result is synthetic and remains `PARTIAL`. It is a robustness matrix and a negative-control record, not evidence of superiority on human data or production reinforcement learning. Generator C and D contain reversal/noisy reliability shifts where full reading can be worse than no memory.

Run from this directory.

```powershell
python run_exp02.py
python -m unittest -v test_exp02.py
```

`matrix_summary.json` is the compact table used for integration.

