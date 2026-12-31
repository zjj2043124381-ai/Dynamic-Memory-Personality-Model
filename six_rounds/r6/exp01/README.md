# R6 EXP01

This is a synthetic final cross-generator check of `risk_cvar` and `selector`.
Thresholds are fit on training participants from three generators and frozen
before evaluating the held-out generator. Every arm shares the same
participant/time random stream, so paired differences do not mix independent
noise. All arms use the same test horizon and read budget.

Run from this directory.

```powershell
python run_exp01.py
python -m unittest -v test_exp01.py
```

The result is `PARTIAL` and `synthetic_only`. It does not establish superiority
over a production RL system, human longitudinal generalization, or personality
causality. Costs are protocol units only.

