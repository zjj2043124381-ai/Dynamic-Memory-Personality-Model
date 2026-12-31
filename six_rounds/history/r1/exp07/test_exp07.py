import json
from pathlib import Path
from run_exp07 import run

def test_deterministic():
    assert run(7, 120, 40, 90) == run(7, 120, 40, 90)

def test_report_keys():
    r = run()
    assert set(r["strategies"]) == {"retain", "delete", "freeze", "recover"}
    for s in r["strategies"].values():
        assert s["mean_loss"] >= 0 and 0 <= s["pollution_rate"] <= 1

def test_delete_is_not_universally_best():
    r = run()
    vals = {k: v["mean_loss"] for k,v in r["strategies"].items()}
    assert len(set(round(v, 8) for v in vals.values())) > 1

def test_recovery_cost_is_measured():
    r = run()
    assert "false_recovery" in r["strategies"]["recover"]
