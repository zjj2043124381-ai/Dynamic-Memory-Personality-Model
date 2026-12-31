import json, subprocess, sys
from pathlib import Path
from run_exp01 import run, DynamicMemory

def test_shape_and_status():
    r = run()
    assert r["status"] == "PARTIAL"
    assert r["synthetic_only"] is True
    assert len(r["outcomes"]) == 8
    assert all("mse" in x and x["reads"] <= r["budget"] for x in r["outcomes"])

def test_recovery_preserves_provenance():
    m = DynamicMemory()
    m.mem["habit"].active = False
    m.recover(0.0)
    assert m.mem["habit"].active is True
    assert m.mem["habit"].revision == 0

def test_write_is_deterministic():
    a, b = DynamicMemory(), DynamicMemory()
    a.write(1.0, 1.0); b.write(1.0, 1.0)
    assert a.mem["recent"].value == b.mem["recent"].value

if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
