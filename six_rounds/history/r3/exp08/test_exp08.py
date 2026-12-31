import json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent

def test_grid_shape_and_modes():
    subprocess.run([sys.executable, str(ROOT / "run_exp08.py")], check=True,
                   cwd=ROOT, stdout=subprocess.DEVNULL)
    data = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    assert data["status"] == "PARTIAL"
    assert data["evidence"] == "synthetic_only"
    assert len(data["grid"]) == 5 * 6
    assert len(data["rho_grid"]) == 5
    assert {r["mode"] for r in data["grid"]} == set(data["modes"])
    for row in data["grid"]:
        for key in ("accuracy", "trigger_rate", "rescue_rate", "harmful_flip_rate",
                    "cost_units", "provenance_leak_rate", "stale_read_rate",
                    "duplicate_source_rate"):
            assert 0 <= row[key] <= 1 or key == "cost_units"

def test_retraction_metrics():
    data = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    rows = data["concurrency_retraction"]
    assert [r["protocol"] for r in rows] == ["append_only", "versioned_provenance", "versioned_retraction"]
    for row in rows:
        for key in ("revocation_leak_rate", "lost_update_rate", "derived_residue_rate"):
            assert 0 <= row[key] <= 1

if __name__ == "__main__":
    test_grid_shape_and_modes(); test_retraction_metrics(); print("exp08 tests passed")
