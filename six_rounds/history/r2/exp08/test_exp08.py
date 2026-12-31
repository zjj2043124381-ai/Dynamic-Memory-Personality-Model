import json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def test_grid_shape_and_modes():
    subprocess.run([sys.executable, str(ROOT / "run_exp08.py")], check=True,
                   cwd=ROOT, stdout=subprocess.DEVNULL)
    data = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    assert data["status"] == "PARTIAL"
    assert len(data["grid"]) == 5 * 6
    assert {r["mode"] for r in data["grid"]} == {
        "independent_majority", "always_debate", "disagreement_only",
        "confidence_disagreement", "provenance_gate", "stale_read_guard"}


def test_retraction_and_concurrency_metrics():
    data = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    rows = data["concurrency_retraction"]
    assert len(rows) == 3
    assert all(0 <= r["revocation_leak_rate"] <= 1 for r in rows)
    assert all(0 <= r["lost_update_rate"] <= 1 for r in rows)


if __name__ == "__main__":
    test_grid_shape_and_modes()
    test_retraction_and_concurrency_metrics()
    print("exp08 tests passed")
