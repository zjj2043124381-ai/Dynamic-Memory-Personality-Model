import json
from pathlib import Path

ROOT = Path(r"r1\exp05")
MANIFEST = Path(r"inputs/casino_observed_manifest.json")

def load(path=MANIFEST):
    return json.loads(path.read_text(encoding="utf-8"))

def strict_gate(data):
    design = data.get("design", {})
    required = ["source", "records", "design"]
    if any(k not in data for k in required):
        return False, "missing_top_level"
    if data.get("status") == "PASS":
        return False, "observational_pass_forbidden"
    if design.get("paired_future_status") != "BLOCKED":
        return False, "paired_future_not_blocked"
    if design.get("timestamps_available") is not False:
        return False, "timestamps_not_explicitly_unavailable"
    if design.get("identity_status") != "PARTIAL":
        return False, "identity_not_partial"
    if design.get("withdrawal_status") != "PARTIAL/BLOCKED":
        return False, "withdrawal_not_partial_blocked"
    return True, "PARTIAL"

def test_current_manifest_is_strictly_partial():
    ok, status = strict_gate(load())
    assert ok and status == "PARTIAL"

def test_pass_is_rejected():
    bad = load()
    bad["status"] = "PASS"
    ok, reason = strict_gate(bad)
    assert not ok and reason == "observational_pass_forbidden"

if __name__ == "__main__":
    test_current_manifest_is_strictly_partial()
    test_pass_is_rejected()
    print("strict schema tests passed")
