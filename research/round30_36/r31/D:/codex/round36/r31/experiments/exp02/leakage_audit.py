"""R31 exp02: leakage audit for the R30 person-level external ledger."""
from __future__ import annotations
import argparse, hashlib, json, re
from pathlib import Path

STATUS = "PARTIAL"
RELEASE_GATE = "BLOCKED"

def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def audit(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    persons = payload.get("person_ledger", [])
    observations = payload.get("observations", [])
    train = {p["person_id"] for p in persons if p.get("split") == "train"}
    holdout = {p["person_id"] for p in persons if p.get("split") == "holdout"}
    observed_persons = {p for row in observations for p in row.get("person_ids", [])}
    record_ids = [row.get("record_id") for row in observations]
    event_digests = [row.get("event_digest") for row in observations]
    # `speaker_connected_component` is a schema method name, not a source ID.
    raw_markers = ("mturk_agent_", "accept_deal", "reject_deal", "walk_away")
    text = path.read_text(encoding="utf-8")
    checks = {
        "person_disjoint": not bool(train & holdout),
        "person_ledger_covers_observations": observed_persons <= (train | holdout),
        "duplicate_record_ids": len(record_ids) != len(set(record_ids)),
        "duplicate_event_digests": len(event_digests) != len(set(event_digests)),
        "raw_identity_marker": any(marker in text for marker in raw_markers) or bool(re.search(r"speaker_\\d+", text)),
        "raw_text_field": any("text" in row for row in observations),
        "outcome_leak": any(row.get("outcome_in_manifest") for row in observations),
        "shared_count_declared_zero": payload.get("split", {}).get("shared_person_count") == 0,
    }
    failures = [key for key, value in checks.items() if value and key.startswith(("duplicate", "raw", "outcome"))] + [key for key in ("person_disjoint", "person_ledger_covers_observations", "shared_count_declared_zero") if not checks[key]]
    result = {
        "schema": "dmpm.r31.exp02.leakage_audit.v1",
        "status": STATUS,
        "release_gate": RELEASE_GATE,
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "counts": {"persons": len(persons), "observations": len(observations), "train_persons": len(train), "holdout_persons": len(holdout)},
        "checks": checks,
        "failures": sorted(set(failures)),
        "audit_digest": digest({"checks": checks, "counts": {"persons": len(persons), "observations": len(observations)}}),
        "limitations": ["audit is against an anonymized manifest, not a new participant cohort", "source archive pseudonyms are not real identity validation", "paired-future and causal claims remain BLOCKED"],
    }
    return result

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ledger", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args()
    result = audit(a.ledger); a.output.write_text(json.dumps(result, ensure_ascii=True, sort_keys=True, indent=2) + "\n", encoding="utf-8"); print(json.dumps({"status": result["status"], "release_gate": result["release_gate"], "failures": result["failures"]}, ensure_ascii=True))

if __name__ == "__main__": main()

