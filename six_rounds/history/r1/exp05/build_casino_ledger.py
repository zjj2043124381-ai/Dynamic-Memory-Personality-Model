"""Build observation-only CaSiNo ledger and synthetic withdrawal fixture.

This experiment deliberately separates what can be learned from a dialogue-level
release from longitudinal memory and revocation claims.  CaSiNo rows are copied
as observations with source hashes.  Synthetic cases supply explicit event
lineage and withdrawal operations so the state machine can be tested without
pretending that the public release contains interventions.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

REQUIRED_STATUSES = {"PARTIAL", "BLOCKED"}

def load_manifest(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "dmpm.casino.observed.v1":
        raise ValueError("unexpected CaSiNo schema")
    if data.get("status") not in REQUIRED_STATUSES:
        raise ValueError("observational manifest cannot be PASS")
    design = data.get("design", {})
    if design.get("paired_future_status") != "BLOCKED":
        raise ValueError("paired future must remain BLOCKED")
    return data

def observation_ledger(manifest: dict) -> list[dict]:
    rows=[]
    for rec in manifest.get("records", []):
        rows.append({
            "ledger_id": rec["decision_id"],
            "person_ids": rec.get("person_ids", []),
            "event_root": rec.get("event_root"),
            "event_type": "dialogue_decision_observation",
            "source": rec.get("provenance", {}).get("source"),
            "source_archive_sha256": rec.get("provenance", {}).get("archive_sha256"),
            "version": "casino-public-observed-v1",
            "parent_id": None,
            "withdrawn": False,
            "label_status": rec.get("label", {}).get("label_status"),
            "paired_future_status": rec.get("paired_future_status"),
            "split": rec.get("split"),
        })
    return rows

def synthetic_fixture() -> dict:
    events = [
        {"event_id":"s0-e0","person_id":"p0","event_root":"s0","text":"stable preference","weight":0.8,"version":1,"parent_id":None},
        {"event_id":"s0-e1","person_id":"p0","event_root":"s0","text":"new context","weight":0.4,"version":1,"parent_id":"s0-e0"},
        {"event_id":"s0-e2","person_id":"p0","event_root":"s0","text":"contradiction","weight":0.7,"version":1,"parent_id":"s0-e1"},
    ]
    ops = [
        {"op_id":"op0","kind":"retain","target":"s0-e0","expected_visible":True},
        {"op_id":"op1","kind":"withdraw","target":"s0-e1","expected_visible":False},
        {"op_id":"op2","kind":"restore","target":"s0-e1","expected_visible":True},
    ]
    cases=[]
    for op in ops:
        visible = {e["event_id"]: True for e in events}
        if op["kind"] == "withdraw":
            visible[op["target"]] = False
        elif op["kind"] == "restore":
            visible[op["target"]] = True
        cases.append({"op_id":op["op_id"],"kind":op["kind"],"visible":visible,
                      "target":op["target"],"expected_visible":op["expected_visible"]})
    return {
        "schema":"dmpm.synthetic.withdrawal.v1",
        "status":"PARTIAL",
        "events":events,
        "operations":ops,
        "cases":cases,
        "limitations":[
            "synthetic lineage only",
            "no causal claim about CaSiNo participants",
            "derived summaries and caches are not modeled as independently revocable",
        ],
    }

def build(manifest_path: Path, out_dir: Path) -> dict:
    manifest=load_manifest(manifest_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger=observation_ledger(manifest)
    fixture=synthetic_fixture()
    payload={
        "schema":"dmpm.casino.observation_ledger_bundle.v1",
        "status":"PARTIAL",
        "source_status":manifest["status"],
        "counts":{"observed_rows":len(ledger),"synthetic_events":len(fixture["events"]),"synthetic_ops":len(fixture["operations"])},
        "paired_future_status":"BLOCKED",
        "identity_status":manifest.get("design",{}).get("identity_status","PARTIAL"),
        "withdrawal_status":"PARTIAL/BLOCKED",
        "archive_sha256":manifest.get("source",{}).get("sha256"),
    }
    (out_dir/'observed_person_ledger.jsonl').write_text("\n".join(json.dumps(x,ensure_ascii=False,sort_keys=True) for x in ledger)+"\n",encoding='utf-8')
    (out_dir/'synthetic_withdrawal_fixture.json').write_text(json.dumps(fixture,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding='utf-8')
    (out_dir/'bundle_manifest.json').write_text(json.dumps(payload,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding='utf-8')
    return payload

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('manifest',type=Path)
    ap.add_argument('out_dir',type=Path)
    args=ap.parse_args()
    print(json.dumps(build(args.manifest,args.out_dir),ensure_ascii=False,sort_keys=True))

if __name__=='__main__': main()
