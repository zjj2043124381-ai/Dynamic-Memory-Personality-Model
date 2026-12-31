"""Round 2 CaSiNo observation ledger with person-grouped holdout and revocation fixture.

This package only uses the public dialogue archive as an observational source. It
constructs a deterministic connected-component split over archive-local speaker
IDs to prevent a speaker appearing in both train and holdout. It does not create
longitudinal identities or causal interventions. Synthetic events provide an
explicit withdrawal graph with derived cache nodes so revocation coverage can be
unit-tested without claiming that CaSiNo contains interventions.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

REQUIRED = {"PARTIAL", "BLOCKED"}

def load_manifest(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "dmpm.casino.observed.v1":
        raise ValueError("unexpected schema")
    if data.get("status") not in REQUIRED:
        raise ValueError("observational source cannot PASS")
    design = data.get("design", {})
    if design.get("paired_future_status") != "BLOCKED":
        raise ValueError("paired_future_status must be BLOCKED")
    return data

class DSU:
    def __init__(self): self.p = {}
    def add(self, x): self.p.setdefault(x, x)
    def find(self, x):
        self.add(x)
        if self.p[x] != x: self.p[x] = self.find(self.p[x])
        return self.p[x]
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb: self.p[rb] = ra

def person_components(records: list[dict]) -> dict[str, str]:
    d = DSU()
    for rec in records:
        ids = [str(x) for x in rec.get("person_ids", [])]
        for x in ids: d.add(x)
        for x in ids[1:]: d.union(ids[0], x)
    roots = {x: d.find(x) for x in d.p}
    return roots

def grouped_split(records: list[dict], seed: int = 20270102, holdout_mod: int = 5) -> tuple[list[dict], dict]:
    comp = person_components(records)
    # Stable component assignment, independent of Python hash randomization.
    labels = {}
    for root in sorted(set(comp.values())):
        digest = hashlib.sha256(f"{seed}:{root}".encode()).hexdigest()
        labels[root] = "holdout" if int(digest[:8], 16) % holdout_mod == 0 else "train"
    out = []
    for rec in records:
        ids = [str(x) for x in rec.get("person_ids", [])]
        roots = {comp.get(x, x) for x in ids}
        split = labels[next(iter(roots))] if roots else "train"
        out.append({
            "ledger_id": rec["decision_id"],
            "person_ids": ids,
            "event_root": rec.get("event_root"),
            "event_type": "dialogue_decision_observation",
            "source": rec.get("provenance", {}).get("source"),
            "source_archive_sha256": rec.get("provenance", {}).get("archive_sha256"),
            "version": "casino-public-observed-v2-person-grouped",
            "parent_id": None,
            "withdrawn": False,
            "label_status": rec.get("label", {}).get("label_status"),
            "paired_future_status": "BLOCKED",
            "split": split,
            "group_key": next(iter(roots)) if roots else None,
        })
    train_people, hold_people = set(), set()
    for rec in out:
        (hold_people if rec["split"] == "holdout" else train_people).update(rec["person_ids"])
    overlap = train_people & hold_people
    if overlap: raise AssertionError(f"person leakage: {sorted(overlap)[:3]}")
    return out, {"components": len(labels), "train_rows": sum(x["split"] == "train" for x in out), "holdout_rows": sum(x["split"] == "holdout" for x in out), "train_people": len(train_people), "holdout_people": len(hold_people), "person_overlap": len(overlap), "seed": seed}

def synthetic_fixture() -> dict:
    events = [
      {"event_id":"p0-e0","person_id":"p0","event_root":"r0","text":"stable preference","version":1,"parent_id":None,"derived_from":[]},
      {"event_id":"p0-e1","person_id":"p0","event_root":"r0","text":"new context","version":1,"parent_id":"p0-e0","derived_from":["p0-e0"]},
      {"event_id":"p0-sum1","person_id":"p0","event_root":"r0","text":"summary","version":1,"parent_id":None,"derived_from":["p0-e0","p0-e1"],"cache_kind":"summary"},
      {"event_id":"p0-e2","person_id":"p0","event_root":"r0","text":"contradiction","version":1,"parent_id":"p0-e1","derived_from":["p0-e1"]},
    ]
    operations = [
      {"op_id":"retain-0","kind":"retain","target":"p0-e0","expected_visible":True},
      {"op_id":"withdraw-1","kind":"withdraw","target":"p0-e1","cascade":True,"expected_visible":False},
      {"op_id":"restore-1","kind":"restore","target":"p0-e1","cascade":True,"expected_visible":True},
    ]
    cases=[]
    for op in operations:
        visible={e["event_id"]: True for e in events}
        if op["kind"] == "withdraw":
            target=op["target"]
            affected={target}
            changed=True
            while changed:
                changed=False
                for e in events:
                    if any(x in affected for x in e.get("derived_from", [])) or e.get("parent_id") in affected:
                        if e["event_id"] not in affected: affected.add(e["event_id"]); changed=True
            for x in affected: visible[x] = False
        elif op["kind"] == "restore":
            visible[op["target"]] = True
        cases.append({"op_id":op["op_id"],"kind":op["kind"],"target":op["target"],"visible":visible,"expected_visible":op["expected_visible"]})
    return {"schema":"dmpm.synthetic.withdrawal.v2","status":"PARTIAL","events":events,"operations":operations,"cases":cases,"limitations":["synthetic lineage only","CaSiNo has no prospective intervention or reliable longitudinal identity","derived summaries/caches require explicit cascade policy","withdrawal and paired-future remain BLOCKED/PARTIAL"]}

def build(manifest_path: Path, out_dir: Path) -> dict:
    manifest=load_manifest(manifest_path)
    records=manifest.get("records", [])
    ledger, split=grouped_split(records)
    fixture=synthetic_fixture()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir/'observed_person_grouped_ledger.jsonl').write_text("\n".join(json.dumps(x,ensure_ascii=False,sort_keys=True) for x in ledger)+"\n",encoding='utf-8')
    (out_dir/'synthetic_withdrawal_fixture.json').write_text(json.dumps(fixture,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding='utf-8')
    payload={"schema":"dmpm.casino.observation_ledger_bundle.v2","status":"PARTIAL","source_status":manifest["status"],"split":split,"paired_future_status":"BLOCKED","identity_status":"PARTIAL","withdrawal_status":"PARTIAL/BLOCKED","archive_sha256":manifest.get("source",{}).get("sha256"),"limitations":["observational dialogue-level proxy","no timestamps or prospective intervention","archive-local speaker IDs","no real longitudinal person holdout"]}
    (out_dir/'bundle_manifest.json').write_text(json.dumps(payload,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding='utf-8')
    return payload

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('manifest',type=Path); ap.add_argument('out_dir',type=Path); args=ap.parse_args(); print(json.dumps(build(args.manifest,args.out_dir),ensure_ascii=False,sort_keys=True))
if __name__=='__main__': main()
