"""Legal public manifest import and explicit synthetic fixture helpers."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib
import re

_HEX64 = re.compile(r"^[0-9a-f]{64}$")

@dataclass(frozen=True)
class PublicObservedRecord:
    dataset_id: str
    corpus_version: str
    license_id: str
    source_url: str
    person_id: str
    event_root: str
    decision_id: str
    source_cluster: str
    paraphrase_cluster: str
    ordinal_index: int
    available_at: int | None
    label_end: int | None
    observation_hash: str
    preprocessing_hash: str
    input_hash: str
    split_hash: str
    label_status: str = "observed_future"
    synthetic_fixture: bool = False
    def as_dict(self) -> dict[str, object]:
        return asdict(self)

def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def import_observed_rows(rows, *, dataset_id: str, corpus_version: str,
                         license_id: str, source_url: str,
                         preprocessing_hash: str, input_hash: str,
                         split_hash: str) -> tuple[PublicObservedRecord, ...]:
    if not all(isinstance(v, str) and v for v in
               (dataset_id, corpus_version, license_id, source_url,
                preprocessing_hash, input_hash, split_hash)):
        raise ValueError("dataset and license metadata are required")
    out, seen = [], set()
    for row in rows:
        required = {"person_id","event_root","decision_id","source_cluster",
                    "paraphrase_cluster","ordinal_index","observation"}
        if required - row.keys():
            raise ValueError("public row missing required field")
        key = (row["person_id"], row["decision_id"])
        if key in seen:
            raise ValueError("duplicate public decision")
        seen.add(key)
        if type(row["ordinal_index"]) is not int or row["ordinal_index"] < 0:
            raise ValueError("ordinal_index must be non-negative integer")
        if any(not isinstance(row[k], str) or not row[k] for k in
               ("person_id","event_root","decision_id","source_cluster","paraphrase_cluster")):
            raise ValueError("public identity fields are required")
        if not isinstance(row["observation"], str):
            raise ValueError("observation must be text before hashing")
        out.append(PublicObservedRecord(
            dataset_id, corpus_version, license_id, source_url,
            row["person_id"], row["event_root"], row["decision_id"],
            row["source_cluster"], row["paraphrase_cluster"], row["ordinal_index"],
            row.get("available_at"), row.get("label_end"),
            _hash_text(row["observation"]), preprocessing_hash, input_hash, split_hash))
    return tuple(out)

def validate_observed_records(records) -> None:
    seen = set()
    for record in tuple(records):
        row = record.as_dict() if isinstance(record, PublicObservedRecord) else dict(record)
        if row.get("label_status") != "observed_future" or row.get("synthetic_fixture"):
            raise ValueError("public rows cannot be synthetic or paired counterfactuals")
        key = (row["person_id"], row["decision_id"])
        if key in seen:
            raise ValueError("duplicate public decision")
        seen.add(key)
        if not _HEX64.fullmatch(row["observation_hash"]):
            raise ValueError("invalid observation hash")
        if row["available_at"] is not None and row["label_end"] is not None and row["available_at"] > row["label_end"]:
            raise ValueError("invalid public time window")

def synthetic_fixture() -> tuple[dict[str, object], ...]:
    out = []
    for person in ("p01", "p02"):
        for index in range(2):
            decision = f"{person}-d{index}"
            out.append({
                "synthetic_fixture": True, "dataset_id": "casino-schema-fixture",
                "corpus_version": "fixture-1", "license_id": "CC-BY-4.0-example-only",
                "person_id": person, "event_root": f"{person}-dialogue",
                "decision_id": decision, "source_cluster": "fixture-source",
                "paraphrase_cluster": decision, "decision_ts": 2, "available_at": 1,
                "label_end": 3, "utility_execute": 3.0, "utility_skip": 1.0,
                "utility_keep": 2.0, "utility_omit": -1.0, "utility_restore": 0.0,
                "service_ok": True, "label_status": "paired_future",
                "input_hash": "a"*64, "split_hash": "b"*64, "code_sha": "c"*40,
                "runtime_lock_hash": "d"*64, "seed_ledger_hash": "e"*64,
                "budget_ledger_hash": "f"*64,
                "result_hash": hashlib.sha256(decision.encode()).hexdigest(),
            })
    return tuple(out)
