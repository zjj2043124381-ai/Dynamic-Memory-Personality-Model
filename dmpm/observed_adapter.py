"""Legal observed-future adapter for public event logs.

This adapter never creates paired counterfactual utilities. It stores only
pseudonymous identifiers and provenance metadata. Raw records remain outside
the repository.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from urllib.parse import urlparse

def pseudonymize(raw_identifier: str, local_salt: str) -> str:
    if not raw_identifier or not local_salt:
        raise ValueError("raw identifier and local salt are required")
    return hashlib.sha256((local_salt + "|" + raw_identifier).encode("utf-8")).hexdigest()

@dataclass(frozen=True)
class ObservedFutureRecord:
    dataset_id: str
    dataset_version: str
    terms_url: str
    terms_version: str
    consent_ref: str
    person_pseudo: str
    decision_id: str
    event_root: str
    source_cluster: str
    paraphrase_cluster: str
    decision_ts: float
    available_at: float
    label_end: float
    observed_action: str
    outcome: float
    service_ok: bool
    input_hash: str
    runtime_lock_hash: str
    seed_ledger_hash: str
    budget_ledger_hash: str
    code_sha: str
    result_hash: str
    label_status: str = "observed_future"

    def as_dict(self) -> dict[str, object]:
        return asdict(self)

def validate_observed(records) -> None:
    records = tuple(records)
    if not records:
        raise ValueError("empty observed ledger")
    seen = set()
    for record in records:
        row = record.as_dict() if isinstance(record, ObservedFutureRecord) else dict(record)
        required = set(ObservedFutureRecord.__dataclass_fields__)
        if required - row.keys():
            raise ValueError("missing observed fields")
        if row["label_status"] != "observed_future":
            raise ValueError("observed adapter cannot create paired labels")
        if any(not isinstance(row[name], str) or not row[name]
               for name in ("dataset_id","dataset_version","terms_version","consent_ref",
                            "person_pseudo","decision_id","event_root","source_cluster",
                            "paraphrase_cluster","observed_action","input_hash",
                            "runtime_lock_hash","seed_ledger_hash","budget_ledger_hash",
                            "code_sha","result_hash")):
            raise ValueError("missing observed identity")
        parsed = urlparse(row["terms_url"])
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("terms_url must be HTTPS")
        key = (row["dataset_id"], row["dataset_version"], row["person_pseudo"], row["decision_id"])
        if key in seen:
            raise ValueError("duplicate observed decision")
        seen.add(key)
        if not (row["available_at"] <= row["decision_ts"] < row["label_end"]):
            raise ValueError("invalid observed time window")
        if not math.isfinite(float(row["outcome"])):
            raise ValueError("outcome must be finite")
        if type(row["service_ok"]) is not bool:
            raise ValueError("service_ok must be boolean")

def manifest(records) -> str:
    validate_observed(records)
    rows = [r.as_dict() if isinstance(r, ObservedFutureRecord) else dict(r) for r in records]
    return json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
