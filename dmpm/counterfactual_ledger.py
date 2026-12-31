"""Person-level future counterfactual ledger and value labels."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from math import isfinite

@dataclass(frozen=True)
class CounterfactualRecord:
    run_id: str
    person_id: str
    decision_id: str
    event_root: str
    source_cluster: str
    paraphrase_cluster: str
    decision_ts: float
    available_at: float
    label_end: float
    state_before_hash: str
    policy_arm: str
    read_action: str
    trust_weight: float
    write_action: str
    forget_action: str
    restore_action: str
    rng_namespace: str
    seed_ledger_hash: str
    budget_ledger_hash: str
    runtime_lock_hash: str
    code_sha: str
    utility_execute: float | None
    utility_skip: float | None
    utility_keep: float | None
    utility_omit: float | None
    utility_restore: float | None
    service_ok: bool | None
    label_status: str
    result_hash: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)

def labels(record: CounterfactualRecord) -> dict[str, float | int]:
    if record.utility_execute is None or record.utility_skip is None:
        raise ValueError("paired future utilities are required")
    if record.utility_keep is None or record.utility_omit is None or record.utility_restore is None:
        raise ValueError("damage utilities are required")
    return {
        "delta_v": record.utility_execute - record.utility_skip,
        "damage_omit": max(0.0, record.utility_keep - record.utility_omit),
        "damage_restore": max(0.0, record.utility_skip - record.utility_restore),
        "service": int(record.service_ok) if record.service_ok is not None else -1,
    }

def validate_records(records) -> None:
    records = tuple(records)
    if not records:
        raise ValueError("empty counterfactual ledger")
    identities = {}
    hashes = {}
    for record in records:
        row = record.as_dict() if isinstance(record, CounterfactualRecord) else dict(record)
        required = set(CounterfactualRecord.__dataclass_fields__)
        if required - row.keys():
            raise ValueError("missing counterfactual fields")
        key = (row["run_id"], row["decision_id"], row["policy_arm"])
        if key in identities:
            raise ValueError("duplicate counterfactual record")
        identity = (row["person_id"], row["event_root"], row["source_cluster"], row["paraphrase_cluster"])
        identities[key] = identity
        prior = identities.setdefault((row["run_id"], row["decision_id"]), identity)
        if prior != identity:
            raise ValueError("decision identity mismatch")
        for name in ("run_id","person_id","decision_id","event_root","source_cluster","paraphrase_cluster",
                     "state_before_hash","policy_arm","read_action","write_action","forget_action",
                     "restore_action","rng_namespace","seed_ledger_hash","budget_ledger_hash",
                     "runtime_lock_hash","code_sha","label_status","result_hash"):
            if not isinstance(row[name], str) or not row[name]:
                raise ValueError(f"missing identity: {name}")
        if row["label_status"] not in {"paired_future", "observed_future"}:
            raise ValueError("invalid label status")
        if not (row["available_at"] <= row["decision_ts"] < row["label_end"]):
            raise ValueError("future or empty label window")
        if not 0.0 <= float(row["trust_weight"]) <= 1.0:
            raise ValueError("invalid trust weight")
        for name in ("decision_ts","available_at","label_end","trust_weight",
                     "utility_execute","utility_skip","utility_keep","utility_omit","utility_restore"):
            value = row[name]
            if value is not None and not isfinite(float(value)):
                raise ValueError(f"non-finite field: {name}")
        if row["service_ok"] is not None and type(row["service_ok"]) is not bool:
            raise ValueError("service_ok must be boolean")
        if row["label_status"] == "paired_future":
            if any(row[name] is None for name in ("utility_execute","utility_skip","utility_keep","utility_omit","utility_restore")):
                raise ValueError("paired future branch incomplete")
        hashes.setdefault("runtime_lock_hash", row["runtime_lock_hash"])
        hashes.setdefault("budget_ledger_hash", row["budget_ledger_hash"])
        hashes.setdefault("seed_ledger_hash", row["seed_ledger_hash"])
        hashes.setdefault("code_sha", row["code_sha"])
    for name, value in hashes.items():
        if any((r.as_dict() if isinstance(r, CounterfactualRecord) else r)[name] != value for r in records):
            raise ValueError(f"{name} mismatch")


def validate_split_closure(records, split_by_person: dict[str, str]) -> None:
    """Reject person/event/source/paraphrase identities crossing split labels."""
    records = tuple(records)
    seen = {}
    for record in records:
        row = record.as_dict() if isinstance(record, CounterfactualRecord) else dict(record)
        if row["person_id"] not in split_by_person:
            raise ValueError("missing person split")
        split = split_by_person[row["person_id"]]
        for field in ("person_id", "event_root", "source_cluster", "paraphrase_cluster"):
            key = row[field]
            previous = seen.setdefault((field, key), split)
            if previous != split:
                raise ValueError(f"{field} crosses split")
