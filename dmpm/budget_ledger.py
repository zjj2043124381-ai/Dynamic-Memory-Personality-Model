"""Auditable allocation and actual-cost ledger for matched baselines."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math
from typing import Mapping

ARMS = ("full_read", "dynamic_q", "action_window", "context_window")
COST_KEYS = ("reads","checks","writes","recoveries","input_tokens","output_tokens","wall_ms","memory_bytes")

@dataclass(frozen=True)
class BudgetRecord:
    run_id: str
    replicate_id: str
    person_id: str
    decision_id: str
    arm_id: str
    budget_version: str
    allocation: Mapping[str, float]
    actual: Mapping[str, float]
    cost_components: Mapping[str, float]
    budget_ledger_hash: str
    runtime_lock_hash: str
    seed_ledger_hash: str
    code_sha: str
    status: str = "PROPOSED"

    def as_dict(self) -> dict[str, object]:
        return asdict(self)

def validate_records(records) -> None:
    records = tuple(records)
    if not records:
        raise ValueError("empty budget ledger")
    groups = {}
    hashes = {}
    for record in records:
        row = record.as_dict() if isinstance(record, BudgetRecord) else dict(record)
        required = set(BudgetRecord.__dataclass_fields__)
        if required - row.keys():
            raise ValueError("missing budget fields")
        if row["arm_id"] not in ARMS:
            raise ValueError("unknown baseline arm")
        key = (row["run_id"], row["replicate_id"], row["person_id"], row["decision_id"])
        if (key, row["arm_id"]) in groups:
            raise ValueError("duplicate budget arm")
        groups[(key, row["arm_id"])] = row
        for name in ("budget_ledger_hash","runtime_lock_hash","seed_ledger_hash","code_sha","run_id","replicate_id","person_id","decision_id","budget_version"):
            if not isinstance(row[name], str) or not row[name]:
                raise ValueError(f"missing budget identity: {name}")
        for mapping_name in ("allocation","actual","cost_components"):
            mapping = row[mapping_name]
            if not isinstance(mapping, Mapping):
                raise ValueError("budget vectors must be mappings")
            if mapping_name != "cost_components" and set(mapping) != set(COST_KEYS):
                raise ValueError("budget vector keys mismatch")
            if mapping_name == "cost_components" and not mapping:
                raise ValueError("cost components are required")
            for value in mapping.values():
                if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0:
                    raise ValueError("invalid budget value")
        for name in COST_KEYS:
            if float(row["actual"][name]) > float(row["allocation"][name]):
                raise ValueError("actual exceeds allocation")
        if row["status"] not in {"PROPOSED","PARTIAL","BLOCKED","PASS"}:
            raise ValueError("invalid budget status")
        for name in ("budget_ledger_hash","runtime_lock_hash","seed_ledger_hash","code_sha"):
            hashes.setdefault(name, row[name])
    for name, value in hashes.items():
        if any((r.as_dict() if isinstance(r, BudgetRecord) else r)[name] != value for r in records):
            raise ValueError(f"{name} mismatch")
    for key in {(r[0]) for r in groups}:
        arms = {arm for (group, arm) in groups if group == key}
        if arms != set(ARMS):
            raise ValueError("replicate missing baseline arm")
