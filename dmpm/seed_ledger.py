"""Deterministic named random streams for P0 ledgers."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib
import json

PURPOSES = frozenset({"split", "train", "calibration", "eval", "bootstrap", "audit", "exogenous"})

def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)

@dataclass(frozen=True)
class SeedRecord:
    run_id: str
    namespace: str
    stream_id: str
    root_seed: int
    derived_seed: int
    purpose: str
    code_sha: str
    split_hash: str
    contract_hash: str
    def as_dict(self) -> dict[str, object]:
        return asdict(self)

def derive_seed(root_seed: int, namespace: str, stream_id: str, split_hash: str, contract_hash: str) -> int:
    if type(root_seed) is not int or root_seed < 0:
        raise ValueError("root_seed must be non-negative")
    material = "|".join((str(root_seed), namespace, stream_id, split_hash, contract_hash))
    return int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:4], "big")

def ledger_hash(records) -> str:
    rows = [r.as_dict() if isinstance(r, SeedRecord) else dict(r) for r in records]
    rows.sort(key=lambda row: (row["run_id"], row["namespace"], row["stream_id"]))
    return hashlib.sha256(canonical_json(rows).encode("utf-8")).hexdigest()

def validate_records(records) -> str:
    records = tuple(records)
    if not records:
        raise ValueError("empty seed ledger")
    seen, streams, purposes = set(), {}, set()
    for item in records:
        row = item.as_dict() if isinstance(item, SeedRecord) else dict(item)
        required = {"run_id","namespace","stream_id","root_seed","derived_seed","purpose","code_sha","split_hash","contract_hash"}
        if required - row.keys():
            raise ValueError("missing seed fields")
        key = (row["run_id"], row["namespace"], row["stream_id"])
        if key in seen:
            raise ValueError("duplicate seed stream")
        seen.add(key)
        if row["purpose"] not in PURPOSES:
            raise ValueError("unknown seed purpose")
        purposes.add(row["purpose"])
        if any(not isinstance(row[k], str) or not row[k] for k in ("run_id","namespace","stream_id","code_sha","split_hash","contract_hash")):
            raise ValueError("empty seed identity")
        if type(row["root_seed"]) is not int or not 0 <= row["root_seed"] <= 2**32 - 1:
            raise ValueError("invalid root seed")
        if type(row["derived_seed"]) is not int or not 0 <= row["derived_seed"] <= 2**32 - 1:
            raise ValueError("invalid derived seed")
        if row["derived_seed"] != derive_seed(row["root_seed"],row["namespace"],row["stream_id"],row["split_hash"],row["contract_hash"]):
            raise ValueError("derived seed mismatch")
        previous = streams.setdefault(row["stream_id"], row["run_id"])
        if previous != row["run_id"]:
            raise ValueError("stream reused across runs")
    if "exogenous" not in purposes:
        raise ValueError("missing exogenous stream")
    return ledger_hash(records)
