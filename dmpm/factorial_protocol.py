"""Frozen read x trust x write protocol validators.

This module is a protocol layer. It does not run a model or create results.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, Mapping

MECHANISMS = ("read_access", "trust_weight", "write_back")

@dataclass(frozen=True)
class Cell:
    read_access: bool
    trust_weight: bool
    write_back: bool
    @property
    def cell_id(self) -> str:
        return f"r{int(self.read_access)}t{int(self.trust_weight)}w{int(self.write_back)}"

CELLS = tuple(Cell(bool(r), bool(t), bool(w))
              for r in (0, 1) for t in (0, 1) for w in (0, 1))
CELL_IDS = frozenset(c.cell_id for c in CELLS)

def validate_trials(rows: Iterable[Mapping[str, object]]) -> None:
    rows = tuple(rows)
    if not rows:
        raise ValueError("empty trial ledger")
    seen = set()
    query_sets = set()
    query_identity = {}
    budgets = set()
    split_hashes = set()
    contract_hashes = set()
    seeds = set()
    for row in rows:
        required = {"cell_id","query_id","person_id","event_root","decision_ts",
                    "available_ts","label_end","split_manifest_hash","contract_hash",
                    "seed","budget","read_used","state_before_hash","state_after_hash",
                    "output_hash"}
        missing = required - row.keys()
        if missing:
            raise ValueError(f"missing fields: {sorted(missing)}")
        cid = row["cell_id"]
        if cid not in CELL_IDS:
            raise ValueError("unknown factorial cell")
        if cid in seen:
            raise ValueError("duplicate cell")
        seen.add(cid)
        query_id = str(row["query_id"])
        query_sets.add(query_id)
        identity = (str(row["person_id"]), str(row["event_root"]))
        if query_id in query_identity and query_identity[query_id] != identity:
            raise ValueError("query mixes person or event root")
        query_identity[query_id] = identity
        budgets.add(tuple(row["budget"]) if isinstance(row["budget"], (tuple, list)) else row["budget"])
        split_hashes.add(row["split_manifest_hash"])
        contract_hashes.add(row["contract_hash"])
        seed = row["seed"]
        if type(seed) is not int or seed in seeds:
            raise ValueError("seed overlap or invalid seed")
        seeds.add(seed)
        if not (row["available_ts"] <= row["decision_ts"] < row["label_end"]):
            raise ValueError("future or empty label window")
        if not isinstance(row["read_used"], bool):
            raise ValueError("read_used must be boolean")
        if not bool(cid[1] == "1") and row["read_used"]:
            raise ValueError("read used in read-disabled cell")
        if cid.endswith("w0") and row["state_before_hash"] != row["state_after_hash"]:
            raise ValueError("write-disabled state changed")
    if seen != CELL_IDS:
        raise ValueError("factorial cells incomplete")
    if len(query_sets) != 1 or len(budgets) != 1:
        raise ValueError("cells do not share query set or budget")
    if len(split_hashes) != 1 or len(contract_hashes) != 1:
        raise ValueError("hash mismatch")
    # Trust is structurally inactive without retrieval. This is a leakage check.
    by_query = {}
    for row in rows:
        if row["cell_id"].startswith("r0"):
            by_query.setdefault(row["query_id"], []).append(row)
    for values in by_query.values():
        outputs = {row["output_hash"] for row in values}
        if len(outputs) != 1:
            raise ValueError("trust leaked into read-disabled path")
