"""Matched-budget ledger for baseline comparisons."""
from __future__ import annotations

from dataclasses import dataclass

BASELINES = ("full_read", "dynamic_q", "action_window", "context_window")


@dataclass(frozen=True)
class BudgetLedger:
    name: str
    read: int
    verification: int
    write: int
    recovery: int
    tuning: int
    runtime: float
    seed: int
    split_manifest_hash: str


def validate_ledgers(rows: tuple[BudgetLedger, ...]) -> None:
    rows = tuple(rows)
    if {row.name for row in rows} != set(BASELINES) or len(rows) != len(BASELINES):
        raise ValueError("baseline set is incomplete")
    for field in ("read", "verification", "write", "recovery", "tuning"):
        if len({getattr(row, field) for row in rows}) != 1:
            raise ValueError("budget mismatch")
    if len({row.seed for row in rows}) != len(rows):
        raise ValueError("seed overlap")
    if len({row.split_manifest_hash for row in rows}) != 1:
        raise ValueError("split manifest mismatch")
    if any(row.runtime < 0 for row in rows):
        raise ValueError("runtime cannot be negative")
