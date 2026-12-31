"""Strict matched-baseline report validation."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping, Iterable

ARMS = ("full_read", "dynamic_q", "action_window", "context_window")

@dataclass(frozen=True)
class BaselineRun:
    strategy: str
    state_repr_hash: str
    candidate_set_hash: str
    tuning_split_hash: str
    eval_split_hash: str
    reads: int
    checks: int
    writes: int
    recoveries: int
    cost: float
    seed: int
    runtime_id: str
    code_commit: str
    metrics: Mapping[str, float]
    status: str = "PROPOSED"

def validate_runs(runs: Iterable[BaselineRun]) -> None:
    runs = tuple(runs)
    if {r.strategy for r in runs} != set(ARMS) or len(runs) != len(ARMS):
        raise ValueError("baseline arms incomplete")
    if any(r.status not in {"PROPOSED", "PARTIAL", "BLOCKED", "PASS"} for r in runs):
        raise ValueError("invalid status")
    for field in ("state_repr_hash","candidate_set_hash","tuning_split_hash","eval_split_hash","runtime_id","code_commit"):
        if len({getattr(r, field) for r in runs}) != 1:
            raise ValueError(f"{field} mismatch")
    for field in ("reads","checks","writes","recoveries"):
        if len({getattr(r, field) for r in runs}) != 1:
            raise ValueError(f"{field} budget mismatch")
    if any(r.cost < 0 for r in runs):
        raise ValueError("negative cost")
    if len({r.seed for r in runs}) != len(runs):
        raise ValueError("seed overlap")
    if any(not isinstance(r.metrics, Mapping) for r in runs):
        raise ValueError("metrics must be mapping")
