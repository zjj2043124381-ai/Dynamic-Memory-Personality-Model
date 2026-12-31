"""Strict matched-baseline report validation."""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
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
    seed_ledger_hash: str = ""
    status: str = "PROPOSED"

def validate_runs(runs: Iterable[BaselineRun]) -> None:
    runs = tuple(runs)
    if {r.strategy for r in runs} != set(ARMS) or len(runs) != len(ARMS):
        raise ValueError("baseline arms incomplete")
    if any(r.status not in {"PROPOSED", "PARTIAL", "BLOCKED", "PASS"} for r in runs):
        raise ValueError("invalid status")
    for field in ("state_repr_hash", "candidate_set_hash", "tuning_split_hash",
                  "eval_split_hash", "runtime_id", "code_commit",
                  "seed_ledger_hash"):
        values = {getattr(r, field) for r in runs}
        if not all(isinstance(value, str) and value for value in values):
            raise ValueError(f"{field} missing")
        if len(values) != 1:
            raise ValueError(f"{field} mismatch")
    for field in ("reads", "checks", "writes", "recoveries"):
        values = [getattr(r, field) for r in runs]
        if any(type(value) is not int or value < 0 for value in values):
            raise ValueError(f"{field} must be a non-negative integer")
        if len(set(values)) != 1:
            raise ValueError(f"{field} budget mismatch")
    if any(type(r.seed) is not int or r.seed < 0 for r in runs):
        raise ValueError("seed must be a non-negative integer")
    if any(not isfinite(float(r.cost)) or r.cost < 0 for r in runs):
        raise ValueError("cost must be finite and non-negative")
    metric_keys = None
    for run in runs:
        if not isinstance(run.metrics, Mapping) or not run.metrics:
            raise ValueError("metrics must be a non-empty mapping")
        keys = set(run.metrics)
        if metric_keys is None:
            metric_keys = keys
        elif keys != metric_keys:
            raise ValueError("metrics key mismatch")
        if any(not isinstance(value, (int, float)) or not isfinite(float(value))
               for value in run.metrics.values()):
            raise ValueError("metrics must be finite numbers")
