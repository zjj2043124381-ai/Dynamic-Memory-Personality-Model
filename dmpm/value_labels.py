"""Counterfactual value, damage and service labels.

Labels are pure functions over a frozen future window. They do not fit a model.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True)
class ValueLabel:
    delta_v: float
    damage_omit: float
    damage_restore: float
    service: int

def make_label(*, utility_read: float, utility_skip: float,
               utility_keep: float, utility_omit: float,
               utility_restore: float, service_ok: bool) -> ValueLabel:
    values = (utility_read, utility_skip, utility_keep, utility_omit, utility_restore)
    if not all(isfinite(v) for v in values):
        raise ValueError("utility must be finite")
    if type(service_ok) is not bool:
        raise ValueError("service_ok must be boolean")
    return ValueLabel(
        delta_v=utility_read - utility_skip,
        damage_omit=max(0.0, utility_keep - utility_omit),
        damage_restore=max(0.0, utility_skip - utility_restore),
        service=int(service_ok),
    )

def validate_label_rows(rows) -> None:
    rows = tuple(rows)
    if not rows:
        raise ValueError("empty value-label ledger")
    for row in rows:
        required = {"person_id","event_root","decision_ts","label_end","label_status",
                    "delta_v","damage_omit","damage_restore","service"}
        missing = required - row.keys()
        if missing:
            raise ValueError(f"missing fields: {sorted(missing)}")
        if row["decision_ts"] >= row["label_end"]:
            raise ValueError("label window is empty or in the past")
        if row["label_status"] not in {"paired_future", "observed_future"}:
            raise ValueError("unapproved label status")
        if any(not isfinite(float(row[k])) for k in ("delta_v","damage_omit","damage_restore")):
            raise ValueError("non-finite label")
        if float(row["damage_omit"]) < 0 or float(row["damage_restore"]) < 0:
            raise ValueError("damage must be non-negative")
        if row["service"] not in (0, 1, False, True):
            raise ValueError("service must be binary")

def brier(probabilities, outcomes) -> float:
    p, y = tuple(probabilities), tuple(outcomes)
    if len(p) != len(y) or not p:
        raise ValueError("probability/outcome length mismatch")
    if any(not isfinite(float(v)) or not 0 <= float(v) <= 1 for v in p):
        raise ValueError("probability out of range")
    if any(not isfinite(float(v)) or float(v) not in (0.0, 1.0) for v in y):
        raise ValueError("outcome must be binary")
    return sum((float(a)-float(b))**2 for a,b in zip(p,y)) / len(p)

def ece(probabilities, outcomes, bins: int = 10) -> float:
    p, y = tuple(map(float, probabilities)), tuple(map(float, outcomes))
    if type(bins) is not int or len(p) != len(y) or not p or bins < 1:
        raise ValueError("invalid calibration input")
    if any(not isfinite(v) or v < 0 or v > 1 for v in p):
        raise ValueError("probability out of range")
    if any(not isfinite(v) or v not in (0.0, 1.0) for v in y):
        raise ValueError("outcome must be binary")
    total = len(p)
    error = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        idx = [j for j, value in enumerate(p) if lo <= value < hi or (i == bins-1 and value == hi)]
        if idx:
            error += len(idx) / total * abs(sum(p[j] for j in idx)/len(idx) - sum(y[j] for j in idx)/len(idx))
    return error
