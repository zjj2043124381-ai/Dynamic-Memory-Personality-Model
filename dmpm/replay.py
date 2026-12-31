"""Exact replay and independent implementation comparison gates."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib
import json
import math

def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)

def result_hash(value) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()

@dataclass(frozen=True)
class ReplayRecord:
    run_id: str
    input_hash: str
    split_hash: str
    seed_ledger_hash: str
    budget_ledger_hash: str
    runtime_lock_hash: str
    code_sha: str
    command: str
    implementation_id: str
    result_hash: str
    status: str = "PROPOSED"

    def as_dict(self) -> dict[str, object]:
        return asdict(self)

def validate_replay(expected: ReplayRecord, actual: ReplayRecord) -> None:
    fields = ("run_id","input_hash","split_hash","seed_ledger_hash","budget_ledger_hash",
              "runtime_lock_hash","code_sha","command","implementation_id")
    for field in fields:
        if getattr(expected, field) != getattr(actual, field):
            raise ValueError(f"replay metadata mismatch: {field}")
    if expected.result_hash != actual.result_hash:
        raise ValueError("exact replay result mismatch")

def _compare(left, right, path, errors, max_abs, max_rel, atol, rtol):
    if isinstance(left, dict) or isinstance(right, dict):
        if not isinstance(left, dict) or not isinstance(right, dict) or set(left) != set(right):
            errors.append(path or "$")
            return max_abs, max_rel
        for key in sorted(left):
            max_abs, max_rel = _compare(left[key], right[key], f"{path}.{key}", errors, max_abs, max_rel, atol, rtol)
        return max_abs, max_rel
    if isinstance(left, list) or isinstance(right, list):
        if not isinstance(left, list) or not isinstance(right, list) or len(left) != len(right):
            errors.append(path or "$")
            return max_abs, max_rel
        for index, (a, b) in enumerate(zip(left, right)):
            max_abs, max_rel = _compare(a, b, f"{path}[{index}]", errors, max_abs, max_rel, atol, rtol)
        return max_abs, max_rel
    if isinstance(left, bool) or isinstance(right, bool) or not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
        if left != right:
            errors.append(path or "$")
        return max_abs, max_rel
    if not math.isfinite(float(left)) or not math.isfinite(float(right)):
        errors.append(path or "$")
        return max_abs, max_rel
    absolute = abs(float(left) - float(right))
    relative = absolute / max(abs(float(right)), 1e-12)
    if absolute > max_abs:
        max_abs = absolute
    if relative > max_rel:
        max_rel = relative
    if absolute > atol + rtol * abs(float(right)):
        errors.append(path or "$")
    return max_abs, max_rel

def dual_compare(left, right, *, atol: float, rtol: float) -> dict[str, object]:
    if atol < 0 or rtol < 0:
        raise ValueError("tolerances must be non-negative")
    errors = []
    max_abs, max_rel = _compare(left, right, "", errors, 0.0, 0.0, atol, rtol)
    if errors:
        raise ValueError(f"independent implementations disagree at {len(errors)} paths")
    return {"max_abs": max_abs, "max_rel": max_rel, "agreement_hash": result_hash(left)}
