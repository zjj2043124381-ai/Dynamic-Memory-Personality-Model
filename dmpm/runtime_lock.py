"""Locked runtime descriptor for reproducible P0 runs."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib
import json
import re

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SENSITIVE = re.compile(r"(token|password|secret|api[_-]?key)", re.I)

def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)

@dataclass(frozen=True)
class RuntimeLock:
    schema_version: str
    python_version: str
    platform: str
    dependencies_hash: str
    package_lock: str
    git_commit: str
    command: str
    input_hash: str
    env_hash: str
    status: str = "LOCKED"
    dirty: bool = False

    def as_dict(self) -> dict[str, object]:
        return asdict(self)

    def fingerprint(self) -> str:
        return hashlib.sha256(canonical_json(self.as_dict()).encode("utf-8")).hexdigest()

def validate_lock(lock: RuntimeLock) -> str:
    values = lock.as_dict()
    for name in ("schema_version", "python_version", "platform", "package_lock",
                 "git_commit", "command", "input_hash", "env_hash"):
        if not isinstance(values[name], str) or not values[name]:
            raise ValueError(f"missing runtime field: {name}")
    if lock.status != "LOCKED" or lock.dirty:
        raise ValueError("runtime is not locked")
    for name in ("dependencies_hash", "input_hash", "env_hash"):
        if not _HEX64.fullmatch(getattr(lock, name)):
            raise ValueError(f"invalid {name}")
    if _SENSITIVE.search(lock.command) or _SENSITIVE.search(lock.package_lock):
        raise ValueError("sensitive material in runtime lock")
    return lock.fingerprint()
