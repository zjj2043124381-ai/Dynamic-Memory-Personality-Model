"""Deterministic run manifest for DMPM experiments.

The manifest is deliberately small and dependency free.  It records the
runtime, seed, budget, replay command and output digests needed to reproduce a
run.  It does not turn a missing artifact into a pass.  ``PARTIAL`` and
``BLOCKED`` are first class states and are retained during validation and
round trips.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


SCHEMA = "dmpm.experiment_manifest.v1"
STATUSES = frozenset({"PASS", "PARTIAL", "BLOCKED"})


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      sort_keys=True, separators=(",", ":"))


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def runtime_snapshot(*, python: str | None = None,
                     platform_name: str | None = None) -> dict[str, str]:
    """Return stable runtime fields without importing optional packages."""
    return {
        "python": python or sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform_name or platform.platform(),
    }


@dataclass
class ExperimentManifest:
    experiment_id: str
    seed: int
    budget: dict[str, Any]
    replay: dict[str, Any]
    inputs: dict[str, str]
    outputs: dict[str, str]
    runtime: dict[str, str] = field(default_factory=runtime_snapshot)
    dependencies: dict[str, str] = field(default_factory=dict)
    status: str = "PARTIAL"
    notes: tuple[str, ...] = ()
    schema: str = SCHEMA

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.schema != SCHEMA:
            raise ValueError("unsupported experiment manifest schema")
        if not isinstance(self.experiment_id, str) or not self.experiment_id.strip():
            raise ValueError("experiment_id must be a non-empty string")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        if not isinstance(self.status, str) or self.status not in STATUSES:
            raise ValueError("status must be PASS, PARTIAL or BLOCKED")
        for name, value in (("budget", self.budget), ("replay", self.replay),
                            ("inputs", self.inputs), ("outputs", self.outputs),
                            ("runtime", self.runtime),
                            ("dependencies", self.dependencies)):
            if not isinstance(value, dict):
                raise ValueError(f"{name} must be an object")
        for name, value in (("runtime", self.runtime), ("dependencies", self.dependencies)):
            if any(not isinstance(key, str) or not isinstance(item, str)
                   for key, item in value.items()):
                raise ValueError(f"{name} entries must map strings to strings")
        for name, value in (("inputs", self.inputs), ("outputs", self.outputs)):
            for key, digest in value.items():
                if not isinstance(key, str) or not isinstance(digest, str) or not digest:
                    raise ValueError(f"{name} entries must map strings to digests")
        if not isinstance(self.notes, tuple) or any(not isinstance(x, str) for x in self.notes):
            raise ValueError("notes must be a tuple of strings")
        # A PASS run must identify a replay command and at least one output.
        # Missing evidence is represented by PARTIAL/BLOCKED instead.
        if self.status == "PASS":
            command = self.replay.get("command")
            if not isinstance(command, str) or not command.strip():
                raise ValueError("PASS requires replay.command")
            if not self.outputs:
                raise ValueError("PASS requires output digests")
        # A quantized wire log can collapse two distinct raw timestamps.  The
        # replay contract therefore needs both hashes and an explicit policy.
        # A collision witness keeps the run BLOCKED/PARTIAL until the policy
        # has been applied and independently replayed.
        if "wire_log_hash" in self.replay:
            for key in ("raw_replay_hash", "collision_policy"):
                if not isinstance(self.replay.get(key), str) or not self.replay[key]:
                    raise ValueError(f"quantized replay requires replay.{key}")
            if self.replay.get("collision_witness") and self.status == "PASS":
                raise ValueError("quantization collision witness cannot be PASS")

    def as_dict(self, *, include_manifest_hash: bool = True) -> dict[str, Any]:
        row: dict[str, Any] = {
            "schema": self.schema,
            "experiment_id": self.experiment_id,
            "seed": self.seed,
            "runtime": dict(self.runtime),
            "dependencies": dict(self.dependencies),
            "budget": dict(self.budget),
            "replay": dict(self.replay),
            "inputs": dict(self.inputs),
            "outputs": dict(self.outputs),
            "status": self.status,
            "notes": list(self.notes),
        }
        if include_manifest_hash:
            row["manifest_hash"] = _digest(row)
        return row

    @property
    def manifest_hash(self) -> str:
        return _digest(self.as_dict(include_manifest_hash=False))

    def to_json(self) -> str:
        return _canonical(self.as_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ExperimentManifest":
        if not isinstance(value, Mapping):
            raise ValueError("manifest must be an object")
        expected = {
            "schema", "experiment_id", "seed", "runtime", "dependencies",
            "budget", "replay", "inputs", "outputs", "status", "notes",
            "manifest_hash",
        }
        if set(value) != expected:
            raise ValueError("manifest fields do not match schema")
        body = {key: value[key] for key in expected if key != "manifest_hash"}
        if value["manifest_hash"] != _digest(body):
            raise ValueError("manifest hash mismatch")
        notes = body["notes"]
        if not isinstance(notes, list):
            raise ValueError("notes must be a list in JSON")
        body["notes"] = tuple(notes)
        return cls(**body)

    @classmethod
    def from_json(cls, payload: str | bytes) -> "ExperimentManifest":
        try:
            value = json.loads(payload)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid manifest JSON") from exc
        return cls.from_dict(value)

    def write(self, path: str | Path) -> Path:
        target = Path(path)
        target.write_text(self.to_json() + "\n", encoding="utf-8", newline="\n")
        return target


def load_manifest(path: str | Path) -> ExperimentManifest:
    return ExperimentManifest.from_json(Path(path).read_text(encoding="utf-8"))


__all__ = ["SCHEMA", "STATUSES", "ExperimentManifest", "load_manifest", "runtime_snapshot"]
