"""Final evidence-manifest and replay gate for round six.

This is a deterministic synthetic fixture.  It deliberately reports PARTIAL
because it does not execute a live model, a real Rust implementation, or a
human longitudinal protocol.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SEED = 20270106
MAX_EVENTS = 32
STATUS = "PARTIAL"


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def make_events(n: int = MAX_EVENTS, seed: int = SEED) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for i in range(n):
        rows.append(
            {
                "event_id": f"r6e-{i:04d}",
                "event_root": f"root-{i // 4:03d}",
                "parent_id": None if i % 4 == 0 else f"r6e-{i - 1:04d}",
                "source_id": f"source-{i % 4}",
                "version": 1,
                "event_index": i,
                "value": round(rng.uniform(-1.0, 1.0), 8),
            }
        )
    return rows


def replay_digest(events: list[dict[str, Any]]) -> str:
    return sha256_bytes(canonical_json(events))


def budget_gate(events: list[dict[str, Any]], max_events: int = MAX_EVENTS) -> str:
    """Return PARTIAL at the exact synthetic boundary and reject overflow."""
    if len(events) > max_events:
        raise ValueError(f"BLOCKED: observed_events={len(events)} exceeds max_events={max_events}")
    return STATUS


def runtime_info() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "implementation": platform.python_implementation(),
    }


def run() -> dict[str, Any]:
    ROOT.mkdir(parents=True, exist_ok=True)
    events = make_events()
    status = budget_gate(events)
    events_path = ROOT / "events.json"
    trace_path = ROOT / "trace.json"
    summary_path = ROOT / "summary.json"
    events_path.write_bytes(canonical_json(events) + b"\n")
    trace = {"seed": SEED, "max_events": MAX_EVENTS, "observed_events": len(events), "replay_sha256": replay_digest(events)}
    trace_path.write_bytes(canonical_json(trace) + b"\n")
    summary = {
        "status": status,
        "evidence": "synthetic_only",
        "synthetic_only": True,
        "paired_future": "BLOCKED",
        "identity": "PARTIAL",
        "withdrawal": "PARTIAL/BLOCKED",
        "rust_compile": "BLOCKED",
        "observed_events": len(events),
        "max_events": MAX_EVENTS,
        "seed": SEED,
        "replay_sha256": trace["replay_sha256"],
    }
    summary_path.write_bytes(canonical_json(summary) + b"\n")
    files = {
        "input": {"path": events_path.name, "sha256": sha256_file(events_path)},
        "trace": {"path": trace_path.name, "sha256": sha256_file(trace_path)},
        "output": {"path": summary_path.name, "sha256": sha256_file(summary_path)},
        "code": {"path": Path(__file__).name, "sha256": sha256_file(Path(__file__))},
    }
    manifest = {
        "schema": "evidence-manifest.v2",
        "run_id": f"r6-exp08-{uuid.uuid5(uuid.NAMESPACE_URL, str(ROOT) + str(SEED)).hex[:12]}",
        "status": status,
        "evidence": "synthetic_only",
        "runtime": runtime_info(),
        "seed": SEED,
        "budget": {"max_events": MAX_EVENTS, "observed_events": len(events), "within_budget": len(events) <= MAX_EVENTS},
        "replay": {"command": f"{sys.executable} run_exp08.py --verify", "sha256": trace["replay_sha256"]},
        "files": files,
        "limitations": [
            "No live model calls or human longitudinal data",
            "No independent Rust implementation",
            "Withdrawal and personality causality remain unverified",
        ],
    }
    manifest_path = ROOT / "evidence_manifest_v2.json"
    manifest_path.write_bytes(canonical_json(manifest) + b"\n")
    return manifest


def verify() -> dict[str, Any]:
    manifest = json.loads((ROOT / "evidence_manifest_v2.json").read_text(encoding="utf-8"))
    events = json.loads((ROOT / "events.json").read_text(encoding="utf-8"))
    if len(events) != manifest["budget"]["observed_events"]:
        raise AssertionError("event count mismatch")
    budget_gate(events, manifest["budget"]["max_events"])
    if replay_digest(events) != manifest["replay"]["sha256"]:
        raise AssertionError("replay hash mismatch")
    for entry in manifest["files"].values():
        if sha256_file(ROOT / entry["path"]) != entry["sha256"]:
            raise AssertionError(f"hash mismatch: {entry['path']}")
    return {"ok": True, "status": manifest["status"], "observed_events": len(events), "replay_match": True}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(), sort_keys=True))
    else:
        print(json.dumps(run(), sort_keys=True))


if __name__ == "__main__":
    main()

