"""Deterministic event ledger reference implementation for R30.

The Rust counterpart is included as source, but this environment has no rustc.
The experiment therefore keeps Rust parity BLOCKED instead of pretending it ran.
"""
from __future__ import annotations
import hashlib, json
from dataclasses import dataclass, asdict
from typing import Iterable

@dataclass(frozen=True)
class Event:
    event_id: str
    person_id: str
    source_id: str
    version: int
    kind: str
    value: str
    parent_ids: tuple[str, ...] = ()
    withdrawn: bool = False

def canonical_events(events: Iterable[Event]) -> bytes:
    rows = []
    for e in sorted(events, key=lambda x: (x.person_id, x.source_id, x.version, x.event_id)):
        d = asdict(e)
        d["parent_ids"] = sorted(d["parent_ids"])
        rows.append(d)
    return json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")

def digest(events: Iterable[Event]) -> str:
    return hashlib.sha256(canonical_events(events)).hexdigest()

def withdraw(events: Iterable[Event], event_ids: set[str]) -> tuple[Event, ...]:
    return tuple(Event(e.event_id,e.person_id,e.source_id,e.version,e.kind,e.value,e.parent_ids,True if e.event_id in event_ids else e.withdrawn) for e in events)

def visible(events: Iterable[Event]) -> tuple[Event, ...]:
    return tuple(e for e in events if not e.withdrawn)

def sample_events() -> tuple[Event, ...]:
    return (Event("e2","p1","s1",2,"reply","beta",("e1",)), Event("e1","p1","s1",1,"claim","alpha"), Event("e3","p2","s2",1,"claim","gamma"))

if __name__ == "__main__":
    print(json.dumps({"status":"PARTIAL","release_gate":"BLOCKED","python_sha256":digest(sample_events()),"visible_after_withdrawal":len(visible(withdraw(sample_events(),{"e1"})))}, sort_keys=True))

