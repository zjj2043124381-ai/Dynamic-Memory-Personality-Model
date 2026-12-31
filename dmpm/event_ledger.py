"""Versioned event-ledger schema for provenance-aware experiments."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class EventLedgerRecord:
    person_id: str
    event_id: str
    event_root: str
    source_id: str
    version: str
    valid_from: float
    valid_to: float | None
    feedback_delay: float | None
    contacted: bool
    read: bool
    trust_weight: float
    write_action: str
    forget_action: str
    restore_action: str
    withdrawn: bool = False
    superseded: bool = False
    parent_id: str | None = None
    derivation_hash: str | None = None

    def __post_init__(self) -> None:
        for value in (self.person_id, self.event_id, self.event_root,
                      self.source_id, self.version):
            if not isinstance(value, str) or not value:
                raise ValueError("identity fields must be non-empty strings")
        if self.valid_to is not None and self.valid_to < self.valid_from:
            raise ValueError("valid_to cannot precede valid_from")
        for value in (self.valid_from, self.valid_to, self.feedback_delay):
            if value is not None and (not isinstance(value, (int, float))
                                      or not math.isfinite(value)):
                raise ValueError("time fields must be finite numbers")
        if not 0.0 <= self.trust_weight <= 1.0:
            raise ValueError("trust_weight must be between zero and one")
        for value in (self.contacted, self.read, self.withdrawn, self.superseded):
            if type(value) is not bool:
                raise ValueError("boolean ledger fields are required")
        for value in (self.write_action, self.forget_action, self.restore_action):
            if not isinstance(value, str) or not value:
                raise ValueError("action fields must be non-empty strings")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class Event:
    """Immutable lineage event used by the frozen P0 protocol."""
    event_id: str
    person_id: str
    event_root: str
    source_id: str
    version: int
    parent_ids: tuple[str, ...] = ()
    valid_from: float = 0.0
    valid_to: float | None = None
    available_at: float = 0.0
    feedback_delay: float = 0.0
    revoked: bool = False
    superseded: bool = False
    derivation_hash: str = ""

    def __post_init__(self) -> None:
        if not all(isinstance(v, str) and v for v in
                   (self.event_id, self.person_id, self.event_root, self.source_id)):
            raise ValueError("event identifiers are required")
        if type(self.version) is not int or self.version < 1:
            raise ValueError("version must be positive")
        if self.valid_to is not None and self.valid_to < self.valid_from:
            raise ValueError("invalid validity interval")
        if self.available_at < self.valid_from or self.feedback_delay < 0:
            raise ValueError("invalid availability or delay")
        if len(set(self.parent_ids)) != len(self.parent_ids):
            raise ValueError("duplicate parent")
        if not self.derivation_hash:
            raise ValueError("derivation hash is required")

def validate_ledger(events) -> tuple[Event, ...]:
    events = tuple(events)
    by_id = {e.event_id: e for e in events}
    if len(by_id) != len(events):
        raise ValueError("duplicate event_id")
    for event in events:
        for parent in event.parent_ids:
            if parent not in by_id:
                raise ValueError("missing parent")
            if by_id[parent].available_at > event.available_at:
                raise ValueError("parent unavailable before child")
    remaining = set(by_id)
    while remaining:
        ready = {eid for eid in remaining
                 if set(by_id[eid].parent_ids).isdisjoint(remaining)}
        if not ready:
            raise ValueError("cyclic event lineage")
        remaining -= ready
    return events

def withdrawal_closure(events, revoked_ids) -> frozenset[str]:
    events = validate_ledger(events)
    by_id = {e.event_id: e for e in events}
    revoked = set(revoked_ids)
    if not revoked <= by_id.keys():
        raise ValueError("unknown revoked event")
    changed = True
    while changed:
        changed = False
        for event in events:
            if event.event_id not in revoked and set(event.parent_ids) & revoked:
                revoked.add(event.event_id)
                changed = True
    sources = {by_id[eid].source_id for eid in revoked}
    revoked.update(e.event_id for e in events if e.source_id in sources)
    changed = True
    while changed:
        changed = False
        for event in events:
            if event.event_id not in revoked and set(event.parent_ids) & revoked:
                revoked.add(event.event_id)
                changed = True
    return frozenset(revoked)

def active_at(events, cutoff: float, revoked_ids=()) -> tuple[str, ...]:
    events = validate_ledger(events)
    revoked_ids = tuple(revoked_ids)
    withdrawn = withdrawal_closure(events, revoked_ids) if revoked_ids else frozenset()
    visible = [event for event in events
               if event.event_id not in withdrawn and not event.revoked
               and event.available_at <= cutoff
               and event.valid_from <= cutoff
               and (event.valid_to is None or cutoff < event.valid_to)
               and not event.superseded]
    return tuple(sorted(event.event_id for event in visible))
