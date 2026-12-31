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
