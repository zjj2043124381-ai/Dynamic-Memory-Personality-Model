"""Audit a first-person timeline using declared provenance, never media content.

One person's time split for a single approved use. Input keys must be opaque.
This code neither detects copies nor authenticates rights or authorship.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import json

from .plasticity import _name, _finite


@dataclass(frozen=True)
class Record:
    key: str
    family: str | None       # same underlying episode or target, across edits
    medium: str
    occurred: float | None
    available: float | None
    approved: bool
    parents: tuple[str, ...] = ()
    source: str | None = None
    span: tuple[int, int] | None = None  # half-open ticks in the source timebase

    def __post_init__(self):
        _name(self.key)
        _name(self.medium)
        if self.family is not None:
            _name(self.family)
        if type(self.approved) is not bool:
            raise ValueError("explicit approval flag required")
        if not isinstance(self.parents, tuple) or len(set(self.parents)) != len(self.parents):
            raise ValueError("parents must be a tuple of distinct keys")
        for key in self.parents:
            _name(key)
        if self.source is not None:
            _name(self.source)
        if self.span is not None:
            if (not self.source or not isinstance(self.span, tuple) or len(self.span) != 2
                    or any(type(x) is not int for x in self.span)
                    or not 0 <= self.span[0] < self.span[1]):
                raise ValueError("need a source and a nonempty half-open interval")
        for t in (self.occurred, self.available):
            if t is not None:
                _finite(t, "time")
        if None not in (self.occurred, self.available) and self.occurred > self.available:
            raise ValueError("availability cannot predate the event")


def overlaps(a, b):
    if a.source is None or a.source != b.source:
        return False
    if a.span is None or b.span is None:
        return True  # whole or unmapped material from the same source
    return max(a.span[0], b.span[0]) < min(a.span[1], b.span[1])


def partition(records, cutoff, *, revoked=()):
    """Keep valid historical input. Only independent, prospective targets can score.

    Permission and deletion flow to derivatives. Connected families, declared
    copies and overlapping source fragments form evaluation clusters. Unknown
    provenance is quarantined. Components are never used as model features.
    """
    _finite(cutoff, "cutoff")
    items = tuple(records)
    by_key = {r.key:r for r in items}
    if len(items) != len(by_key) or isinstance(revoked, (str, bytes)):
        raise ValueError("duplicate key or invalid withdrawal list")
    stopped = set(revoked)
    if not stopped <= by_key.keys():
        raise ValueError("unknown withdrawal key")
    edges = {k:set() for k in by_key}
    hold = set()
    for r in items:
        if (not r.approved or r.family is None or r.available is None or r.occurred is None
                or not set(r.parents) <= by_key.keys()):
            hold.add(r.key)
        for k in set(r.parents) & by_key.keys():
            p = by_key[k]
            if None not in (p.available, r.available) and p.available > r.available:
                raise ValueError("a derivative predates its source")
            edges[k].add(r.key)
            edges[r.key].add(k)
    for a,b in combinations(items,2):
        if (a.family and a.family == b.family) or overlaps(a,b):
            edges[a.key].add(b.key)
            edges[b.key].add(a.key)

    # Validate even isolated cycles. Missing parents remain ineligible.
    seen = set()
    while todo := by_key.keys() - seen:
        ready = {k for k in todo if set(by_key[k].parents).isdisjoint(todo)}
        if not ready:
            raise ValueError("cyclic provenance")
        for k in ready:
            parents = set(by_key[k].parents)
            if parents & stopped:
                stopped.add(k)
            elif parents & hold:
                hold.add(k)
        seen.update(ready)
    history = {r.key for r in items if r.key not in hold | stopped and r.available <= cutoff}
    scored, duplicate, delayed, remaining = [], set(), set(), set(by_key)
    while remaining:
        component, pending = set(), {min(remaining)}
        while pending:
            k = pending.pop()
            component.add(k)
            pending.update(edges[k] - component)
        remaining -= component
        eligible = component - history - stopped - hold
        if not eligible:
            continue
        if component & (history | stopped | hold):
            duplicate.update(eligible)
        elif any(by_key[k].occurred <= cutoff for k in eligible):
            delayed.update(eligible)
        else:
            scored.append(sorted(eligible))
    return dict(history=sorted(history), prospective=sorted(scored),
                overlap=sorted(duplicate), old_but_late=sorted(delayed),
                hold=sorted(hold-stopped), withdrawn=sorted(stopped))


def demo():
    records = [
        Record("one", "A", "diary", 1, 1, True),
        Record("two", "A", "edited_book", 1, 9, True, ("one",)),
        Record("three", "B", "video", 8, 8, True, source="clip", span=(0, 30)),
        Record("four", "C", "audio", 8, 9, True, source="clip", span=(23, 50)),
        Record("five", "D", "transcript", 8, 10, True, ("four",)),
        Record("six", "E", "letter", 2, 7, True),
        Record("seven", None, "quote", 10, 10, True),
        Record("eight", "F", "choice", 12, 12, False),
    ]
    return {"source":"synthetic", "cutoff":5, "before":partition(records, 5),
            "after_withdrawal":partition(records, 5, revoked=("one", "four"))}


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))
