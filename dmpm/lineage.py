"""Audit a first-person timeline using declared provenance, never media content.

One person's time split for a single approved use. Input keys must be opaque.
This code neither detects copies nor authenticates rights or authorship.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations, product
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


@dataclass(frozen=True)
class Revision:
    """One immutable, single-person source version. No raw content is needed."""
    logical: str
    version: int
    record: Record

    def __post_init__(self):
        _name(self.logical)
        if type(self.version) is not int or self.version < 1:
            raise ValueError("version must be a positive integer")
        if not isinstance(self.record, Record):
            raise TypeError("expected Record")


def history_at(revisions, cutoff, *, revoked=()):
    """One visible version per logical item, never fall back past a refusal.

    A logical ID means the same editable item, not a family of related media.
    Release time wins and the revision number breaks ties. A parent denotes a
    content dependency, not the previous version. Rebuild stale derivatives.
    Withdrawal here covers all versions of the item and their derivatives.
    """
    _finite(cutoff, "cutoff")
    slots, keys, items = {}, {}, {}
    for entry in revisions:
        if not isinstance(entry, Revision):
            raise TypeError("expected Revision")
        r = entry.record
        slot = entry.logical, entry.version
        if slots.setdefault(slot, entry) != entry or keys.setdefault(r.key, entry) != entry:
            raise ValueError("conflicting version or reused immutable key")
        items.setdefault(entry.logical, {})[r.key] = entry
    if isinstance(revoked, (str, bytes)):
        raise ValueError("withdraw by immutable key")
    removed = set(revoked)
    if not removed <= keys.keys():
        raise ValueError("unknown withdrawal key")
    # Propagate from any version to its whole item, including items downstream.
    while True:
        logical = {keys[k].logical for k in removed}
        extra = {k for k, v in keys.items()
                 if v.logical in logical or removed.intersection(v.record.parents)}
        if extra <= removed:
            break
        removed |= extra
    audit = partition((v.record for v in keys.values()), cutoff, revoked=removed)
    allowed = set(audit["history"])
    selected, blocked, superseded = set(), set(), set()
    for logical, versions in items.items():
        if any(v.record.available is None for v in versions.values()):
            blocked.add(logical)
            continue
        visible = [v for v in versions.values() if v.record.available <= cutoff]
        if not visible:
            continue
        latest = max(visible, key=lambda v: (v.record.available, v.version)).record.key
        superseded.update(v.record.key for v in visible if v.record.key != latest)
        if latest in allowed:
            selected.add(latest)
        else:
            blocked.add(logical)
    while stale := {k for k in selected if not set(keys[k].record.parents) <= selected}:
        blocked.update(keys[k].logical for k in stale)
        selected -= stale
    return dict(history=sorted(selected), blocked_items=sorted(blocked),
                superseded=sorted(superseded), withdrawn=sorted(removed))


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


def root_bounds(parents: Iterable[tuple[int, ...]], *, missing_edges: int = 0) -> tuple[int, int]:
    """Bound the number of declared roots, not statistical independence.

    Rows must be in a known topological order and reference earlier indices.
    The only allowed error is omission of up to missing_edges backward links.
    Any earlier index is then a possible parent. Supply only what was known
    by the decision time, never evaluation clusters, text or participant IDs.
    """
    if not isinstance(parents, Iterable) or isinstance(parents, (str, bytes)):
        raise ValueError("supply ordered parent lists")
    if type(missing_edges) is not int or missing_edges < 0:
        raise ValueError("nonnegative omission budget required")
    roots = 0
    for i, row in enumerate(parents):
        if (not isinstance(row, tuple) or any(type(k) is not int or not 0 <= k < i for k in row)
                or len(row) != len(set(row))):
            raise ValueError("need a tuple of distinct earlier indices")
        roots += int(not row)
    # The first row cannot acquire a parent. A link to row zero can make
    # any one of the remaining roots a derivative, so both bounds are sharp.
    return (max(1, roots-missing_edges), roots) if roots else (0, 0)


def corroboration_demo():
    """Compare counting sources for a toy gate with grouping to avoid leakage."""
    from collections import Counter
    from itertools import product
    from math import sqrt
    from .plasticity import Episode, Rule, State

    links = list(combinations(range(4), 2))
    counts = Counter()
    for bits in product((False, True), repeat=len(links)):
        edges = [edge for edge, on in zip(links, bits, strict=True) if on]
        rows = [tuple(a for a,b in edges if b == i) for i in range(4)]
        lo, hi = root_bounds(rows, missing_edges=1)
        records = [Record(str(i), str(i), "synthetic", i, i, True, tuple(map(str, row)))
                   for i,row in enumerate(rows)]
        components = len(partition(records, -1)["prospective"])
        counts["graphs"] += 1
        counts["two_or_more"] += int(hi >= 2)
        counts["missed_by_components"] += int(hi >= 2 and components < 2)
        counts["robust_two"] += int(lo >= 2)
        counts["undecided"] += int(lo < 2 <= hi)
        for a, b in edges:
            masked = rows.copy()
            masked[b] = tuple(z for z in rows[b] if z != a)
            lower, upper = root_bounds(masked, missing_edges=1)
            counts["deletions"] += 1
            counts["false_two"] += int(hi < 2 <= upper)
            counts["robust_false_two"] += int(hi < 2 <= lower)

    # A single target update. Both apparent bridges have the same mass.
    # A repeated document remains an exposure in both arms of the contrast.
    old = Episode("p", "target", 0, 0, tuple("ABCZ"), 1, .25)
    bridges = [Episode("p", name, 0, 0, tuple("ABC"), 1) for name in ("u","v")]
    state = State("p").observe([old, *bridges])
    later = Episode("p", "later", 0, 1, tuple("ABC"), 1)
    standard = state.observe([later])
    recovered = state.observe([later], Rule(mode="recovery"))

    def arm(parents, missing):
        low, high = root_bounds(parents, missing_edges=missing)
        # Only the original trace is under intervention. Other effects of
        # later exposure, and all query settings, must remain fixed.
        outcome = standard.transplant(recovered, ["target"]) if low >= 2 else standard
        weight = next(t.strength for t in outcome.traces if t.event.key == "target")
        return dict(roots=[low, high], strength=weight, query_z=outcome.read(("Z",), 8).probability)

    return dict(source="synthetic", audit=dict(counts), bridge_mass=2*.6*sqrt(.75),
                distinct=arm([(), ()], 0), derivative=arm([(), (0,)], 0),
                uncertain=arm([(), ()], 1))


def source_audit(records, cutoff, *, revoked=()):
    """Audit strict source holdout *after* the existing prospective split.

    Two nonoverlapping episodes can use the same source. Never remove such
    history in hindsight: keep the prediction task and label its scope.
    Count target components once, even when several modalities are present.
    """
    records = tuple(records)
    split = partition(records, cutoff, revoked=revoked)
    sources = {r.key: r.source for r in records}
    history = [sources[key] for key in split["history"]]
    seen = set(history)
    targets = {sources[key] for group in split["prospective"] for key in group}
    shared = (seen & targets) - {None}
    counts = dict(unseen=0, reused=0, uncertain=0)
    for group in split["prospective"]:
        current = {sources[key] for key in group}
        if shared & current:
            counts["reused"] += 1
        elif None in current or None in seen:
            counts["uncertain"] += 1
        else:
            counts["unseen"] += 1
    return dict(
        history_records=len(history),
        history_from_target_sources=sum(source in shared for source in history),
        prospective_clusters=len(split["prospective"]),
        strict_holdout=bool(counts["unseen"] and not counts["reused"] and not counts["uncertain"]),
        clusters=counts,
    )


def source_demo():
    """New contexts, disjoint event IDs, and two test sources held fixed."""
    def events(contexts, origins):
        for c, s, i in product(contexts, origins, range(4)):
            key = f"c{c}-s{s}-i{i}"
            start = 4*c + i
            yield Record(key, key, "note", c, c, True,
                         source=f"s{s}", span=(start, start + 1))

    targets = list(events((5, 6), (5, 6)))
    return [source_audit(list(events((1, 2), range(1, last + 1))) + targets, 3)
            for last in (3, 4, 6)]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--corroboration", action="store_true", help="synthetic source-count audit")
    mode.add_argument("--source-holdout", action="store_true", help="audit novel sources separately")
    args = parser.parse_args()
    if args.source_holdout:
        result = source_demo()
    elif args.corroboration:
        result = corroboration_demo()
    else:
        result = demo()
    print(json.dumps(result, allow_nan=False, indent=2))
