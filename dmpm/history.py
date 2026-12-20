"""Offline, structured test of correction and withdrawal. No text or network I/O."""

from dataclasses import dataclass
from math import log

from .memory import Memory, Prediction, _finite, predict


def _name(s):
    if not isinstance(s, str) or not s.strip():
        raise ValueError("expected a nonblank identifier")


@dataclass(frozen=True, slots=True)
class Scope:
    person: str
    task: str
    purpose: str

    def __post_init__(self):
        for field in (self.person, self.task, self.purpose):
            _name(field)


@dataclass(frozen=True, slots=True)
class Entry:
    event: Memory
    available: float
    scope: Scope
    grants: tuple[str, ...]
    kind: str = "action"
    parents: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.event, Memory) or not isinstance(self.scope, Scope):
            raise ValueError("expected a memory and a scope")
        if _finite(self.available, "available") < self.event.day:
            raise ValueError("cannot be released before occurrence")
        if self.kind not in ("action", "request", "derived"):
            raise ValueError("unknown entry type")
        if self.kind == "request" and (self.event.value not in (-1, 1) or self.event.confidence != 1):
            raise ValueError("a request must be explicit")
        for names in (self.grants, self.parents):
            if not isinstance(names, tuple):
                raise ValueError("use an immutable tuple of identifiers")
            for name in names:
                _name(name)
            if len(set(names)) != len(names):
                raise ValueError("duplicate identifiers")
        if not self.grants or bool(self.parents) != (self.kind == "derived"):
            raise ValueError("need grants, and parents for derived entries only")


@dataclass(frozen=True, slots=True)
class Reading:
    behavior: Prediction
    request: int | None
    accessible: tuple[str, ...]


class History:
    """One in-memory store. Authorization and complete dependency annotation are inputs.

    Ingest in release order, including late-arriving observations. Independent
    replacements close earlier versions. Derived rows are not extra observations.
    Withdrawal removes values even from retrospective queries. An issued Reading
    is a copy outside this store and cannot be recalled by it.
    """

    def __init__(self, grants: dict[str, Scope]):
        self._grants = dict(grants)
        for name, scope in self._grants.items():
            _name(name)
            if not isinstance(scope, Scope):
                raise ValueError("every grant must have an exact scope")
        self._rows: dict[str, Entry] = {}
        self._used: set[str] = set()
        self._closed: dict[str, float] = {}
        self._latest: dict[Scope, float] = {}
        self._watermark = float("-inf")

    def _closure(self, roots):
        # Every parent was added earlier. One pass in insertion order suffices.
        result = set(roots)
        for key, entry in self._rows.items():
            if result.intersection(entry.parents):
                result.add(key)
        return result

    def _live(self, key, day):
        return key in self._rows and self._rows[key].available <= day < self._closed.get(key, float("inf"))

    def add(self, entry: Entry, *, replaces: str | None = None):
        if not isinstance(entry, Entry):
            raise ValueError("expected an entry")
        key, when = entry.event.key, entry.available
        if key in self._used or when < self._watermark:
            raise ValueError("reused key or backdated release")
        if any(self._grants.get(g) != entry.scope for g in entry.grants):
            raise ValueError("missing or out-of-scope grant")
        for parent in entry.parents:
            if (not self._live(parent, when) or self._rows[parent].scope != entry.scope
                    or self._rows[parent].available > entry.event.day):
                raise ValueError("inaccessible parent at derivation")
        if replaces is not None:
            _name(replaces)
            if (entry.kind == "derived" or not self._live(replaces, when)
                    or self._rows[replaces].scope != entry.scope
                    or self._rows[replaces].kind != entry.kind):
                raise ValueError("replacement requires a live source of the same kind and scope")
        if entry.kind == "request":
            if entry.event.day <= self._latest.get(entry.scope, float("-inf")):
                raise ValueError("late or ambiguous request")
            current = [k for k, v in self._rows.items() if v.kind == "request"
                       and v.scope == entry.scope and self._live(k, when)]
            if current and current != [replaces]:
                raise ValueError("explicitly identify the previous request")

        # Commit only after all checks. The replacement is a new independent source.
        if replaces is not None:
            for k in self._closure([replaces]):
                self._closed.setdefault(k, when)
        if entry.kind == "request":
            self._latest[entry.scope] = entry.event.day
        self._watermark = when
        self._used.add(key)
        self._rows[key] = entry

    def _remove(self, roots):
        dead = self._closure(roots)
        for key in dead:
            del self._rows[key]
            self._closed.pop(key, None)
        return len(dead)

    def withdraw(self, key: str):
        _name(key)
        return self._remove([key]) if key in self._rows else 0

    def revoke(self, grant: str):
        _name(grant)
        self._grants.pop(grant, None)
        return self._remove(k for k, v in self._rows.items() if grant in v.grants)

    def read(self, scope: Scope, day: float, *, cue=None, multiplier=1.) -> Reading:
        day = _finite(day, "day")
        if not isinstance(scope, Scope):
            raise ValueError("expected a scope")
        selected = [v for k, v in self._rows.items() if v.scope == scope and self._live(k, day)]
        request = next((int(v.event.value) for v in selected if v.kind == "request"), None)
        actions = [v.event for v in selected if v.kind == "action"]
        # A toy, retrainable personal intercept for signed actions; no stored fit.
        pos = sum(a.value*a.confidence for a in actions if a.value > 0)
        neg = sum(-a.value*a.confidence for a in actions if a.value < 0)
        base = log((pos+1)/(neg+1))
        forecast = predict(actions, day, baseline=base, cue=cue, multiplier=multiplier)
        return Reading(forecast, request, tuple(v.event.key for v in selected))


def audit():
    """Counterexamples on constructed messages with known roles and dependencies."""
    from itertools import product
    from collections import Counter

    scope = Scope("example", "hints", "assistance")
    grid = ((1, 7, 30), (.1, .5, .9, 1.), (0., .1, .5, .9, 1.), (-1, 1),
            (0, 1, 2), (0, 3), (0, 1, 7, 30, 90))
    counts = Counter()
    for gap, slow, new_slow, sign, copies, late, offset in product(*grid):
        ledger = History({"old": scope, "new": scope, "other": scope})
        old = Memory("old", -gap, sign, slow)
        new = Memory("new", 0, -sign, new_slow)
        ledger.add(Entry(old, -gap, scope, ("old",), "request"))
        parent = old.key
        artifacts = []
        for i in range(copies):
            duplicate = Memory(f"copy{i}", -gap, sign, slow)
            ledger.add(Entry(duplicate, -gap, scope, ("other",), "derived", (parent,)))
            artifacts.append(duplicate)
            parent = duplicate.key
        ledger.add(Entry(new, late, scope, ("new",), "request"), replaces="old")
        day = late+offset
        # Incorrect baselines intentionally pool statements and copies as votes.
        for name, stale in (("pooled", [old, *artifacts]), ("direct_only", artifacts)):
            value = predict([*stale, new], day).evidence * sign
            error = predict(stale, day).evidence * sign
            counts[name+"_wrong"] += int(value > 0)
            counts[name+"_tied"] += int(value == 0)
            counts[name+"_after_withdrawal"] += int(error > 0)
            boundary = log(.55/.45)/3.6
            counts[name+"_wrong55"] += int(value > boundary)
            counts[name+"_abstain55"] += int(abs(value) <= boundary)
            counts[name+"_after55"] += int(error > boundary)
        active = ledger.read(scope, day)
        counts["case"] += 1
        counts["explicit_wrong"] += int(active.request != -sign or active.accessible != ("new",))
        ledger.revoke("new")
        empty = ledger.read(scope, day)
        counts["revived"] += int(empty.request is not None or bool(empty.accessible))

    # Even full transitive removal fails when the dependency is omitted on input.
    for missing in (False, True):
        state = History({"source": scope, "summary": scope})
        state.add(Entry(Memory("observation", 0, 1, .5), 0, scope, ("source",)))
        state.add(Entry(Memory("copy", 0, 1, .5), 0, scope, ("summary",),
                        "action" if missing else "derived", () if missing else ("observation",)))
        state.revoke("source")
        key = "missing_link" if missing else "declared_link"
        counts[key] = state.read(scope, 1).behavior.probability

    # A later action and a later request have the same numeric memory.
    for kind in ("request", "action"):
        policy = History({"g": scope})
        policy.add(Entry(Memory("old", -7, 1, 1), -7, scope, ("g",), "request"))
        policy.add(Entry(Memory("new", 0, -1, 0), 0, scope, ("g",), kind),
                   replaces="old" if kind == "request" else None)
        counts["after_"+kind] = policy.read(scope, 1).request

    pair = (Memory("old", -7, 1, 1.), Memory("new", 0, -1, 0.))
    return dict(cases=dict(counts), rebound_days=14/43,
                pooled=[predict(pair, t).probability for t in (0., 14/43, 1., 7.)])


if __name__ == "__main__":
    import json
    print(json.dumps(audit(), indent=2, allow_nan=False))
