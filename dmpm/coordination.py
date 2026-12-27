"""Small exact experiments on visibility, provenance and scheduling.

A report carries one observed binary signal, never an agent's interpretation.
These are finite models of information flow, not measurements of LLM workers.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import prod

from .lineage import Record, Revision, history_at
from .plasticity import Episode, balanced_history


@dataclass(frozen=True)
class Report:
    epoch: str
    root: str
    signal: int


def merge(epoch, allowed, messages):
    """A pure reducer for one approved snapshot of independent *identities*.

    Root IDs must already be resolved by the controller. They do not imply
    statistically independent observations. A rejected batch commits nothing.
    """
    if not isinstance(epoch, str) or not epoch.strip() or isinstance(allowed, (str, bytes)):
        raise ValueError("supply a snapshot and a set of roots")
    roots = frozenset(allowed)
    if any(not isinstance(k, str) or not k.strip() for k in roots):
        raise ValueError("invalid root")
    seen = {}
    for msg in messages:
        if not isinstance(msg, Report) or msg.epoch != epoch:
            raise ValueError("wrong snapshot")
        if not isinstance(msg.root, str) or msg.root not in roots:
            raise ValueError("inactive or unknown source")
        if type(msg.signal) is not int or msg.signal not in (-1, 1):
            raise ValueError("expected a signed observation")
        if seen.setdefault(msg.root, msg.signal) != msg.signal:
            raise ValueError("conflicting copies of one observation")
    return tuple(sorted(seen.items()))


def versions():
    """A derived note about an old version must not revive a withdrawn fact."""
    revisions = [
        Revision("fact", 1, Record("old", "one", "text", 0, 0, True)),
        Revision("summary", 1, Record("note", "one", "note", 1, 1, True, ("old",))),
        Revision("fact", 2, Record("new", "one", "text", 2, 2, True)),
        Revision("other", 1, Record("separate", "two", "text", 0, 0, True)),
    ]
    return {name: history_at(revisions, day, revoked=revoked)["history"]
            for name, day, revoked in (("initial", 1, ()), ("corrected", 2, ()),
                                        ("withdrawn", 2, ("old",)))}


def memory_classes():
    """Minimum distinguishable pre-withdrawal states for six labeled votes.

    Only the current answer is released. Possible removals define which
    input histories a sufficient internal summary must be able to separate.
    """
    # Under the iid model a signed sum identifies a posterior exactly.
    signatures = {}
    for name, removals in (("now", ()), ("first", (0,)), ("any", range(6))):
        codes = set()
        for xs in product(SIGNS, repeat=6):
            total = sum(xs)
            codes.add((total, *(total-xs[i] for i in removals)))
        signatures[name] = dict(states=len(codes), bits=(len(codes)-1).bit_length())
    return signatures


def batch_order():
    """Moving one arrival into a later batch changes its information set."""
    start = balanced_history(.9, "strong")
    a = Episode("demo", "u", 1, 1, ("A",), 1)
    b = Episode("demo", "v", 1, 1, ("B",), -1)

    def target(s):
        return next(t.strength for t in s.traces if t.event.key == "target")

    def serial(first, second):
        return target(start.observe([first]).observe([replace(second, available=2)]))

    return dict(batch_ab=target(start.observe([a, b])),
                batch_ba=target(start.observe([b, a])),
                serial_ab=serial(a, b), serial_ba=serial(b, a))


SIGNS = (-1, 1)
ACCURACY = F(3, 4)
COPIES = {"one": (0,)*6, "uneven": (0, 0, 0, 1, 2, 3),
          "six": tuple(range(6))}


def _joint(xs, truth, shared):
    # A latent common draw is distinct from an explicit copy of one report.
    probs = [ACCURACY if x == truth else 1-ACCURACY for x in xs]
    iid = prod(probs)
    common = probs[0] if xs and len(set(xs)) == 1 else int(not xs)
    return ((1-shared)*iid + shared*common) / 2


def _iid(xs):
    return F(1, 1) / (1 + F(3)**(-sum(xs)))


def committee(layout, shared=F(0)):
    """Expected Brier risk for six reported readings. Equal prior on both signs."""
    if not 0 <= shared <= 1:
        raise ValueError("invalid mixture probability")
    slots = COPIES[layout]
    names = tuple(str(i) for i in sorted(set(slots)))
    risk = {k: F(0) for k in ("pool", "naive_sum", "once_per_root", "joint")}
    agreement, wrong = F(0), F(0)
    for xs in product(SIGNS, repeat=len(names)):
        mass = {y: _joint(xs, y, shared) for y in SIGNS}
        weight = sum(mass.values())
        if not weight:
            continue
        messages = [Report("v1", str(i), xs[i]) for i in slots]
        unique = merge("v1", names, messages)
        visible = [m.signal for m in messages]
        forecasts = dict(pool=sum(_iid([x]) for x in visible)/len(visible),
                         naive_sum=_iid(visible),
                         once_per_root=_iid([v for _, v in unique]),
                         joint=mass[1]/weight)
        for y, p in mass.items():
            for key, forecast in forecasts.items():
                risk[key] += p*(forecast - (y == 1))**2
        if len(set(visible)) == 1:
            agreement += weight
            wrong += mass[-visible[0]]
    return dict(roots=len(names), risk={k: float(v) for k, v in risk.items()},
                agreement=float(agreement), error_if_unanimous=float(wrong/agreement))


def allocate(shared=F(0), cost=F(1, 100)):
    """Buy up to six distinct signals. Optimize Brier risk plus cost, ties stop."""
    if not 0 <= shared <= 1 or not 0 <= cost:
        raise ValueError("invalid mixture probability or cost")

    def prob(xs):
        return sum(_joint(xs, y, shared) for y in SIGNS)

    @lru_cache(maxsize=None)
    def solve(xs):
        p = _joint(xs, 1, shared)/prob(xs)
        stop = p*(1-p)
        if len(xs) == 6:
            return stop, F(0)
        risk, count = F(0), F(1)
        for x in SIGNS:
            q = prob(xs+(x,))/prob(xs)
            if q:
                r, n = solve(xs+(x,))
                risk += q*r
                count += q*n
        return (stop, F(0)) if stop <= risk+cost*count else (risk, count)

    risk, reads = solve(())
    return dict(risk=float(risk), reads=float(reads), total=float(risk+cost*reads))


def demo():
    results = {}
    for shared in (F(0), F(1, 2), F(1)):
        rows = {label: committee(label, shared) for label in COPIES}
        rows["adaptive"] = allocate(shared)
        results[str(shared)] = rows
    return dict(source="synthetic", versions=versions(), schedule=batch_order(),
                memory_classes=memory_classes(),
                cost_per_read=.01, common_probability=results)


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2, allow_nan=False))
