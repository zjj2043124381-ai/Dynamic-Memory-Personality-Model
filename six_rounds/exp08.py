"""Synthetic Python-only ledger replay. No Rust or production deletion test."""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import hashlib
import json
import random
import re
from typing import NamedTuple


SEED = 20270106
CAPACITY = 32
SCALE = 10**8


class Event(NamedTuple):
    """The ID is the creation tick. A null value withdraws the linked fact."""

    id: int
    arrival: int
    link: int | None
    value: str | None


def fixture():
    rng = random.Random(SEED)
    delays = {3: 35, 4: 12}
    rows = [Event(i, delays.get(i, i), i - 1 if i % 4 else None,
                  f"{rng.uniform(-1, 1):.8f}") for i in range(31)]
    rows.append(Event(31, 31, 0, None))
    rng.shuffle(rows)
    return rows


def checked(events):
    """Bound the entire arrival buffer, including pending facts and withdrawals."""
    rows = {}
    for e in events:
        if len(rows) == CAPACITY:
            raise OverflowError("BLOCKED: ledger capacity exceeded")
        if e.id in rows or e.id < 0 or e.arrival < e.id:
            raise ValueError("duplicate ID or invalid time")
        if e.value is None and e.link is None:
            raise ValueError("missing withdrawal target")
        if e.value is not None and not re.fullmatch(r"-?[0-9]+\.[0-9]{8}", e.value):
            raise ValueError("expected eight decimal places")
        rows[e.id] = e
    for e in rows.values():
        if e.link is not None and (e.link >= e.id or e.link not in rows
                                   or rows[e.link].value is None):
            raise ValueError("link must reference an earlier fact")
    return rows.values()


def incremental(events):
    """Propagate visibility changes through arrived children, using integer units."""
    children = defaultdict(list)
    values, active, revoked = {}, {}, set()
    trace = []
    for e in sorted(checked(events), key=lambda x: (x.arrival, x.id)):
        if e.value is None:
            revoked.add(e.link)
            pending = [e.link]
            while pending:
                node = pending.pop()
                active.pop(node, None)
                pending.extend(children[node])
        else:
            values[e.id] = int(e.value.replace(".", ""))
            children[e.link].append(e.id)
            pending = [e.id] if e.link is None or e.link in active else []
            while pending:
                node = pending.pop()
                if node not in revoked:
                    active[node] = values[node]
                    pending.extend(children[node])
        trace.append((e.arrival, e.id, sorted(active), sum(active.values())))
    return trace


def reconstruct(events):
    """Rebuild each cutoff from scratch via ancestor walks and exact rationals."""
    rows = checked(events)
    trace = []
    for cutoff in sorted((e.arrival, e.id) for e in rows):
        prefix = [e for e in rows if (e.arrival, e.id) <= cutoff]
        removed = {e.link for e in prefix if e.value is None}
        facts = {e.id: e for e in prefix if e.value is not None and e.id not in removed}
        visible = []
        for key in sorted(facts):
            node = key
            while node in facts:
                node = facts[node].link
            if node is None:
                visible.append(key)
        total = sum(Fraction(facts[k].value) for k in visible)
        trace.append((*cutoff, visible, int(total * SCALE)))
    return trace


def digest(data):
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def run():
    rows = fixture()
    a, b = incremental(rows), reconstruct(reversed(rows))
    if a != b or incremental(reversed(rows)) != a:
        raise AssertionError("replay or input permutation mismatch")
    for replay in (incremental, reconstruct):
        try:
            replay(rows + [Event(32, 36, None, "0.00000001")])
        except OverflowError:
            continue
        raise AssertionError("overflow accepted")

    # Negative controls change only precision, arrival policy or withdrawal.
    truncated = [e._replace(value=e.value[:-1] + "0") if e.value else e for e in rows]
    immediate = [e._replace(arrival=e.id) for e in rows]
    retained = [e for e in rows if e.value is not None]
    visible = {key: set(ids) for _, key, ids, _ in a}
    early = {key: set(ids) for _, key, ids, _ in reconstruct(immediate)}
    family = {0, 1, 2, 3}
    leaks = family.intersection(reconstruct(retained)[-1][2])
    residue = family.intersection(a[-1][2])
    checks = {
        "precision_loss_detected": digest(incremental(truncated)) != digest(b),
        "delayed_parent": 7 in early[7] and not visible[7] & {4, 5, 6, 7}
                          and {4, 5, 6, 7} <= visible[4],
        "cascade": {0, 1, 2} <= visible[30] and not family & visible[31],
        "late_child_blocked": leaks == family and not residue and visible[3] == set(range(4, 31)),
    }
    if not all(checks.values()):
        raise AssertionError(checks)
    return {
        "status": "PARTIAL", "evidence": "synthetic_only", "runtime": "Python only",
        "rust_compile": "BLOCKED", "seed": SEED, "input_sha256": digest(rows),
        "capacity": CAPACITY, "observed_events": len(rows), "overflow_33": "BLOCKED",
        "incremental_sha256": digest(a), "reconstructed_sha256": digest(b),
        "checks": checks, "retained_facts": len(a[-1][2]),
        "residue": len(residue), "no_withdrawal_residue": len(leaks),
    }
