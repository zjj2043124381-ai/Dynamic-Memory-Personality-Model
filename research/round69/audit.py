"""R69 independent streaming evidence audit. PARTIAL / BLOCKED.

Use the public event types only. Reconstruct support from the accepted
prefix at each query. No truth or future event is available to this path.
The reference enumerator is an offline checker, not a cost competitor.
The score layer alone receives synthetic outcomes. The checker verifies
returned references and aggregate counters, not uninstrumented reads,
physical erasure, cryptographic identity, or independence of origins.

Temporal provenance and separated evaluation are inspired by PROV-O
(https://www.w3.org/TR/prov-o/), LongMemEval (https://arxiv.org/abs/2410.10813)
and Zep (https://arxiv.org/abs/2501.13956). The simulation has a single
serialized event order plus an expiration clock, not bitemporal inference.
"""
from collections import Counter, defaultdict
from typing import NamedTuple

from . import recall as r


class Proof(NamedTuple):
    refs: tuple
    evidence: tuple
    decision: int | None
    reason: str
    support: tuple
    full_decision: int | None
    aba: bool


def _bit(values):
    # At least two agreeing distinct origins and a strict majority.
    margin = sum(2*x-1 for x in values)
    return None if len(values) < 2 or margin == 0 else int(margin > 0)


def _number(x):
    return type(x) is int and x >= 0


def _check(key):
    if type(key) is not tuple or len(key) != 3 or not all(map(_number, key)):
        raise ValueError("bad public key")


def proofs(wire, arm):
    """Yield proofs before reading any later event. No mutable posting tree."""
    if arm not in ("fast", "frequency", "one", "two", "three", "scan"):
        raise ValueError("unknown arm")
    if not _number(wire.capacity) or not wire.capacity:
        raise ValueError("bad capacity")
    latest, first, slots = {}, {}, defaultdict(list)
    clock, previous, last = -1, None, {}
    for block in (wire.initial, wire.events):
        for event in block:
            if not isinstance(event, r.Query):
                if not isinstance(event, (r.Write, r.Withdraw)):
                    raise ValueError("unexpected event")
                origin = event.source
                if not _number(origin) or not _number(event.version):
                    raise ValueError("bad reference")
                if isinstance(event, r.Write):
                    _check(event.key)
                    if (not _number(event.bit) or event.bit > 1 or type(event.allowed) is not bool
                            or (event.expires is not None and not _number(event.expires))):
                        raise ValueError("bad observation")
                # Source slots are reserved by first arrival, even a tombstone.
                # Equal-version withdrawal beats a write; first write wins ties.
                def priority(e):
                    return e.version, int(isinstance(e, r.Withdraw))
                if origin not in first:
                    if len(first) == wire.capacity:
                        continue
                    first[origin] = event
                elif priority(event) <= priority(latest[origin]):
                    continue
                latest[origin] = event
                if isinstance(event, r.Write) and arm == "fast":
                    slots[event.key[0] % 31].append(event)
                continue

            if block is wire.initial:
                raise ValueError("query in build phase")
            _check(event.key)
            if not _number(event.at) or event.at < clock:
                raise ValueError("clock rollback")
            clock = event.at
            key = event.key
            live = [v for v in latest.values() if isinstance(v, r.Write)]
            # Keep the authority check separate from the physical candidate
            # list: even denied or expired headers may cause an overflow.
            permitted = {v.source: v for v in live if v.key == key and v.allowed
                         and (v.expires is None or clock < v.expires)}
            if arm == "frequency":
                candidates = [v for v in first.values() if isinstance(v, r.Write) and v.key == key]
            elif arm == "fast":
                # An accepted write contributes through seven further slot
                # writes. A removal does not make an older impulse younger.
                candidates = [v for v in slots[key[0] % 31][-8:] if latest[v.source] is v]
            else:
                depth = {"one": 1, "two": 2, "three": 3, "scan": 3}[arm]
                candidates = [v for v in live if v.key[:depth] == key[:depth]]
            overflow = len(candidates) > 8
            refs = () if overflow else tuple(sorted((v.source, v.version) for v in candidates))
            allowed = [(s, v) for s, v in refs if s in permitted and permitted[s].version == v]
            # Insufficient grants do not open a payload.
            evidence = tuple(allowed) if len(allowed) > 1 else ()
            bit = _bit([permitted[s].bit for s, _ in evidence])
            reason = ("overflow" if overflow else "insufficient" if not evidence
                      else "tie" if bit is None else "use")
            full = tuple(sorted((v.source, v.version, v.bit) for v in permitted.values()))
            correct = _bit([v for _, _, v in full])
            aba = (previous is not None and key != previous[0] and correct is not None
                   and previous[1] == 1-correct and last.get(key) == full)
            yield Proof(refs, evidence, bit, reason, full, correct, aba)
            previous, last[key] = (key, correct), full


def verify(wire, arm, run):
    """Verify all voters, including ties. Count missed evidence separately."""
    c = Counter()
    for expected, reply in zip(proofs(wire, arm), run.replies, strict=True):
        if (any(not _number(s) or not _number(v) for s, v in reply.voters)
                or tuple(sorted(reply.voters)) != expected.evidence):
            raise ValueError("wrong or missing voter provenance")
        if ((reply.bit is not None and not _number(reply.bit))
                or reply.bit != expected.decision or reply.reason != expected.reason):
            raise ValueError("wrong decision or reason")
        c["queries"] += 1
        c["payloads"] += len(expected.evidence)
        c["checks"] += len(expected.refs)
        c["full_majority"] += int(expected.full_decision is not None)
        c["omitted_majority"] += int(reply.bit is None and expected.full_decision is not None)
        c["wrong_majority"] += int(reply.bit is not None and expected.full_decision is not None
                                   and reply.bit != expected.full_decision)
        c["unsupported_majority"] += int(reply.bit is not None and expected.full_decision is None)
        c["aba"] += int(expected.aba)
        if expected.aba:
            c["aba_correct"] += int(reply.bit == expected.full_decision)
            c["aba_all_sources"] += int(len(expected.evidence) == len(expected.support))
        c["overflow"] += int(expected.reason == "overflow")
    expected_counts = dict(requests=c["queries"], payloads=c["payloads"],
                           checks=c["checks"], overflows=c["overflow"])
    if any(type(run.work.get(k, 0)) is not int or run.work.get(k, 0) != n
           for k, n in expected_counts.items()):
        raise ValueError("inconsistent workload")
    return dict(c)


def _substitution():
    """Identical full wire and clock. Only a sealed intended source changes."""
    key = (1, 2, 3)
    public = r.Wire(3, (r.Write(0, 1, key, 1), r.Write(1, 1, key, 1),
                        r.Write(2, 1, key, 1)), (r.Withdraw(0, 1), r.Query(key, 1)))
    run = r.play(public, "three")
    verify(public, "three", run)
    answer, = run.replies
    voters = {s for s, _ in answer.voters}
    if answer.bit != 1 or voters != {1, 2}:
        raise ArithmeticError("same-value substitution fixture drift")
    # Ask for origin 0 (withdrawn) versus 1 (live), equiprobable. A query
    # that does not encode this difference cannot decide both correctly.
    return dict(worlds=2, bit_matches=2, requested_source_backed=sum(s in voters for s in (0, 1)),
                withdrawn_votes=0, min_equiprobable_use_or_refuse_error=.5)


def _overflow():
    key = (1, 2, 3)
    records = tuple(r.Write(s, 1, key, 1, allowed=s < 2) for s in range(9))
    wire = r.Wire(9, records, (r.Query(key, 0),))
    x = verify(wire, "three", r.play(wire, "three"))
    return dict(matching_headers=9, authorized=2, overflows=x["overflow"],
                missed_majorities=x["omitted_majority"], opened=x["payloads"])


def report(seeds=(69001, 69002), loads=(0, 256, 2048), profiles=16):
    """Verify returned runs before inspecting the sealed outcomes."""
    seeds, loads = tuple(seeds), tuple(loads)
    if (not seeds or len(set(seeds)) != len(seeds) or not loads or len(set(loads)) != len(loads)):
        raise ValueError("empty or repeated design")
    result = {}
    for load in loads:
        panel = {a: Counter() for a in r.ARMS}
        for seed in seeds:
            wire, sealed = r.fixture(seed, load, profiles)
            for arm in r.ARMS:
                trial = r.play(wire, arm)
                panel[arm].update(verify(wire, arm, trial))
                for answer, label in zip(trial.replies, sealed, strict=True):
                    # Probabilities .25, .5, .75; integer loss unit = 1/16.
                    forecast = 2 if answer.bit is None else 1+2*answer.bit
                    panel[arm]["loss16"] += (forecast-4*label.outcome)**2
                    panel[arm]["answered_unrequested"] += int(answer.bit is not None and label.desired is None)
                    panel[arm]["answered_wrong"] += int(answer.bit is not None and label.desired is not None
                                                        and answer.bit != label.desired)
        result[str(load)] = {a: dict(row) for a, row in panel.items()}
    return dict(status="PARTIAL", release="BLOCKED", scope="synthetic only",
                seeds=list(seeds), profiles_per_seed=profiles, panels=result,
                indistinguishable=_substitution(), authorization_overflow=_overflow())
