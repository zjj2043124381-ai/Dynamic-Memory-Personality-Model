"""Exploratory R65 synthetic lineage stress, no respondent data or file IO.

A value can remain available from another source without preserving authority
to cite a deleted source. The checkpoint below is a logical state in memory.
It does not establish physical erasure, backup coverage or real model unlearning.
"""
from fractions import Fraction as F
from itertools import permutations
import json


# Edges point to immediate parents. C is shared by two paths from A.
PARENTS = {"S": ("A",), "I": ("A",), "C": ("S", "I"), "D": ("C",)}
TRACE = ((1, 1), (3, 0), (2, 1), (4, None), (3, 0), (1, 1))


def propagation(steps=4):
    """A is one mistaken root. B and C are two independent correct roots."""
    if type(steps) is not int or not 0 <= steps <= 30:
        raise ValueError("steps must be an integer in 0..30")
    scores = [F(2**j, 2**j+2)**2 for j in range(steps+1)]
    # Five copies of a single 80%-reliable binary observation. Both classes
    # have prior 1/2, errors symmetric. The independent posterior is spurious.
    true = F(4, 5)
    inflated = F(4**5, 1+4**5)
    return dict(
        copies=[2**j for j in range(steps+1)], raw_brier=list(map(float, scores)),
        initial=float(scores[0]), summed_after_copies=float(sum(scores[1:])),
        deduplicated_after_copies=float(steps*scores[0]), no_write=0.,
        five_copies=dict(actual_posterior=float(true), naive_posterior=float(inflated),
                         expected_brier=float(true*(1-true)),
                         extra_brier=float((inflated-true)**2)))


def closure(source, parents=PARENTS):
    """Count each reachable node once, but inspect both edges into a join."""
    pending, seen = [source], {source}
    children = {}
    for node, upstream in parents.items():
        for p in upstream:
            children.setdefault(p, []).append(node)
    edges = 0
    while pending:
        for node in children.get(pending.pop(), ()):
            edges += 1
            if node not in seen:
                seen.add(node)
                pending.append(node)
    return seen, edges


def _apply(floor, event):
    """Latest version wins. A deletion at the same version dominates a write."""
    rev, bit = event
    if type(rev) is not int or rev <= 0 or (bit is not None and
            (type(bit) is not int or bit not in (0, 1))):
        raise ValueError("bad revision")
    v, current = floor
    if rev < v or (rev == v and current is None):
        return floor
    if rev == v and bit is not None and bit != current:
        raise ValueError("conflicting immutable write")
    return event


def versions(events=TRACE):
    floor = (0, None)
    last, guarded = [], []
    for event in events:
        floor = _apply(floor, event)
        last.append(event[1])
        guarded.append(floor[1])
    return dict(arrival=last, guarded=guarded, floor=floor[0])


def _credit(requested, expected_bit, returned, forbidden):
    """Score the returned (source, value) without substituting bit equality for trust."""
    source, bit = returned
    return dict(value_match=bit == expected_bit, source_match=source == requested,
                reads_revoked_source=source in forbidden)


def withdrawal(mode):
    """Replay an archive containing an A-derived diamond and independent U.

    U and A happen to contain 1. A read that asks for U is legitimate. Using
    U to satisfy a source-specific A request is a substitution, even if the
    bit is correct. Each checkpoint carries the output and origin revision of
    staged derivatives so they can be invalidated after a restart.
    """
    if mode not in ("root_only", "read_guard", "purge_no_floor", "complete"):
        raise ValueError("unknown withdrawal policy")
    root = (1, 1)
    independent = {"U": (1, 1)}
    # Simulate a pre-withdrawal staging snapshot containing all its derivatives.
    pending = {node: root for node in PARENTS}
    derived = pending.copy()
    drop, edges = closure("A")
    root = _apply(root, (2, None))
    if mode in ("complete", "purge_no_floor"):
        for node in drop:
            derived.pop(node, None)
    # Separate logical denial from stale state still retained in a cache.
    def audit():
        stale = root[1] is not None
        unsafe = sum(k == root or mode == "root_only" for k in derived.values())
        return dict(retained=len(derived)+int(stale),
                    readable=unsafe+int(stale), reachable_via_agent=bool(
                        "D" in derived and (derived["D"] == root or mode == "root_only")))

    at_revoke = audit()
    # Persist just the current authority floor and live materializations.
    # The untrusted delayed snapshot is external to this logical checkpoint.
    state = json.dumps((None if mode == "purge_no_floor" else root, derived, independent))
    saved, stored, surviving = json.loads(state)
    root = (0, None) if saved is None else tuple(saved)
    derived = {k: tuple(v) for k, v in stored.items()}
    root = _apply(root, (1, 1))
    for node, record in pending.items():
        if record == root or mode == "root_only":
            derived[node] = record
    at_restart = audit()
    alternate = ("U", surviving["U"][1])
    return dict(at_revoke=at_revoke, after_replay=at_restart, closure_size=len(drop),
                dependency_edges=edges, independent_source_allowed="U" not in drop,
                requested_A_readable=root[1] is not None,
                independent_request=_credit("U", 1, alternate, drop),
                equal_value_fallback=_credit("A", 1, alternate, drop))


def ambiguity():
    """Two indistinguishable requests, opposite correct keys and bits.

    A fair prior gives a 1/2 hard-key accuracy ceiling without verification.
    Under the synthetic symmetric 80% signal, use the posterior as forecast.
    A refusal (p=.5) has zero false citations and zero coverage.
    """
    verified = F(4, 5)
    loss = verified*(1-verified)
    return dict(blind_key_accuracy=.5, blind_hard_brier=.5, refusal_brier=.25,
                verified_key_accuracy=float(verified), verified_brier=float(loss),
                break_even_check_fee=float(F(1, 4)-loss))


def report():
    arrivals = set(permutations(TRACE))
    return dict(status="PARTIAL", release="BLOCKED", synthetic=True, exploratory=True,
                propagation=propagation(), versions=versions(), ambiguity=ambiguity(),
                orderings=len(arrivals),
                resurrections={k: sum(versions(order)[k][-1] is not None
                                      for order in arrivals)
                               for k in ("arrival", "guarded")},
                withdrawal={m: withdrawal(m) for m in
                            ("root_only", "read_guard", "purge_no_floor", "complete")})
