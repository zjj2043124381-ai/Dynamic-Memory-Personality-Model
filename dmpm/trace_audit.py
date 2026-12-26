"""A finite two-trace model for testing what a memory intervention removes.

Run python -B -m dmpm.trace_audit. All histories are synthetic. An external
audit may revisit the original inputs. An online predictor only sees the
inputs as they arrive. State counts do not include the public transition rule.
"""
from __future__ import annotations

import json
from itertools import product

LEVELS = range(8)
SIGNS = (-1, 1)


def _level(n):
    if type(n) is not int or n not in LEVELS:
        raise ValueError("use an integer level from 0 to 7")
    return n


def _clip(n):
    return min(7, max(0, n))


def _sign(x):
    if type(x) is not int or x not in SIGNS:
        raise ValueError("evidence must be -1 or +1")
    return x


def bridge(a, b, gate, evidence):
    """Apply a prior association gate and then admit the new evidence.

    gate=0 switches off one route into the first trace. The second trace
    can still respond to the evidence when the first is already strong.
    """
    _level(a)
    _level(b)
    _sign(evidence)
    if type(gate) is not int or gate not in (0, 1):
        raise ValueError("the association gate is zero or one")
    u = _clip(a + gate * evidence * (1 + (a >= 4)))
    return u, _clip(b + evidence * (u >= 4))


def advance(state, evidence):
    """One later observation, with the new first level gating the second."""
    a, b = state
    u = _clip(_level(a) + _sign(evidence))
    return u, _clip(_level(b) + evidence * (u >= 4))


def _run(state, tail):
    for x in tail:
        state = advance(state, x)
    return state


def compare(a, b, gate, evidence, tail=()):
    """Fixed-input interventions. The suffix is identical for every arm."""
    tail = tuple(tail)
    observed = bridge(a, b, gate, evidence)
    clean = bridge(a, b, 0, evidence)
    return {
        "observed": _run(observed, tail),
        "gate_off": _run(clean, tail),
        "restore_first": _run((a, observed[1]), tail),
        "drop_event": _run((a, b), tail),
    }


def panel(exclude_fixture=False):
    """Count complete four-step paths. Distinct paths are not independent people."""
    if type(exclude_fixture) is not bool:
        raise ValueError("exclude_fixture must be boolean")
    rows = different = residue = overdropped = reversal = active = 0
    endpoint_sum = [0, 0]
    for a, b, g, x in product(LEVELS, LEVELS, (0, 1), SIGNS):
        if exclude_fixture and (a, b) == (3, 2):
            continue
        start = compare(a, b, g, x)
        initial = start["observed"][1] - start["gate_off"][1]
        for tail in product(SIGNS, repeat=4):
            result = compare(a, b, g, x, tail)
            target, actual = result["gate_off"], result["observed"]
            rows += 1
            active += g
            different += actual != target
            residue += result["restore_first"] != target
            overdropped += result["drop_event"] != target
            reversal += initial * (actual[1] - target[1]) < 0
            for j in (0, 1):
                endpoint_sum[j] += actual[j]
    return dict(paths=rows, gate_on=active, observed_differs=different,
                restore_residual=residue, drop_mismatch=overdropped,
                second_reversals=reversal, endpoint_sum=endpoint_sum)


def paired_states():
    """All paired states immediately after the two inputs.

    The capacity calculation below closes these under both possible inputs.
    The optional shadow uses the *same* subsequent evidence as the original.
    A decoder may be asked about either world, either coordinate, and any
    threshold 1..7, at any step including immediately after the bridge.
    """
    return {(bridge(a, b, g, x), bridge(a, b, 0, x))
            for a, b, g, x in product(LEVELS, LEVELS, (0, 1), SIGNS)}


def capacity():
    """Exact fixed-width state requirements, excluding shared code and scratch."""
    pairs = paired_states()
    ordinary = {observed for observed, _ in pairs}
    waiting = {tuple(bridge(a, b, g, x) for x in SIGNS)
               for a, b, g in product(LEVELS, LEVELS, (0, 1))}
    layer = pairs
    through = []
    while layer:
        through.append(len(pairs))
        layer = {(advance(actual, x), advance(shadow, x))
                 for actual, shadow in layer for x in SIGNS} - pairs
        pairs = pairs | layer
    return {
        "before_evidence_if_gate_arrives_first": len(waiting),
        "ordinary": len(ordinary),
        "paired_through_depth": through,
        "paired_all": len(pairs),
        "paired_bits": (len(pairs) - 1).bit_length(),
    }


def endogenous():
    """A different estimand: evidence is downstream of the gate.

    For a uniform draw on the four midpoints, positive evidence occurs if
    draw < 1/4 + gate/2. Compare holding the evidence fixed with regenerating
    it at the same draw. Use every initial pair and every four-step suffix.
    """
    rows = changed_signal = changed_end = 0
    for a, b, g, draw in product(LEVELS, LEVELS, (0, 1), (1, 3, 5, 7)):
        x = 1 if draw < 2 + 4 * g else -1
        regenerated = 1 if draw < 2 else -1
        for tail in product(SIGNS, repeat=4):
            fixed = _run(bridge(a, b, 0, x), tail)
            total = _run(bridge(a, b, 0, regenerated), tail)
            rows += 1
            changed_signal += x != regenerated
            changed_end += fixed != total
    return dict(paths=rows, changed_signal=changed_signal, different_end=changed_end)


def demo():
    return {
        "all_pairs": panel(),
        "excluding_worked_example": panel(True),
        "regenerate_evidence": endogenous(),
        "capacity": capacity(),
        "worked_example": compare(3, 2, 1, 1),
        "sign_reversal": compare(3, 1, 1, 1, (1, -1, 1, -1)),
    }


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2, allow_nan=False))
