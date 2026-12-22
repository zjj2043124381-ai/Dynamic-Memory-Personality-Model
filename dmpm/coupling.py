"""Exact action-coupling envelope for the fixed synthetic feedback panel.

Condition on each of the 48 distinct initial histories. The exogenous script
is fixed for that history. A policy can depend on the joint prefix but not on
future action draws. This is a sensitivity analysis, not a causal estimate.
"""
from __future__ import annotations

import json
from math import fsum

from .plasticity import Episode, Rule, _feedback_input, replay


def _trees(initial, error, plan, suffix):
    """Track conditional action probabilities and corrected terminal readouts."""
    rule = Rule()
    clean = replay("p", initial, 1, rule)
    mistaken = replay("p", initial + [error], 1, rule)
    states = [(clean, mistaken)]
    levels = []
    for day, (_, cues, strength, flip, _) in enumerate(plan, 2):
        levels.append(tuple(tuple(s.read(("A",), day).probability for s in pair)
                            for pair in states))
        children = []
        for pair in states:
            for action in (-1, 1):
                event = Episode("p", f"m{day}", day, day, cues,
                                -action if flip else action, strength)
                children.append(tuple(s.observe([event], rule) for s in pair))
        states = children

    # A path indexes the realized actions, not their probability. After
    # deleting X the same action path has exactly the same remaining log in
    # both arms. Use its clean replay for each, even for unlikely paths.
    terminal = []
    for state, _ in states:
        for event in suffix:
            state = state.observe([event], rule)
        terminal.append(tuple(state.read((c,), 16).probability for c in "BCDEF"))
    return levels, terminal


def _mix(values, p, q, both):
    """Expectation over the outcomes 00, 01, 10, 11."""
    a, b, c, d = values
    return fsum(((1 - p - q + both)*a, (q - both)*b, (p - both)*c, both*d))


def _backward(levels, terminal):
    """Sharp extrema and three specified couplings, plus a no-error control."""
    hits = [[max(abs(x - y) for x, y in zip(left, right)) > .01
             for right in terminal] for left in terminal]
    table = [[(int(hit),)*6 for hit in row] for row in hits]
    for level in reversed(levels):
        previous = []
        for i, (p, _) in enumerate(level):
            row = []
            for j, (same, q) in enumerate(level):
                children = tuple(zip(table[2*i][2*j], table[2*i][2*j+1],
                                     table[2*i+1][2*j], table[2*i+1][2*j+1]))
                # Every feasible joint action law is parameterized by
                # P(11). Each continuation value is affine in this mass.
                lo, hi = max(0., p + q - 1.), min(p, q)
                low = min(_mix(children[0], p, q, z) for z in (lo, hi))
                high = max(_mix(children[1], p, q, z) for z in (lo, hi))
                row.append((low, high, _mix(children[2], p, q, hi),
                            _mix(children[3], p, q, p*q), _mix(children[4], p, q, lo),
                            _mix(children[5], p, same, p*same)))
            previous.append(row)
        table = previous
    return table[0][0], sum(map(sum, hits))


def study():
    """Expected number over a fixed panel, integrating over six action draws."""
    histories = set()
    estimates = []
    hit_leaves = 0
    for index in range(48):
        initial, error, plan, suffix, _ = _feedback_input(index)
        key = tuple(initial)
        if key in histories:
            raise ValueError("repeated initial history requires a joint information set")
        histories.add(key)
        values, count = _backward(*_trees(initial, error, plan, suffix))
        estimates.append(values)
        hit_leaves += count
    names = ("minimum", "maximum", "common", "independent", "opposite", "independent_no_error")
    return dict(synthetic=True, distinct_initial_histories=len(histories),
                terminal_pairs=len(histories)*4**len(plan), qualifying_terminal_pairs=hit_leaves,
                expected_count={name: fsum(col) for name, col in zip(names, zip(*estimates))})


if __name__ == "__main__":
    print(json.dumps(study(), allow_nan=False, indent=2))
