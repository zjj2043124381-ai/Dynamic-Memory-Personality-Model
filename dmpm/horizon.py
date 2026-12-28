"""Test the net value of a three-block reading or suspension commitment.

The human trajectory is fixed. Holding a decision changes future access fees
and forecasts, not the participant's events. All label construction is offline.
"""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from . import incremental as v

WIDTH = 3
MODELS = ("linked", "state_window")
FAMILY = 2*3*2*5  # visits, cohorts, predictors, paired comparisons


def starts(n):
    if n < 2:
        raise ValueError("need a paid probe and at least one later block")
    return np.arange(1, n, WIDTH)


def spans(x):
    """Add only the scheduled length. No statistic of future decisions."""
    j = starts(x.shape[1]+1)
    size = np.diff(np.r_[j, x.shape[1]+1])
    return np.concatenate((x[:, j-1], np.broadcast_to(size[None, :, None],
                                                    (len(x), len(j), 1))), axis=-1)


def labels(g, cumulative):
    """Encode the signed advantage so v.targets subtracts one restart per run.

    For a three-block decision this is sum(g - READ) before any restart.
    CHECK cancels between on and off here, but is billed in the policy score.
    """
    j = starts(g.shape[1])
    if cumulative:
        values = np.add.reduceat(g-v.READ, j, axis=1)+v.READ
    else:
        values = g[:, j]
    return np.column_stack((g[:, 0], values))


def expand(a, n):
    j = starts(n)
    if a.shape[1] != len(j)+1 or not a[:, 0].all() or a.dtype != np.bool_:
        raise ValueError("one paid probe and one binary decision per window")
    return np.repeat(a, np.diff(np.r_[0, j, n]), axis=1)


def ledger(g, a, decisions):
    """Charge for a decision even when continuing the previous action."""
    value = v.payoff(g, a, False)
    value[:, decisions] -= v.CHECK
    return value.mean(1)


def matching(g, a):
    """Exact expected change under a uniform random permutation of whole plans.

    The population pays exactly the same total fees under every permutation.
    The difference is the covariance of gross gains and access by block.
    """
    return float(((a-a.mean(0))*g).mean())


def timing(g, a):
    """Uniformly re-time the same person's purchases within the same price class."""
    n = g.shape[1]
    j = starts(n)
    patterns = np.array([(True,)+p for p in product((False, True), repeat=len(j))])
    plans = expand(patterns, n)
    def prices(m):
        return np.stack((m.sum(1), ((~m[:, :-1]) & m[:, 1:]).sum(1)), axis=1)
    available = (prices(a)[:, None] == prices(plans)[None]).all(-1)
    count = available.sum(1)
    if np.any(count == 0):
        raise ValueError("infeasible price class")
    alternatives = (available.astype(float) @ plans)/count[:, None]
    return dict(flexible=int((count > 1).sum()), eligible=int(count.sum()),
                gain=float(((a-alternatives)*g).mean()))


def regret(g, a):
    """Unchanged one-step labels allow direct comparison across cadences."""
    old, new = a[:, :-1], a[:, 1:]
    d = g[:, 1:]-v.READ-v.RESUME*(~old)
    missed = np.maximum(d, 0.)*(~new)
    harm = np.maximum(-d, 0.)*new
    return dict(suspend=float((old*missed).sum()/a.size),
                remain_off=float(((~old)*missed).sum()/a.size),
                restore=float(((~old)*harm).sum()/a.size),
                continued_use=float((old*harm).sum()/a.size))


def compare(x, train, z, g):
    """Hold actions for the same duration under immediate and cumulative labels."""
    n = g.shape[1]
    if train.shape[1] != n:
        raise ValueError("match the training horizon to the evaluation schedule")
    j = starts(n)
    plans = {}
    for cumulative, name in ((False, "instant"), (True, "span")):
        network = v.fit(spans(x), labels(train, cumulative))
        costs, _ = v.estimate(spans(z), g[:, 0], network)
        plans[name] = (expand(v.decide(costs), n), j)
    costs, _ = v.estimate(z, g[:, 0], v.fit(x, train))
    plans["frequent"] = (v.decide(costs), np.arange(1, n))
    cutoff = v.choose_cut(train)
    for name, end in (("always", n), ("stop50", 2), ("dev_cut", cutoff)):
        plans[name] = (np.broadcast_to(np.arange(n) < end, g.shape), [])
    values = {k: ledger(g, a, times) for k, (a, times) in plans.items()}
    details = {}
    for k, (a, times) in plans.items():
        net = values[k]
        details[k] = dict(net=float(net.mean()), tail=v.tail(net),
                          calls=len(times), reads=int(a.sum()),
                          again=int((~a[:, :-1] & a[:, 1:]).sum()),
                          own_match=matching(g, a), **regret(g, a))
    for k in ("span", "instant"):
        details[k]["timing"] = timing(g, plans[k][0])
    differences = {k: values["span"]-y for k, y in values.items() if k != "span"}
    return dict(n=len(g), cut=int(cutoff), policies=details,
                deltas={k: v.b.contrast(d, FAMILY) for k, d in differences.items()},
                wins={k: int((d > 0.).sum()) for k, d in differences.items()})


def study(raw):
    shared, early = v.cohorts(raw)
    prior = v.l.common_coefficients(shared)
    train = {k: v.replay(prior, early[k], MODELS) for k in ("ny", "lisbon")}
    result = {}
    for visit, groups in (("third", v.next_visit(raw)), ("fourth", v.fourth_pairs(raw))):
        result[visit] = {}
        for k, pairs in groups.items():
            x, ref = train["lisbon" if k == "ny" else "ny"]
            z, observed = v.replay(prior, pairs, MODELS)
            n = z.shape[1]+1
            result[visit][k] = {
                m: compare(x[:, :n-1], ref[m][1][:, :n], z, observed[m][1]) for m in MODELS}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    print(json.dumps(study(p.parse_args().archive.read_bytes()), allow_nan=False, sort_keys=True))
