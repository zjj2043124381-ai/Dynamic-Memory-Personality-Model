"""Test architecture weighting separately from selective archive access at visit 4."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from . import incremental as v

MIXES = ("equal", "adaptive")
FAMILY = 12


def blend(p, y):
    """Aggregate *probabilities* before applying the common risk budget.

    Public log losses alone set weights at the next trial. Never inspect the
    shadow score of an unpurchased personal forecast. The same weights apply
    to all archive strengths.
    """
    if (p.ndim != 3 or p.shape[1:] != (3, len(y)) or not np.isin(y, [-1, 1]).all()
            or not ((p > 0.) & (p < 1.)).all()):
        raise ValueError("expected models x doses x trials")
    loss = v.ts.score(p[:, 0], y)
    credit = np.zeros_like(loss)
    decay = .5**(1./50.)
    for t in range(1, len(y)):
        credit[:, t] = decay*credit[:, t-1]-.5*loss[:, t-1]
    w = softmax(credit, axis=0)
    return {"adaptive": (w[:, None, :]*p).sum(0), "equal": p.mean(0)}


def confirmation(values, pilot, fallback):
    """Require three of four leave-group-out predictions to beat the preset.

    values axes: fold, person, block after probe, previous status, dose.
    This vote measures sensitivity to training groups, not a confidence level.
    """
    if (values.ndim != 5 or values.shape[0] != 4 or values.shape[-2:] != (2, 2)
            or not np.isfinite(values).all() or pilot not in (1, 2)
            or fallback.shape != (values.shape[2]+1,) or not np.isin(fallback, range(3)).all()):
        raise ValueError("invalid fold predictions or reference")
    n, steps = values.shape[1:3]
    path = np.full((n, steps+1), pilot, dtype=int)
    for j in range(steps):
        state = (path[:, j] > 0).astype(int)
        q = values[:, :, j][:, np.arange(n), state]
        options = np.concatenate((np.zeros((4, n, 1)), q), axis=2)
        proposed = options.mean(0).argmax(1)
        safe = fallback[j+1]
        change = options[:, np.arange(n), proposed]-options[:, :, safe]
        path[:, j+1] = np.where((change > .00025).sum(0) >= 3, proposed, safe)
    return path


def policy(x, g, z, pilot, probe):
    """Two development visits from the same person stay in the same fold."""
    if len(x) % 2 or len(x) < 8:
        raise ValueError("expected two ordered, aligned development cohorts")
    people = len(x)//2
    ids = np.tile(np.arange(people), 2)
    if probe.shape != (len(z),) or pilot not in (1, 2):
        raise ValueError("only the paid initial strength is visible")
    estimates = []
    for i in range(4):
        train = ids % 4 != i
        scores = []
        for level in (1, 2):
            model = v.fit(x[train], g[train, :, level], probe=g[train, 0, pilot], restart=v.RESUME/2)
            pred, _ = v.estimate(z, probe, model)
            scores.append(pred[..., 0]-pred[..., 1])
        estimates.append(np.stack(scores, axis=-1))
    n = z.shape[1]+1
    stop, dose = v.fixed_plan(g[:, :n])
    fallback = dose*(np.arange(n) < stop)
    estimates = np.stack(estimates)
    a = confirmation(estimates, pilot, fallback)
    return dict(dynamic=(a, True), cut=(np.broadcast_to(fallback, a.shape), False),
                always=(np.full_like(a, pilot), False),
                first50=(np.broadcast_to(pilot*(np.arange(n) < 1), a.shape), False),
                no_vote=(v.follow(estimates.mean(0), pilot), True))


def evaluate(train, sample):
    x, source = train
    z, target = sample
    losses, averages, select = {}, {}, {}
    for k in (*v.MODELS, *MIXES):
        public, g = source[k]
        baseline, effects = target[k]
        pilot = 1+int(g[:, 0, 1:].mean(0).argmax())
        plans = policy(x, g, z, pilot, effects[:, 0, pilot])
        n = baseline.shape[1]
        scheduled = np.broadcast_to(plans["cut"][0][0], (len(g), n))
        select[k] = float((public[:, :n]-v.dose_gain(g[:, :n], scheduled, False)).mean())
        utilities = {name: v.dose_gain(effects, a, billed).mean(1) for name, (a, billed) in plans.items()}
        losses[k] = {name: baseline.mean(1)-net for name, net in utilities.items()}
        averages[k] = dict(net=float(utilities["dynamic"].mean()), common=float(baseline.mean()),
                           loss=float(losses[k]["dynamic"].mean()), cut=float(losses[k]["cut"].mean()))
        if k == "adaptive":
            actions = plans["dynamic"][0]
            ref = plans["cut"][0]
            paid = utilities
    current = losses["adaptive"]["dynamic"]
    winner = min(select, key=select.get)
    rival = min(v.MODELS, key=select.get)
    diffs = {"selected": losses[winner]["cut"]-current}
    for name in ("cut", "first50", "always", "no_vote"):
        diffs[name] = losses["adaptive"][name]-current
    for k in (*v.MODELS, "equal"):
        diffs[k] = losses[k]["dynamic"]-current
    if len(diffs) != FAMILY:
        raise AssertionError("unexpected family")
    same_policy = target["equal"][0].mean(1)-v.dose_gain(target["equal"][1], actions).mean(1)
    return dict(n=len(z), models=averages, selected=winner, best_single=rival,
                extra_cost_limit=float((losses[rival]["cut"]-current).mean()),
                fixed_actions_weight_effect=float((same_policy-current).mean()),
                deltas={k: v.b.contrast(d, FAMILY) for k, d in diffs.items()},
                policy_net={k: float(d.mean()) for k, d in paid.items()},
                tails={k: v.tail(d) for k, d in paid.items()},
                counts=np.bincount(actions.ravel(), minlength=3).tolist(),
                departures=int((actions[:, 1:] != ref[:, 1:]).sum()),
                versus_cut_wins=int((diffs["cut"] > 0.).sum()))


def fourth(raw):
    shared, early = v.cohorts(raw)
    prior = v.l.common_coefficients(shared)
    middle = v.next_visit(raw)
    _, old_ls, new, _ = v.ts.load(raw)
    _, old_ny, new_ny, _ = v.ts.load(raw, reverse=True)
    old_slow, new_slow = v.b.slow(raw)
    test = {"lisbon": list(zip(old_ls[:, -v.N:], new)),
            "ny": list(zip(old_ny[:, -v.N:], new_ny)),
            "slow": list(zip(old_slow, new_slow))}
    dev = {k: v.dose_frame(prior, early[k]+middle[k], pool=blend) for k in ("ny", "lisbon")}
    return {k: evaluate(dev["lisbon" if k == "ny" else "ny"],
                        v.dose_frame(prior, rows, pool=blend)) for k, rows in test.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    print(json.dumps(fourth(p.parse_args().archive.read_bytes()), allow_nan=False, sort_keys=True))
