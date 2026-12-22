"""Time-forward stress test of the same update law in two public self-report panels.

Only calendar cues and earlier reports enter predictions. Missing answers are
not imputed. Day of week comparisons are within person, not across datasets.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from math import fsum, log, sqrt
from numbers import Real
from pathlib import Path

import numpy as np

from . import states
from .conversation import response

RULES = ("full", "direct", "fixed", "monotone", "constant_gain", "mean_bridge")


def panels(g_file, b_file):
    with g_file.open("rb") as f:
        group = states.load_public(f)
    origin = min(p[0][0] for p in group) // 86400
    g = []
    for series in group:
        rows = [((s-origin*86400)/86400, (ratings[0]-1)/6) for s, ratings in series]
        if sum(t < 21 for t,_ in rows) >= 3 and any(21 <= t < 28 for t,_ in rows):
            g.append(rows)
    other = list(states._beck_rows(b_file.read_bytes()))
    b = [[(t,x) for t,x,_,_ in seq if x is not None]
         for seq in states._item_series(other, "talkative", 7, 14)]
    return [("extraversion", g, 28), ("talkative", b, 7)]


def trajectory(rows, lock, freeze=False):
    """One time-forward pass. The outcome in column k enters only after its forecast."""
    if len(rows) < 2:
        raise ValueError("need history and future")
    ticks, y = np.array(rows, dtype=float).T
    if (not np.isfinite(ticks).all() or not np.all(np.diff(ticks) > 0)
            or not np.all((y >= 0) & (y <= 1)) or not ticks[0] < lock <= ticks[-1]):
        raise ValueError("need ordered timestamps, bounded scores and a valid split")
    days = np.floor(ticks).astype(int) % 7
    # Round to the recorded second to avoid floating-point bin-edge errors.
    slots = np.rint(ticks*86400).astype(np.int64) % 86400 // 14400
    sim = .5*np.equal.outer(days, days) + .5*np.equal.outer(slots, slots)
    np.fill_diagonal(sim, 0.)
    n = len(y)
    w = np.full((len(RULES), n), .6)
    result = []
    for k in range(n):
        past = slice(0, k)
        if ticks[k] >= lock:
            end = int(np.searchsorted(ticks, lock)) if freeze else k
            prior = y[:end]
            access = .25 + .75*sim[k,:end]
            # Relative to the newest usable answer, common factors cancel.
            # This keeps the largest mass at one even after a long gap.
            clock = np.exp2((ticks[:end]-ticks[end-1])/7)
            mass = w[:,:end] * access
            fitted = mass @ prior / mass.sum(axis=1)
            forecast = {"mean":prior.mean(), "last":prior[-1],
                        "decay":np.average(prior, weights=clock),
                        "read":np.average(prior, weights=access),
                        "read_decay":np.average(prior, weights=access*clock),
                        "write_only":np.average(prior, weights=w[0,:end]),
                        "blend":.5*(prior.mean()+np.average(prior, weights=access)),
                        **dict(zip(RULES, fitted))}
            result.append((k, forecast))
            if freeze:
                continue
        if k == 0:
            continue
        before = w[:, past]
        gate = before.copy()
        gate[2] = .5
        d = sim[k, past]
        bridge = (gate*d) @ sim[past, past]
        bridge[1] = 0
        bridge[5] /= max(k-1, 1)
        relation = d + (1-d)*bridge/(.125+bridge)
        a = relation*(.5 + .5*gate)
        signal = response(a)
        signal[3] = np.clip((a[3]-.20)/.75, 0, 1)
        gain = .55*(.7+.3*np.abs(y[k]-y[past]))
        g = gain*signal
        g[4] = .55*signal[4]
        before += g*np.where(g > 0, 1-before, before)
    return result, w


def report(series, lock, *, freeze=False, draws=4999, seed=9051):
    if type(draws) is not int or draws <= 0:
        raise ValueError("positive bootstrap draws required")
    loss, counts = [], []
    for rows in series:
        if not rows or rows[-1][0] < lock:
            continue
        out, _ = trajectory(rows, lock, freeze)
        counts.append(len(out))
        loss.append({name:np.mean([(p[name] - rows[i][1])**2 for i,p in out])
                     for name in out[0][1]})
    if len(loss) < 2:
        raise ValueError("too few test participants")
    scores = {name:np.array([x[name] for x in loss]) for name in loss[0]}
    idx = np.random.default_rng(seed).integers(len(loss), size=(draws, len(loss)))
    comparisons = {}
    for name, values in scores.items():
        if name == "full":
            continue
        delta = values - scores["full"]
        comparisons[name] = dict(gain=float(delta.mean()), worse=int((delta<0).sum()),
                                 interval=np.quantile(delta[idx].mean(axis=1), [.025,.975]).tolist())
    return dict(people=len(loss), reports=sum(counts), seed=seed, draws=draws,
                mse={k:float(v.mean()) for k,v in scores.items()}, versus_full=comparisons)


def planned_gain(rows, *, claims):
    """Bound one person's average gain over predeclared opportunities.

    Supply (block, baseline, alternative, enabled, observed_or_None).
    Block sizes and the family of claims must be fixed in advance.
    The confidence statement requires independent blocks. Do not assume
    that adjacent days of a longitudinal panel meet this condition.
    """
    if type(claims) is not int or claims < 1:
        raise ValueError("positive number of planned claims required")
    blocks = Counter()
    lo, hi = [], []
    missing = active = 0
    for block, b, d, enabled, y in rows:
        if type(block) is not int or block < 0 or type(enabled) is not bool:
            raise ValueError("need integer block and Boolean decision")
        for x in (b, d) if y is None else (b, d, y):
            if not isinstance(x, Real) or isinstance(x, bool) or not 0 <= x <= 1:
                raise ValueError("scores must be real values in [0,1]")
        blocks[block] += 1
        active += enabled
        missing += enabled and y is None
        outcomes = (0., 1.) if y is None else (float(y),)
        gains = [(float(b)-v)**2 - (float(d)-v)**2 for v in outcomes] if enabled else [0.]
        lo.append(min(gains))
        hi.append(max(gains))
    n = len(lo)
    if not n:
        raise ValueError("empty plan")
    weight_square = fsum((k/n)**2 for k in blocks.values())
    radius = sqrt(2*(log(claims)-log(.05))*weight_square)
    return dict(planned=n, active=active, missing_active=missing, blocks=len(blocks),
                claims=claims, gain_min=fsum(lo)/n, gain_max=fsum(hi)/n,
                radius=radius, lower_if_independent=fsum(lo)/n-radius)


def benefit_demo():
    """One favorable path, two assumptions about replication."""
    def run(length, tied):
        return planned_gain(((0 if tied else day, 0., 1., True, 1.)
                             for day in range(length)), claims=24)
    return dict(source="synthetic", eight=run(8, False),
                separate=run(64, False), shared=run(64, True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gundogdu", type=Path, nargs="?")
    p.add_argument("beck", type=Path, nargs="?")
    p.add_argument("--benefit-demo", action="store_true", help="synthetic dependence example")
    args = p.parse_args()
    if args.benefit_demo:
        if args.gundogdu is not None or args.beck is not None:
            p.error("--benefit-demo does not use panel files")
        print(json.dumps(benefit_demo(), allow_nan=False, indent=2))
        return
    if args.gundogdu is None or args.beck is None:
        p.error("supply both panels or --benefit-demo")
    out = {name:{k:report(rows, lock, freeze=flag)
                 for k,flag in [("rolling", False), ("frozen", True)]}
           for name, rows, lock in panels(args.gundogdu, args.beck)}
    print(json.dumps(out, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
