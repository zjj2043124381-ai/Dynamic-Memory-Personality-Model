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

RULES = ("full", "direct", "fixed", "monotone", "constant_gain", "mean_bridge",
         "recovery", "no_rebound")


# Constant-gate linear competitors inspired by Titans (eqs. 12–15).
# Each tuple gives momentum, forgetting, and whether to pause inactive coordinates.
ASSOCIATIVE = {
    "delta": (0., 0., False),
    "delta_momentum": (.5, 0., False),
    "delta_forget": (0., .02, False),
    "delta_both": (.5, .02, False),
    "delta_local": (.5, .02, True),
}


def _calendar_keys(days, slots):
    # k_i · k_j = .25 + .375 I(same weekday) + .375 I(same slot).
    keys = np.zeros((len(days), 14))
    idx = np.arange(len(days))
    keys[:, 0] = .5
    keys[idx, 1+days] = sqrt(.375)
    keys[idx, 8+slots] = sqrt(.375)
    return keys


def _associative_path(keys, values, end):
    """Predict before feedback. At and beyond end, serve queries without writes."""
    beta, alpha, pause = np.array(list(ASSOCIATIVE.values())).T
    mass = np.zeros((len(ASSOCIATIVE), keys.shape[1]))
    velocity = np.zeros_like(mass)
    out = np.empty((len(keys), len(mass)))
    for t, key in enumerate(keys):
        raw = .5 + mass @ key
        out[t] = np.clip(raw, 0., 1.)
        if t >= end:
            continue
        # The half-squared loss is differentiated before clipping.
        step = beta[:, None]*velocity + .25*(values[t]-raw)[:, None]*key
        active = (pause[:, None] == 0) | (key != 0)
        mass = np.where(active, (1.-alpha[:, None])*mass+step, mass)
        velocity = np.where(active, step, velocity)
    return out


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
    forecasts, weights, _ = _trajectory(rows, lock, freeze)
    return forecasts, weights


def _trajectory(rows, lock, freeze):
    recovery = RULES.index("recovery")
    capped = RULES.index("no_rebound")
    audit = Counter(weak=0, strengthened=0, crossed=0)
    if len(rows) < 2:
        raise ValueError("need history and future")
    ticks, y = np.array(rows, dtype=float).T
    if (not np.isfinite(ticks).all() or not np.all(np.diff(ticks) > 0)
            or not np.all((y >= 0) & (y <= 1)) or not ticks[0] < lock <= ticks[-1]):
        raise ValueError("need ordered timestamps, bounded scores and a valid split")
    # Both source panels have at most one-second resolution. Do not use a
    # subsecond ordering that the recorded data cannot establish.
    if np.any(np.abs(ticks) >= 2**52/86400):
        raise ValueError("timestamps outside one-second precision")
    seconds = np.rint(ticks*86400).astype(np.int64)
    if np.any(seconds[1:] <= seconds[:-1]):
        raise ValueError("two answers in the same recorded second")
    if np.any((seconds/86400 < lock) != (ticks < lock)):
        raise ValueError("second rounding changes the history/test split")
    days = seconds // 86400 % 7
    slots = seconds % 86400 // 14400
    sim = .5*np.equal.outer(days, days) + .5*np.equal.outer(slots, slots)
    np.fill_diagonal(sim, 0.)
    n = len(y)
    stop = int(np.searchsorted(ticks, lock)) if freeze else n
    online = _associative_path(_calendar_keys(days, slots), y, stop)
    w = np.full((len(RULES), n), .6)
    result = []
    flat = .5
    for k in range(n):
        past = slice(0, k)
        if ticks[k] >= lock:
            end = min(k, stop)
            prior = y[:end]
            access = .25 + .75*sim[k,:end]
            # Relative to the newest usable answer, common factors cancel.
            # This keeps the largest mass at one even after a long gap.
            clock = np.exp2((ticks[:end]-ticks[end-1])/7)
            mass = w[:,:end] * access
            fitted = mass @ prior / mass.sum(axis=1)
            mean = prior.mean()
            forecast = {"mean":mean, "last":prior[-1],
                        "shrink_third":.5+(mean-.5)/3,
                        "neutral":.5, "delta_flat":flat,
                        "decay":np.average(prior, weights=clock),
                        "read":np.average(prior, weights=access),
                        "read_decay":np.average(prior, weights=access*clock),
                        "write_only":np.average(prior, weights=w[0,:end]),
                        "blend":.5*(mean+np.average(prior, weights=access)),
                        **dict(zip(ASSOCIATIVE, online[k])),
                        **dict(zip(RULES, fitted))}
            result.append((k, forecast))
            if freeze:
                continue
        flat += .25*(y[k]-flat)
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
        for j in (recovery, capped):
            a[j] = np.maximum(a[j], d*(bridge[j]/(.125+bridge[j])))
        signal = response(a)
        signal[3] = np.clip((a[3]-.20)/.75, 0, 1)
        gain = .55*(.7+.3*np.abs(y[k]-y[past]))
        g = gain*signal
        g[4] = .55*signal[4]
        disabled = gate[capped] <= .4
        g[capped, disabled] = np.minimum(0., g[capped, disabled])
        before += g*np.where(g > 0, 1-before, before)
        if k < n-1:  # Exclude the update after the last scored prediction.
            weak = gate[recovery] <= .4
            audit["weak"] += int(weak.sum())
            audit["strengthened"] += int((weak & (before[recovery] > gate[recovery])).sum())
            audit["crossed"] += int((weak & (before[recovery] > .4)).sum())
    return result, w, audit


def report(series, lock, *, freeze=False, draws=4999, seed=9051):
    if type(draws) is not int or draws <= 0:
        raise ValueError("positive bootstrap draws required")
    loss, counts, displacements, answers = [], [], [], []
    recovery = Counter(people_crossed=0, people_changed=0, changed=0)
    for rows in series:
        if not rows or rows[-1][0] < lock:
            continue
        out, _, audit = _trajectory(rows, lock, freeze)
        recovery.update(audit)
        recovery["people_crossed"] += int(audit["crossed"] > 0)
        changed = sum(1 for _, p in out if abs(p["recovery"]-p["no_rebound"]) > 1e-12)
        recovery["people_changed"] += int(changed > 0)
        recovery["changed"] += changed
        counts.append(len(out))
        displacements.append(np.mean([(p["mean"]-.5)**2 for _,p in out]))
        answers.append(np.mean([rows[i][1] for i,_ in out]))
        loss.append({name:np.mean([(p[name] - rows[i][1])**2 for i,p in out])
                     for name in out[0][1]})
    if len(loss) < 2:
        raise ValueError("too few test participants")
    scores = {name:np.array([x[name] for x in loss]) for name in loss[0]}
    idx = np.random.default_rng(seed).integers(len(loss), size=(draws, len(loss)))

    def paired(delta, *, simultaneous=False):
        # Preserve unrounded losses. Only discrete win/tie counts need tolerance.
        out = dict(gain=float(delta.mean()), worse=int((delta < -1e-12).sum()),
                   tied=int((np.abs(delta) <= 1e-12).sum()))
        key, level = ("interval_975", .0125) if simultaneous else ("interval", .025)
        out[key] = np.quantile(delta[idx].mean(axis=1), [level, 1-level]).tolist()
        return out

    comparisons = {}
    for name, values in scores.items():
        if name == "full":
            continue
        delta = values - scores["full"]
        comparisons[name] = paired(delta)
    # Two-panel contrast, positive when adding both terms helps plain delta.
    diff = scores["delta"] - scores["delta_both"]
    comparison = paired(diff, simultaneous=True)
    mse = {k:float(v.mean()) for k,v in scores.items()}
    # The family minimum uses evaluation outcomes. Never feed it into forecasts.
    b0 = float(np.mean(displacements))
    slope = (mse["neutral"] + b0 - mse["mean"])/(2*b0) if b0 else 0.
    slope = min(1., max(0., slope))
    best = ((1-slope)*mse["neutral"] + slope*mse["mean"] - slope*(1-slope)*b0)
    shrinkage = dict(mean_answer=float(np.mean(answers)), mean_offset_sq=b0,
                     hindsight_fraction=slope, hindsight_mse=best,
                     third_minus_forget=paired(scores["shrink_third"]-scores["delta_forget"]))
    return dict(people=len(loss), reports=sum(counts), seed=seed, draws=draws,
                delta_minus_both=comparison, shrinkage=shrinkage,
                recovery=dict(**recovery, capped_minus_recovery=paired(
                    scores["no_rebound"]-scores["recovery"])),
                mse=mse, versus_full=comparisons)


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
