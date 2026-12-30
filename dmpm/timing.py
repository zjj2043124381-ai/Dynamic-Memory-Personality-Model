"""Timing of access to an incomplete personal history under a common forecast.

Off-line losses are available to the evaluator. The gate sees evidence only
from purchased past blocks and completed public observations. No per-person
data are returned by the command line.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from . import ownership as own

r = own.review.r
g = r.g
B, T, W, N = r.B, r.T, r.W, r.N
SCALE = dict(linked=3., Q=3., window=2., state_window=3.)
EVAL = 1.e-6
MENU = np.array([[int(s) for s in bin(j)[2:]] for j in range(N, 2*N)], bool)
READS = MENU.sum(1)
RESTARTS = (~MENU[:, :-1] & MENU[:, 1:]).sum(1)
COST = (READS*(r.READ+r.CHECK) + RESTARTS*r.RESUME)/B
SAME = (READS[:, None] == READS) & (RESTARTS[:, None] == RESTARTS)


def segments(history):
    """Consecutive runs. Neither missing outcomes nor elapsed trials are imputed."""
    if not history:
        raise ValueError("empty visit")
    trial = np.array(sorted(history))
    rows = np.array([history[t] for t in trial], float)
    if rows.shape != (len(trial), 3) or not np.isin(rows, (-1., 1.)).all():
        raise ValueError("invalid signed triples")
    return tuple(np.split(rows, np.flatnonzero(np.diff(trial) != 1)+1))


def eligible(people):
    first, second = range(2, 122), range(2, 152)
    return [(segments(old), np.array([now[t] for t in second], float))
            for old, now in people if not all(t in old for t in first)
            and all(t in now for t in second)]


def cohort(raw):
    own.nspn.cohort(raw)  # also validates digest and the original stratum
    pairs = eligible(own.nspn.parse(raw))
    if len(pairs) != 115:
        raise ValueError("unexpected incomplete-history sample")
    return pairs


def offset(parts, prior, name):
    x = np.vstack([g.v.l.designs(run, (name,))[name] for run in parts])
    y = np.concatenate([run[:, 0] for run in parts])
    return g.v.b.profiles(prior, x, y)[3]-prior


def forecasts(pairs, prior, name, current):
    if current.shape != (len(pairs), T) or name not in SCALE:
        raise ValueError("unexpected comparison")
    alt = []
    for common, (parts, now) in zip(current, pairs):
        change = offset(parts, prior, name)
        x = g.v.l.designs(now, (name,))[name]
        base, personal = g.v.ts.forecast(
            x, now[:, 0], np.stack((prior, prior+SCALE[name]*change)))
        alt.append(own.overlay(common, personal, base))
    return np.stack(alt)


@dataclass
class Scores:
    log_ratio: np.ndarray
    distance: np.ndarray
    public_loss: np.ndarray
    confidence: np.ndarray


def blocks(public, private, y):
    if (public.ndim != 2 or public.shape[1] != T or not len(public)
            or private.shape != public.shape or y.shape != public.shape
            or not np.isin(y, (-1., 1.)).all()
            or any(not np.all((a > 0) & (a < 1)) for a in (public, private))):
        raise ValueError("expected complete prequential predictions")

    def by_block(a):
        return a.reshape(len(public), B, W)

    obs = np.where(y > 0, public, 1.-public)
    paid = np.where(y > 0, private, 1.-private)
    return Scores(by_block(np.log(paid)-np.log(obs)).sum(2),
                  by_block(np.abs(public-private)).mean(2),
                  by_block(-np.log(obs)).mean(2),
                  by_block(np.abs(public-.5)).mean(2))


def features(data, node, counts=None):
    """One node is the binary representation of a completed access prefix."""
    if not 1 <= node < N:
        raise ValueError("expected a nonterminal prefix starting with a read")
    bits = bin(node)[2:]
    n = len(bits)
    paid = [j for j, b in enumerate(bits) if b == "1"]
    last = paid[-1]
    total = data.log_ratio[:, paid].sum(1)

    def fixed(number):
        return np.full(len(total), number)

    # Weight observed choices, never the number of *future* answers.
    past = data.public_loss[:, :n]
    average = (past.mean(1) if counts is None else
               (past*counts[:, :n]).sum(1)/counts[:, :n].sum(1))
    return np.column_stack((fixed(n), fixed(len(paid)), fixed(node % 2),
                            fixed(n-1-last), total, data.log_ratio[:, last],
                            expit(total), data.distance[:, last],
                            data.public_loss[:, n-1], average,
                            data.confidence[:, n-1]))


def inputs(data, counts=None):
    return np.stack([features(data, j, counts) for j in range(1, N)], axis=1)


def returns(log_ratio):
    """Complete path on paid blocks only, before the fixed gate fee."""
    if log_ratio.ndim != 2 or log_ratio.shape[1] != B or not np.isfinite(log_ratio).all():
        raise ValueError("invalid block evidence")
    return own.mix_gain(log_ratio @ MENU.T, T)-COST


def contrasts(values):
    """Continue versus skip for one block, then read all in either arm."""
    if values.ndim != 2 or values.shape[1] != N or not np.isfinite(values).all():
        raise ValueError("invalid plan scores")
    label = []
    for prefix in range(1, N):
        width = B-prefix.bit_length()-1
        off = ((2*prefix+1) << width)-1-N
        on = off+(1 << width)
        label.append(values[:, on]-values[:, off])
    return np.stack(label, axis=1)


def decisions(info, heads, rule):
    gain, harm = heads.transpose(2, 0, 1)
    if rule == "net":
        return gain > harm
    if rule == "guard":
        return 2*gain >= harm
    if rule == "stop":
        return (info[:, :, 2] == 1) & (info[:, :, 6] >= .2)
    if rule == "gap":
        return (info[:, :, 2] == 0) | (info[:, :, 6] >= .2)
    raise ValueError("unknown decision rule")


def follow(take):
    """Return the realized plan and the five decision column indices."""
    if take.ndim != 2 or take.shape[1] != N-1 or take.dtype != bool:
        raise ValueError("one Boolean per decision prefix required")
    node = np.ones(len(take), int)
    visited = []
    for _ in range(B-1):
        visited.append(node-1)
        node = 2*node+take[np.arange(len(node)), node-1]
    return node-N, np.stack(visited, axis=1)


def matched(path, plan):
    """Offline comparator with the same read count and number of restarts."""
    same = SAME[plan]
    return (path*same).sum(1)/same.sum(1)


def summary(x):
    n = (len(x)+3)//4
    return dict(mean=float(x.mean()), helped=int((x > 1.e-12).sum()),
                hurt=int((x < -1.e-12).sum()), worst=float(x.min()),
                tail=float(np.sort(x)[:n].mean()))


def diagnostics(labels, heads, plan, visited):
    person = np.arange(len(plan))[:, None]
    take = MENU[plan, 1:]
    previous = MENU[plan, :-1]
    realized = labels[person, visited]
    pred = heads[person, visited]
    missed = realized.clip(min=0)
    waste = (-realized).clip(min=0)

    def audit(mask, impact, expected):
        return dict(n=int(mask.sum()), errors=int((mask & (impact > 1.e-12)).sum()),
                    loss=float(impact[mask].sum()), estimated=float(expected[mask].sum()))

    return dict(pause=audit(~take, missed, pred[:, :, 0]),
                stay=audit(take & previous, waste, pred[:, :, 1]),
                resume=audit(take & ~previous, waste, pred[:, :, 1]),
                paused_people=int((~take).any(1).sum()),
                resumed_people=int((take & ~previous).any(1).sum()),
                movable=int((SAME[plan].sum(1) > 1).sum()),
                counts=np.bincount(plan, minlength=N).tolist())


def pause_account(values, plan, visited, heads):
    """Telescope changes from all-on by fixing the realized prefix left to right.

    Only an actual skip changes this sequence of paths. A diagnostic regret
    for reading instead of skipping is *not* another term in this identity.
    """
    person = np.arange(len(plan))[:, None]
    skip = ~MENU[plan, 1:]
    changes = -contrasts(values)[person, visited]
    expected = heads[person, visited, 1]-heads[person, visited, 0]
    actual = np.where(skip, changes, 0.).sum(1)
    check = values[person[:, 0], plan]-values[:, -1]
    if not np.allclose(actual, check, atol=2.e-14, rtol=0.):
        raise ArithmeticError("inconsistent prefix ledger")

    def item(mask):
        def mean(x):
            return float(np.where(mask, x, 0.).sum()/len(plan))

        return dict(n=int(mask.sum()), costly=int((mask & (changes < -1.e-12)).sum()),
                    saved=mean(changes.clip(min=0)), missed=mean((-changes).clip(min=0)),
                    net=mean(changes), predicted=mean(expected))

    start = MENU[plan, :-1]
    return dict(start=item(skip & start), extend=item(skip & ~start),
                total=item(skip), gate_fee=(B-1)*EVAL)


def estimate(train, info):
    """Fit on development labels. Evaluation supplies only visible inputs."""
    x = inputs(train)
    target = contrasts(returns(train.log_ratio))
    return r.value_net(x.reshape(-1, x.shape[-1]), target.reshape(-1, 1), info)[:, :, 0]


def evaluate(train, test):
    z = inputs(test)
    heads = estimate(train, z)
    paths = {k: follow(decisions(z, heads, k)) for k in ("net", "guard", "stop", "gap")}
    plan, visited = paths["net"]
    values = returns(test.log_ratio)
    scores = dict(public=np.zeros(len(z)), all=values[:, -1],
                  fixed=test.log_ratio.sum(1)/T-r.READ, random=matched(values, plan))
    fees = dict(public=0., all=COST[-1], fixed=r.READ, random=COST[plan])
    for k, (index, _) in paths.items():
        fee = (B-1)*EVAL if k in ("net", "guard") else 0.
        scores[k] = values[np.arange(len(z)), index]-fee
        fees[k] = COST[index]+fee
    report = {k: dict(**summary(v), gross=float((v+fees[k]).mean()),
                      fee=float(np.mean(fees[k]))) for k, v in scores.items()}
    accounts = {k: pause_account(values, *paths[k], heads) for k in ("net", "guard")}
    # Post hoc checks. Neither sets the primary rule or unlocks its success flag.
    guard = scores["guard"]-scores["all"]
    samples = np.random.default_rng(819).integers(len(guard), size=(30000, len(guard)))
    extra = dict(guard_over_all=summary(guard),
                 guard_ci=np.quantile(guard[samples].mean(1), [.025, .975]).tolist(),
                 same_fee=summary(scores["net"]-scores["random"]+(B-1)*EVAL))
    return scores, dict(outcomes=report, ledger=accounts, extra=extra, decisions=diagnostics(
        contrasts(values), heads, plan, visited))


def compare(models, repeats=50000):
    main = models["linked"]
    controls = {k: main[k] for k in ("public", "all", "stop", "gap", "random")}
    controls.update({k: models[k]["net"] for k in ("Q", "window", "state_window")})
    controls["all_context"] = models["state_window"]["all"]
    delta = np.column_stack([main["net"]-x for x in controls.values()])
    if repeats <= 0 or len(delta) < 2 or not np.isfinite(delta).all():
        raise ValueError("invalid bootstrap")
    rng = np.random.default_rng(64115)
    boot = np.empty((repeats, len(controls)))
    for start in range(0, repeats, 500):
        chunk = boot[start:start+500]
        idx = rng.integers(len(delta), size=(len(chunk), len(delta)))
        chunk[:] = delta[idx].mean(1)
    bounds = np.quantile(boot, [.025, .975, .05/len(controls)], axis=0)
    result = {}
    for j, k in enumerate(controls):
        low, high, adjusted = bounds[:, j].tolist()
        result[k] = dict(**summary(delta[:, j]), low=low, high=high, lower9=adjusted)
    tail = summary(main["net"])["tail"] >= summary(main["all"])["tail"]
    return dict(over=result, tail_ok=tail, success=tail and bool(np.all(bounds[-1] > 0)))


def evidence(pairs, current, priors, name):
    y = np.stack([a[:, 0] for _, a in pairs])
    return blocks(current, forecasts(pairs, priors[name], name, current), y)


def study(archive, raw):
    train, _, priors = g.action_samples(archive)
    train = [((old,), now) for old, now in train]
    pairs = cohort(raw)
    train_ref = own.common(train, priors["state_window"])
    test_ref = own.common(pairs, priors["state_window"])
    rows = np.array([sum(map(len, parts)) for parts, _ in pairs])
    models, reports = {}, {}
    for name in SCALE:
        dev = evidence(train, train_ref, priors, name)
        test = evidence(pairs, test_ref, priors, name)
        models[name], reports[name] = evaluate(dev, test)
    return dict(n=len(pairs), observations=len(pairs)*T, old_rows=int(rows.sum()),
                old_range=[int(rows.min()), int(rows.max())],
                runs=sum(len(parts) for parts, _ in pairs),
                public_loss=float(test.public_loss.mean()),
                models=reports, **compare(models))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("table", type=Path)
    args = parser.parse_args()
    print(json.dumps(study(args.archive.read_bytes(), args.table.read_bytes()),
                     sort_keys=True, allow_nan=False))
