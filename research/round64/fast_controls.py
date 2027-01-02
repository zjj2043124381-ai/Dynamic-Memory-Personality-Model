"""R64 transfer_memory controls for the R63 immediate and frozen clocks.

Compilation validates the same item universe for all heads. No state is shared
across people or arms. A sequential event's label is read on resumption, never
before yielding its own forecast. Arbitrarily delayed feedback needs a new
protocol and cannot be represented by pretending it arrived immediately.
"""
from __future__ import annotations

from math import exp, fsum, log1p
from typing import NamedTuple

from .compact import _finite

HEADS = ("base", "logit", "window", "ema")
WIDTH = dict(zip(HEADS, (9, 14, 2, 2)))
ARMS = ("logit", "window", "ema", "equal", "dynamic_q")


class Compiled(NamedTuple):
    arm: str
    frozen: bool
    size: int
    buckets: tuple
    means: tuple
    heads: tuple


def compile_model(items, model, arm):
    """Accept either the full model or ref.subset(model, arm)."""
    if arm not in ARMS:
        raise ValueError("unknown control")
    names = (HEADS if arm == "dynamic_q" else
             ("logit", "window") if arm == "equal" else (arm,))
    try:
        frozen, means = model["frozen"], model["mean"]
        if type(frozen) is not bool or (arm == "dynamic_q" and frozen):
            raise ValueError("invalid control clock")
        dense, buckets = {}, []
        for row, p in zip(items, means, strict=True):
            if (len(row) != 4 or any(type(v) is not int or v < 0 for v in row)
                    or not _finite(p) or not 0 <= p <= 1):
                raise ValueError("invalid metadata")
            if "logit" in names:
                buckets.append(tuple(dense.setdefault(tag, len(dense))
                                     for tag in enumerate(row)))
        n = len(means)
        if n == 0:
            raise ValueError("empty catalog")
        heads = []
        for name in names:
            bias, beta = model[name]
            if (len(bias) != n or len(beta) != WIDTH[name]
                    or not all(map(_finite, bias)) or not all(map(_finite, beta))):
                raise ValueError("bad coefficients")
            heads.append((tuple(bias), tuple(beta)))
        return Compiled(arm, frozen, n, tuple(buckets),
                        tuple(means) if arm == "dynamic_q" else (), tuple(heads))
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("invalid control model") from exc


def _check_item(item, size):
    if type(item) is not int or not 0 <= item < size:
        raise ValueError("item outside catalog")


def _check_label(y):
    if type(y) not in (int, float) or y not in (0, 1):
        raise ValueError("binary response required")


def _link(logit):
    return min(.99, max(.01, 1/(1+exp(-min(25., max(-25., logit))))))


def _two(head, j, a, b):
    bias, (w0, w1) = head
    return _link(bias[j] + fsum((a*w0, b*w1)))


def _short(row, compiled):
    window = compiled.arm == "window"
    n = 0
    previous = last = .5
    head = compiled.heads[0]
    for j, y in row[3]:
        _check_item(j, compiled.size)
        _check_label(y)
        if window:
            previous, last = last, y
        else:
            last += .28*(y-last)
        n += 1
    for event in row[4]:
        j = event[0]
        _check_item(j, compiled.size)
        if window:
            yield _two(head, j, (previous+last)*.5-.5, float(n < 2))
        else:
            yield _two(head, j, last-.5, float(n == 0))
        if not compiled.frozen:
            y = event[1]
            _check_label(y)
            if window:
                previous, last = last, y
            else:
                last += .28*(y-last)
            n += 1


def _add(stats, topic_last, keys, y, deviation):
    for key in keys:
        cell = stats.get(key)
        if cell is None:
            stats[key] = [1, y] if deviation is None else [1, y, 0.+deviation]
        else:
            cell[0] += 1
            cell[1] += y
            if deviation is not None:
                cell[2] += deviation
    topic_last[keys[2]] = y


def _joint(row, compiled):
    # Only dynamic Q carries difficulty residuals and action rewards. Equal
    # reuses logit's two already-available most recent responses.
    arm, frozen, size, buckets, means, heads = compiled
    dynamic = arm == "dynamic_q"
    if dynamic:
        (base_bias, b), (log_bias, w), window, ema_head = heads
        rewards = [0.]*4
    else:
        log_bias, w = heads[0]
        if arm == "equal":
            window = heads[1]
    stats, last_topic = {}, {}
    prev = last = ema = .5
    n0 = hits0 = n1 = hits1 = 0
    old = recent = 0.
    for j, y in row[3]:
        _check_item(j, size)
        _check_label(y)
        n0 += 1
        hits0 += y
        prev, last = last, y
        ema += .28*(y-ema)
        delta = y-means[j] if dynamic else None
        if dynamic:
            old += delta
        _add(stats, last_topic, buckets[j], y, delta)
    prior = ((hits0+2)/(n0+4)-.5)*w[1]
    cold = float(n0 == 0)
    empty = (0, 0, 0.)
    for event in row[4]:
        j = event[0]
        _check_item(j, size)
        a, d, z, t = buckets[j]
        u, v = stats.get(a, empty), stats.get(d, empty)
        topic, skill = stats.get(z, empty), stats.get(t, empty)
        n = n0+n1
        pair = (last+prev)*.5-.5
        # Keep the original operation ordering, including the intercept
        # outside fsum. No reassociation of coefficient products.
        logit = _link(log_bias[j] + fsum((
            ((hits0+hits1+2)/(n+4)-.5)*w[0], prior,
            ((hits1+2)/(n1+4)-.5)*w[2], ((u[1]+2)/(u[0]+4)-.5)*w[3],
            ((v[1]+2)/(v[0]+4)-.5)*w[4], ((topic[1]+1)/(topic[0]+2)-.5)*w[5],
            ((skill[1]+2)/(skill[0]+4)-.5)*w[6], (last_topic.get(z, .5)-.5)*w[7],
            log1p(topic[0])*w[8], log1p(n)*w[9], (last-.5)*w[10],
            (ema-.5)*w[11], pair*w[12], cold*w[13])))
        if arm == "logit":
            yield logit
        elif arm == "equal":
            yield (_two(window, j, pair, float(n < 2))+logit)/2
        else:
            g = (old+recent)/(n+4)
            base = _link(base_bias[j] + fsum((
                old/(n0+5)*b[0], recent/(n1+4)*b[1],
                u[2]/(u[0]+4)*b[2], v[2]/(v[0]+4)*b[3],
                topic[2]/(topic[0]+4)*b[4], skill[2]/(skill[0]+6)*b[5],
                g*(means[j]-.5)*b[6], g*abs(g)*b[7], cold*b[8])))
            ps = (base, logit, _two(window, j, pair, float(n < 2)),
                  _two(ema_head, j, ema-.5, float(n == 0)))
            weights = tuple(exp(12*r) for r in rewards)
            yield fsum(p*wgt for p, wgt in zip(ps, weights, strict=True))/fsum(weights)
        if frozen:
            continue
        y = event[1]
        _check_label(y)
        delta = None
        if dynamic:
            for k, p in enumerate(ps):
                rewards[k] += .25*(-(p-y)**2-rewards[k])
            delta = y-means[j]
            recent += delta
        n1 += 1
        hits1 += y
        prev, last = last, y
        ema += .28*(y-ema)
        _add(stats, last_topic, buckets[j], y, delta)


def forecasts(row, compiled):
    """One-pass ordered forecast iterator, never sorting or imputing events."""
    if compiled.arm in ("window", "ema"):
        return _short(row, compiled)
    return _joint(row, compiled)
