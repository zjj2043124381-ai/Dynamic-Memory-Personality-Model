"""R41b. Fit utility moments on separate historical accounts, never on test rows."""
from math import isfinite
from .early_value import clip, GATE, WARM

ACTIONS = ("cells", "pooled", "cue", "three_quarters")
ARMS = (*ACTIONS, "safe", "dense", *GATE)
REQUIRED = (*GATE, "pooled", "cue")


def frames(history):
    pos, total, pos0, total0 = 1, 2, 1, 2
    f = last = .5
    for t, batch in enumerate(history):
        if t >= WARM:
            s = pos/total
            r = f-s
            p = clip(.055+.91*s+.68*r)
            center = .0522+.9239*s+(.3963+.4782*abs(r)+.001512*t)*r+.0889*(last-f)
            d0 = clip(center+.2038*(pos0/total0-s))-p
            d1 = clip(center-.0146+.2038*((pos-pos0+1)/(total-total0+2)-s))-p
            cell = 4*(t >= 30)+2*(abs(r) >= .15)+int(abs(last-f) >= .50)
            yield cell, p, d0, d1, batch
        a, b, c, e = batch
        pos += a+c
        total += b+e
        pos0 += a
        total0 += b
        last = (a+c)/(b+e)
        f += .13*(last-f)


def moments(p, d0, d1, batch):
    a, b, c, e = batch
    return ((d0*(a-b*p)+d1*(c-e*p))/(b+e), (b*d0*d0+e*d1*d1)/(b+e))


def train(histories):
    total = 0
    sums = [[0., 0., 0.] for _ in range(9)]
    for h in histories:
        if len(h) <= WARM:
            raise ValueError("no suffix")
        total += 1
        w = 1/(len(h)-WARM)
        for cell, p, d0, d1, batch in frames(h):
            a, b = moments(p, d0, d1, batch)
            for i in (cell, 8):
                sums[i][0] += w*a
                sums[i][1] += w*b
                sums[i][2] += w
    if not total or abs(sums[-1][2]-total) > total*1.e-10:
        raise ValueError("fit support")
    out = []
    for a, b, mass in sums:
        weight = min(1., max(0., (a+.005)/(b+.01)))
        out.append([weight, (2*weight*a-weight**2*b)/mass if mass else None, mass])
    return out


def predict(history, policy, weights=(), trace=None):
    if policy not in ACTIONS or len(history) <= WARM:
        raise ValueError("invalid rollout")
    cells = policy == "cells"
    if cells or policy == "pooled":
        if len(weights) != 9 or not all(isfinite(z[0]) and 0 <= z[0] <= 1 for z in weights):
            raise ValueError("bad weights")
    fixed = weights[8][0] if policy == "pooled" else (.75 if policy == "three_quarters" else 1.)
    loss = 0.
    for cell, p, d0, d1, batch in frames(history):
        w = weights[cell][0] if cells else fixed
        x, y = p+w*d0, p+w*d1
        a, b, c, e = batch
        loss += (b*x*x+a*(1-2*x)+e*y*y+c*(1-2*y))/(b+e)
        if trace is not None:
            u, v = moments(p, d0, d1, batch)
            trace.append((cell, p, x, y, 2*w*u-w*w*v))
    return loss/(len(history)-WARM)


def fused(history, policy, weights):
    """Post hoc deployment experiment. Fuse cell inference and scoring."""
    if policy not in ACTIONS or len(history) <= WARM:
        raise ValueError("invalid action")
    if policy in ("cells", "pooled") and (len(weights) != 9 or
            not all(isfinite(z[0]) and 0 <= z[0] <= 1 for z in weights)):
        raise ValueError("bad fit")
    pos, total, pos0, total0 = 1, 2, 1, 2
    f = last = .5
    loss = 0.
    adjust = policy == "cells"
    w = weights[8][0] if policy == "pooled" else (.75 if policy == "three_quarters" else 1.)
    for t, (a, b, c, e) in enumerate(history):
        if t >= WARM:
            s = pos/total
            r = f-s
            m = .0522+.9239*s+(.3963+.4782*abs(r)+.001512*t)*r+.0889*(last-f)
            x = m+.2038*(pos0/total0-s)
            y = m-.0146+.2038*((pos-pos0+1)/(total-total0+2)-s)
            x = .01 if x < .01 else .99 if x > .99 else x
            y = .01 if y < .01 else .99 if y > .99 else y
            if adjust:
                w = weights[4*(t >= 30)+2*(abs(r) >= .15)+int(abs(last-f) >= .50)][0]
            p = .055+.91*s+.68*r
            p = .01 if p < .01 else .99 if p > .99 else p
            x, y = p+w*(x-p), p+w*(y-p)
            loss += (b*x*x+a*(1-2*x)+e*y*y+c*(1-2*y))/(b+e)
        pos += a+c
        total += b+e
        pos0 += a
        total0 += b
        last = (a+c)/(b+e)
        f += .13*(last-f)
    return loss/(len(history)-WARM)
