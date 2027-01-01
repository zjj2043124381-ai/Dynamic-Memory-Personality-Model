"""Paired direction and dose experiments. No prediction function receives outcomes."""
from math import exp, fsum

from .cross_memory import clip
from .direction_limit import radius, risk

MODULES = ('AAA', 'BBB', 'DDD', 'EEE', 'FFF', 'GGG')
SINGLES = ('long', 'short', 'recency', 'rich')
GATE = ('global', 'equal', 'fixed90', 'long', 'short', 'recency', 'rich', 'prior',
        'all', 'reverse', 'flipped')
ARMS = ('selective', *GATE)
PROBES = ('low', 'low_rev', 'high', 'high_rev')
PRICE = .000025


def features(x, kind):
    m, horizon, submitted, week = x
    if len(week) != 14 or m not in MODULES:
        raise ValueError('invalid history')
    common = [1., *[float(m == k) for k in MODULES], submitted, (horizon-25)/14]
    if kind == 'long':
        return common + [sum(week)/98]
    if kind == 'short':
        return common + [sum(week[-2:])/14]
    if kind == 'recency':
        avg = week[0]/7
        for value in week[1:]:
            avg += .4*(value/7-avg)
        return common + [avg]
    if kind == 'rich':
        return common + [v/7 for v in week] + [sum(week)/98, sum(week[-2:])/14,
                float(sum(week[-2:]) == 0), float(min(week[-4:]) > 0),
                sum(v > 0 for v in week)/14, submitted*sum(week[-4:])/28]
    raise ValueError('unknown expert')


def logistic(rows, kind):
    import numpy as np
    x = np.asarray([features(v, kind) for v, _ in rows], dtype=float)
    y = np.asarray([label for _, label in rows], dtype=float)
    if set(y) != {0., 1.}:
        raise ValueError('both labels required')
    w = np.zeros(x.shape[1])
    reg = np.eye(x.shape[1])*4.
    reg[0, 0] = 0.
    for _ in range(25):
        p = 1/(1+np.exp(-np.clip(x@w, -35., 35.)))
        h = (x.T*(p*(1-p)))@x+reg
        step = np.linalg.solve(h, x.T@(p-y)+reg@w)
        w -= step
        if max(abs(step)) < 1e-10:
            return w.tolist()
    raise ValueError('fit did not converge')


def expert(x, model, kind):
    z = fsum(a*b for a, b in zip(features(x, kind), model[kind], strict=True))
    return clip(1/(1+exp(-max(-35., min(35., z)))))


def optimum(rows):
    """Exact minimum for a convex forecast blend, tie toward zero."""
    denominator = fsum((s-l)**2 for l, s, _ in rows)
    if not denominator:
        return 0.
    return min(1., max(0., fsum((s-l)*(y-l) for l, s, y in rows)/denominator))


def needed(arm):
    if arm not in (*ARMS, *PROBES, 'joint'):
        raise ValueError('unknown arm')
    if arm == 'joint':
        return (*SINGLES, 'prior', 'weight')
    if arm in (*SINGLES, 'prior'):
        return (arm,)
    if arm in ('equal', 'fixed90'):
        return ('long', 'short')
    if arm == 'global':
        return ('long', 'short', 'weight')
    if arm in PROBES:
        return ('long', 'short', 'rich')
    return ('long', 'short', 'rich', 'weight')


def fit(blocks, endpoint=1, arm='joint'):
    if endpoint not in (1, 2):
        raise ValueError('bad outcome')
    parts = {'fit': [], 'cal': []}
    required = needed(arm)
    for split, group in blocks:
        if split not in parts:
            raise ValueError('sealed sample')
        if split == 'fit' or 'weight' in required:
            parts[split].extend((r[0], r[endpoint]) for r in group if r[endpoint] is not None)
    train = parts['fit']
    model = {k: logistic(train, k) for k in SINGLES if k in required}
    if 'prior' in required:
        counts = {m: [1, 2] for m in MODULES}
        for x, y in train:
            counts[x[0]][0] += y
            counts[x[0]][1] += 1
        model['prior'] = {m: clip(c/n) for m, (c, n) in counts.items()}
    if 'weight' in required:
        cal = [(expert(x, model, 'long'), expert(x, model, 'short'), y) for x, y in parts['cal']]
        if not cal:
            raise ValueError('no calibration set')
        model['weight'] = optimum(cal)
    return model


def orient(base, gap, eta, amplitude):
    """Return changes to predictions and the common absolute weight change."""
    if len(base) == 1 or min(map(abs, gap)) < 1e-14:
        return [0.]*len(base), 0.
    width = min(amplitude, *(radius(b, 1.)/abs(g) for b, g in zip(base, gap, strict=True)))
    sign = 1 if (eta[0]-base[0])*gap[0] >= (eta[1]-base[1])*gap[1] else -1
    return [sign*width*gap[0], -sign*width*gap[1]], width


def proposal(base, gap, eta):
    if len(base) == 1:
        return [0.]
    r = min(.01, *(radius(b, .25*abs(g)) for b, g in zip(base, gap, strict=True)))
    if eta[0]-base[0] < eta[1]-base[1]:
        r = -r
    return [r, -r]


def activate(base, change, eta):
    """Charge a quarter extra on the large adverse part. No label access."""
    ledger = [risk(b, d, p) for b, d, p in zip(base, change, eta, strict=True)]
    return (max(v['large_prob'] for v in ledger) <= .12 and
            fsum(v['gain']-v['harm']-.25*v['large_harm'] for v in ledger) > len(base)*PRICE)


def forecast(xs, model, arm, audit=None):
    if len(xs) not in (1, 2):
        raise ValueError('paired or singleton block required')
    if arm == 'prior':
        return [model['prior'][x[0]] for x in xs]
    if arm in SINGLES:
        return [expert(x, model, arm) for x in xs]
    if arm not in ARMS+PROBES:
        raise ValueError('unknown forecast')
    weight = .5 if arm in (*PROBES, 'equal') else .90 if arm == 'fixed90' else model['weight']
    l = [expert(x, model, 'long') for x in xs]
    gap = [expert(x, model, 'short')-p for x, p in zip(xs, l)]
    base = [clip(p+weight*g) for p, g in zip(l, gap)]
    if arm in ('global', 'equal', 'fixed90'):
        return base
    eta = [expert(x, model, 'rich') for x in xs]
    if arm in PROBES:
        change, width = orient(base, gap, eta, .10 if arm.startswith('low') else .25)
        if audit is not None:
            audit.append(width)
        sign = -1 if arm.endswith('_rev') else 1
    else:
        change = proposal(base, gap, eta)
        if arm in ('selective', 'flipped') and not activate(base, change, eta):
            return base
        sign = -1 if arm in ('reverse', 'flipped') else 1
    return [b+sign*d for b, d in zip(base, change, strict=True)]
