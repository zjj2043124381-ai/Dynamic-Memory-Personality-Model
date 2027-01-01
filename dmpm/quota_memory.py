"""R51. Fixed seats, fixed step and one common controller for the sign."""
from math import exp, fsum, log1p

from .dose_policy import optimum

STEP = .005
PRICE = .000025
LARGE = .008
EPS = 1e-14
EXPERTS = ('long', 'short', 'decay', 'compact', 'rich')
QUOTA = ('joint', 'random', 'prob', 'severity', 'gain', 'net', 'wide')
CONTROLS = ('global', 'equal', 'fixed90', *EXPERTS, 'prior')
ARMS = (*QUOTA, *CONTROLS, 'all', 'optional')


def features(row, kind):
    counts, distinct, targets, first, last = row
    if len(counts) != 12 or len(distinct) != 12 or not 0 <= first < 86400 or not first <= last < 172800:
        raise ValueError('bad activity prefix')
    if kind in ('long', 'short'):
        start = 0 if kind == 'long' else 6
        return [1., log1p(sum(counts[start:])), log1p(sum(distinct[start:])),
                sum(v > 0 for v in counts[start:])]
    if kind == 'decay':
        weights = [2**((i-11)/3) for i in range(12)]
        return [1., *(log1p(fsum(x*y for x, y in zip(seq, weights)))
                      for seq in (counts, distinct)), sum(w for v,w in zip(counts, weights) if v)]
    if kind not in ('compact', 'rich'):
        raise ValueError('unknown features')
    before, after = sum(counts[:6]), sum(counts[6:])
    span = (last-first)/86400
    common = [1., log1p(before), log1p(after), log1p(targets), first/86400,
              span, float(after > 0), span*log1p(targets), targets/(before+after)]
    if kind == 'compact':
        return common
    return common + [log1p(v) for v in counts+distinct] + [float(v > 0) for v in counts]


def logistic(rows, kind):
    import numpy as np
    x = np.asarray([features(r, kind) for r, _ in rows], dtype=float)
    y = np.asarray([v for _, v in rows], dtype=float)
    if set(y) != {0., 1.}:
        raise ValueError('require two classes')
    w = np.zeros(x.shape[1])
    ridge = 4*np.eye(len(w))
    ridge[0, 0] = 0
    for _ in range(30):
        p = 1/(1+np.exp(-np.clip(x@w, -35., 35.)))
        h = (x.T*(p*(1-p)))@x + ridge
        update = np.linalg.solve(h, x.T@(p-y) + ridge@w)
        w -= update
        if max(abs(update)) < 1e-10:
            return w.tolist()
    raise ValueError('nonconvergence')


def prob(x, model, kind):
    z = fsum(a*b for a,b in zip(features(x, kind), model[kind], strict=True))
    return min(.98, max(.02, 1/(1+exp(-max(-35., min(35., z))))))


def needs(arm):
    if arm == 'fit_all':
        return (*EXPERTS, 'weight', 'prior')
    if arm in (*EXPERTS, 'prior'):
        return (arm,)
    if arm in ('equal', 'fixed90'):
        return ('long', 'short')
    if arm not in ARMS:
        raise ValueError('unknown method')
    return ('long', 'short', 'weight') + (() if arm == 'global' else
            ('compact', 'rich') if arm == 'wide' else ('compact',))


def subset(model, arm):
    return {k: model[k] for k in needs(arm)}


def fit(groups, arm='fit_all'):
    train, cal = [], []
    for name, rows in groups:
        if name not in ('fit', 'cal'):
            raise ValueError('no holdout rows in fit')
        (train if name == 'fit' else cal).extend(rows)
    wanted = needs(arm)
    out = {a: logistic(train, a) for a in EXPERTS if a in wanted}
    if 'prior' in wanted:
        out['prior'] = (1+sum(v for _,v in train))/(2+len(train))
    if 'weight' in wanted:
        if not cal:
            raise ValueError('missing calibration')
        out['weight'] = optimum([(prob(x,out,'long'), prob(x,out,'short'), y) for x,y in cal])
    return out


def value(b, h, eta):
    """G, q, H, expected harm and its severe component for the binary outcome."""
    if not (.02-1e-14 <= b <= .98+1e-14 and abs(h) == STEP and 0 <= eta <= 1):
        raise ValueError('invalid proposal')
    q = 1-eta if h > 0 else eta
    severity = STEP*(2*(b if h > 0 else 1-b)+STEP)
    gain = (1-q)*STEP*(2*(1-b if h > 0 else b)-STEP)
    harm = q*severity
    return gain, q, severity, harm, harm if severity >= LARGE-EPS else 0.


def rank(v, arm):
    g, q, severity, harm, severe = v
    if arm == 'prob':
        return -q
    if arm == 'severity':
        return -severity
    if arm == 'gain':
        return g
    if arm == 'net':
        return g-harm
    if arm in ('joint', 'wide', 'optional'):
        return g-harm-.25*severe
    raise ValueError('unknown ranking')


def forecast(xs, model, arm, trace=None):
    """One contemporaneous challenge set in a precommitted random order."""
    if not xs or arm not in ARMS:
        raise ValueError('empty group or unknown method')
    if arm == 'prior':
        return [model['prior']]*len(xs)
    if arm in EXPERTS:
        return [prob(x,model,arm) for x in xs]
    w = .5 if arm == 'equal' else .9 if arm == 'fixed90' else model['weight']
    base = [(1-w)*prob(x,model,'long') + w*prob(x,model,'short') for x in xs]
    if arm in ('global','equal','fixed90'):
        return base
    priority, offers = [], []
    for i, (x,b) in enumerate(zip(xs,base)):
        eta = prob(x, model, 'compact')
        h = STEP if eta >= b else -STEP
        offers.append(b+h)
        if arm not in ('random','all'):
            v = value(b, h, prob(x,model,'rich') if arm == 'wide' else eta)
            priority.append(rank(v,arm))
            if trace is not None:
                trace.append(v)
    if arm == 'all':
        return offers
    k = len(xs)//4
    indices = range(k) if arm == 'random' else sorted(
        range(len(xs)), key=priority.__getitem__, reverse=True)[:k]
    out = base.copy()
    for i in indices:
        if arm != 'optional' or priority[i] > PRICE:
            out[i] = offers[i]
    return out
