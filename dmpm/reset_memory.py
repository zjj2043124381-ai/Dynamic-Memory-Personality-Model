"""R54. A stopped correction cannot write into the unmodified forecast history."""
from math import exp, fsum
from statistics import fmean

DOSE, FEE, CAP = .004, .000025, .008
POLICY = ('dynamic', 'reset', 'persist', 'fresh')
ARMS = POLICY + ('base', 'half', 'recent', 'slow', 'decay', 'window', 'logit')


def features(prefix):
    """One-step recent readout, running mean, half-life one, latest two observations."""
    if not prefix or prefix[0] is None or any(x is not None and not 0 <= x <= 1 for x in prefix):
        raise ValueError('bad prefix')
    obs = [v-.5 for v in prefix if v is not None]
    weights = [(2.**(-t), v-.5) for t, v in enumerate(reversed(prefix)) if v is not None]
    return (obs[-1], fmean(obs), fsum(w*x for w, x in weights)/fsum(w for w, _ in weights),
            fmean(obs[-2:]), int(prefix[-1] is None))


def basis(x, kind):
    if kind == 'logit':
        return (1., x[0], x[1], x[2], x[3], x[4], x[0]**3, x[0]*x[4])
    return (1., x[('recent', 'slow', 'decay', 'window').index(kind)])


def probability(model, x, kind):
    z = fsum(a*b for a, b in zip(model[kind], basis(x, kind), strict=True))
    return 1/(1+exp(-max(-12., min(12., z))))


def anchors(model, x):
    r, s = probability(model, x, 'recent'), probability(model, x, 'slow')
    return .65*r+.35*s, .5*(r+s)


def risk(p, a, fee=FEE):
    return max((p-y)**2-(a-y)**2 for y in (0, 1))+fee


def safe(b, h, sign):
    p = b+DOSE*sign
    return sign in (-1, 1) and 0 <= p <= 1 and max(risk(p, b), risk(p, h)) < CAP-1e-14


def cell(b, x):
    # Direction-specific calibration. First wave has zero trend.
    trend = x[0]-x[1]
    return min(4, int(b*5))*3 + (0 if trend < -.06 else 2 if trend > .06 else 1)


def offers(model, b, x):
    """Calibrated gross upside and downside, including shrinkage to zero change."""
    return tuple(gain-loss-FEE for gain, loss in model['heads'][cell(b, x)])


def choice(model, b, h, x):
    if x[-1]:
        return 0
    opts = [(v, s) for s, v in zip((-1, 1), offers(model, b, x), strict=True)
            if v > 0 and safe(b, h, s)]
    return max(opts, default=(0., 0))[1]


def decide(arm, model, prefix, previous=0):
    """Pure prefix interface. The only policy state is a signed eligibility bit."""
    if arm not in ARMS or previous not in (-1, 0, 1):
        raise ValueError('unknown arm or state')
    x = features(prefix)
    if arm not in POLICY+('base', 'half'):
        return probability(model, x, arm), 0
    b, h = anchors(model, x)
    if arm in ('base', 'half'):
        return (b if arm == 'base' else h), 0
    if len(prefix) == 1 or arm == 'fresh':
        sign = choice(model, b, h, x)
    elif not previous or arm == 'reset' or x[-1] or not safe(b, h, previous):
        sign = 0
    elif arm == 'persist':
        sign = previous
    else:
        sign = previous if choice(model, b, h, x) == previous else 0
    return b+DOSE*sign, sign


def stream(row, arm, model):
    state = 0
    forecasts = []
    for t in range(1, len(row)):
        p, state = decide(arm, model, row[:t], state)
        forecasts.append((p, state))
    return forecasts


def needed(arm):
    if arm in POLICY:
        return ('recent', 'slow', 'heads')
    if arm in ('base', 'half'):
        return ('recent', 'slow')
    if arm not in ARMS:
        raise ValueError('unknown arm')
    return (arm,)


def subset(model, arm):
    return {k: model[k] for k in needed(arm)}


def examples(rows):
    for row in rows:
        for t in range(1, len(row)):
            if row[t] is not None:
                yield features(row[:t]), int(row[t] >= .5)


def fit(data, arm='all'):
    import numpy as np
    keys = ('recent', 'slow', 'decay', 'window', 'logit', 'heads') if arm == 'all' else needed(arm)
    pairs = list(examples(data['fit']))
    y = np.array([v for _, v in pairs], dtype=float)
    model = {}
    for k in keys:
        if k == 'heads':
            continue
        X = np.array([basis(x, k) for x, _ in pairs])
        w = np.zeros(X.shape[1])
        reg = np.eye(len(w))
        reg[0, 0] = .001
        for _ in range(12):
            q = 1/(1+np.exp(-np.clip(X@w, -25., 25.)))
            w += np.linalg.solve((X.T*(q*(1-q)))@X + reg, X.T@(y-q)-reg@w)
        model[k] = w.tolist()
    if 'heads' in keys:
        sums = [[[0., 0.] for _ in range(2)] for _ in range(15)]
        ns = [40]*15
        for x, label in examples(data['cal']):
            if x[-1]:
                continue
            b, _ = anchors(model, x)
            j = cell(b, x)
            ns[j] += 1
            for side, sign in enumerate((-1, 1)):
                gain = (b-label)**2-(b+DOSE*sign-label)**2
                sums[j][side][int(gain < 0)] += abs(gain)
        model['heads'] = [[[a/n, b/n] for a, b in pair]
                          for pair, n in zip(sums, ns, strict=True)]
    return model


def losses(rows, model, arm):
    """One Brier average per observed person. Fees accounted separately."""
    scores = []
    for _, row in rows:
        pred = stream(row, arm, model)
        ls = [(p-(v >= .5))**2 for (p, _), v in zip(pred, row[1:], strict=True) if v is not None]
        if ls:
            scores.append(fmean(ls))
    return scores
