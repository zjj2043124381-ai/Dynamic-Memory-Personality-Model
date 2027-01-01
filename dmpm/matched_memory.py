"""R49. Offer a coefficient after warm-up, decide *before* observing a label."""
from collections import defaultdict
from math import fsum

from .cross_memory import clip
from .dual_envelope import project
from .guarded_exit import endpoint
from .safe_strength import predict as legacy
from .unordered_strength import coefficient, _total

GATE = ('own', 'projected', 'global', 'step90', 'tuned', 'equal', 'fixed90',
        'q', 'window', 'adaptive', 'item')
ARMS = ('selective', *GATE, 'swap', 'rate')
CONTRASTS = [('own', k) for k in ('swap', 'global', 'rate')] + [('selective', k) for k in GATE]
PRICE = .000025


def priors(counts):
    mean = (1 + sum(x for x, _ in counts.values())) / (2 + sum(n for _, n in counts.values()))
    return {'fallback': mean, 'course': {k: (x+20*mean)/(n+20) for k, (x, n) in counts.items()}}


def lookup(model):
    return defaultdict(lambda: model['fallback'], model['course'])


def warm(history, rate=False):
    prefix = {}
    for targets, context in history:
        if targets:
            raise ValueError('premature target')
        for src, _, y in context:
            x, n = prefix.get(src, (0, 0))
            prefix[src] = x+y, n+1
        if len(prefix) >= 3:
            if rate:
                return .85 - .13*(fsum(x/n for x, n in prefix.values())/len(prefix))**3
            return coefficient(prefix)
    raise ValueError('no eligible prefix')


def frames(history, fit):
    bins, steps = {}, 0
    for targets, context in history:
        if targets:
            shared = .75*(_total(bins, fit)/(steps+6))
            frame = {}
            for k, _ in targets:
                if k in frame:
                    continue
                base = fit[k]
                i = clip(base)
                hits, n = bins.get(k, (0, 0))
                d = shared+.25*((hits-n*base)/(n+6))
                a = i if steps < 50 and abs(d) <= .05+1e-14 else clip(base+d)
                frame[k] = (i, a, steps >= 50 or i < .6, steps)
            yield frame, targets
        for _, k, y in context:
            x, n = bins.get(k, (0, 0))
            bins[k] = x+y, n+1
            steps += 1


def stratum(u, b, steps):
    return 4*int(u > b) + 2*int(steps < 50) + int(abs(u-b) > .005)


def intervene(u, b, steps, table):
    cell = table[stratum(u, b, steps)]
    return project(u, b) if cell['gain'] - cell['harm'] > PRICE else b


def run(history, arm, fit, policy, weight=None, trace=None):
    if arm not in ARMS:
        raise ValueError('unknown arm')
    if arm not in ('own', 'swap', 'rate', 'global', 'projected', 'selective'):
        if trace is None:
            return legacy(history, arm, fit)
        raw = []
        loss = legacy(history, arm, fit, trace=raw)
        trace.extend([[v[0] if isinstance(v, tuple) else v for v in day] for day in raw])
        return loss
    w = policy['constant']
    if arm == 'swap':
        if weight is None:
            raise ValueError('missing donor')
        w = weight
    elif arm != 'global':
        w = warm(history, rate=arm == 'rate')
    total, days = 0., 0
    for frame, targets in frames(history, fit):
        cache = {}
        for k, (i, a, strong, steps) in frame.items():
            p = endpoint(i, a, w, strong)
            if arm in ('selective', 'projected'):
                b = endpoint(i, a, policy['constant'], strong)
                p = project(p, b) if arm == 'projected' else intervene(p, b, steps, policy['cells'])
            cache[k] = p
        if trace is not None:
            trace.append([cache[k] for k, _ in targets])
        total += sum((cache[k]-y)**2 for k, y in targets)/len(targets)
        days += 1
    if not days:
        raise ValueError('no scored days')
    return total/days


def members(group, arm):
    if not 1 <= len(group) <= 3:
        raise ValueError('block size')
    for j, h in enumerate(group):
        if any(t for t, _ in h):
            w = warm(group[(j+1) % len(group)]) if arm == 'swap' else None
            yield h, w
