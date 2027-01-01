"""Secondary R55 implementation of the immediate-feedback virtual arm only.

Serve the same uncompressed model. Keep the two shadow traces separate: their
sum is known algebraically but recovering one by subtraction can flip a sign
near zero. The comparison measures computation, not a new forecast policy.
"""
from math import exp, log1p
from statistics import fmean

from dmpm import virtual_memory as ref

ARMS = ('compact',)+ref.ARMS


def _original(arm):
    if arm not in ARMS:
        raise ValueError('unknown R55 compact comparison')
    return 'virtual' if arm == 'compact' else arm


def fit(data, arm='compact'):
    return ref.fit(data, _original(arm))


def subset(model, arm):
    return ref.subset(model, _original(arm))


def _prepare(model):
    # All cells use the same two nonzero doses. Cache only admissible priors,
    # never previous outcomes or decisions. Preserve both entries in a tie.
    def positive(pair):
        return tuple((j, v) for j, (gain, prob, harm) in enumerate(pair)
                     if (v := gain-prob*harm) > 0)

    if any(len(model[k]) != 17 for k in ('short', 'long', 'joint')):
        raise ValueError('unexpected SLP coefficient count')
    table = model['table']
    allowed = [positive(table.get(str(i), table['all'])) for i in range(40)]
    return model['short'], model['long'], model['joint'], allowed


def _prob(w, n, gap, day, same, mean, count, sub, fast, slow):
    # Same ordered sum as ref.logistic. Omit the zero history flag and zero
    # one-hot entries. Subject 7 is the all-zero (mixed) category.
    z = sum((w[0], n*w[1], gap*w[2], w[3] if day else 0.,
             w[4] if same else 0., mean*w[5], count*w[6],
             w[8+sub] if sub < 7 else 0., fast*w[15], slow*w[16]))
    z = 20. if z > 20. else -20. if z < -20. else z
    return 1/(1+exp(-z))


def _stream(events, prepared, trace):
    short, long, joint, priors = prepared
    center = None
    fast = slow = 1/3
    totals, counts = [1]*8, [3]*8
    down_f = down_s = up_f = up_s = 0.
    step, fee = ref.STEP, ref.FEE
    for i in range(1, len(events)):
        # In the immediate protocol exactly one previous observation matures.
        last, topic, y = events[i-1]
        if i > 1:
            residual = 2*(y-center)
            down, up = -step*(residual+step)-fee, step*(residual-step)-fee
            down_f += .55*(down-down_f)
            down_s += .09*(down-down_s)
            up_f += .55*(up-up_f)
            up_s += .09*(up-up_s)
        totals[topic] += y
        counts[topic] += 1
        fast += .55*(y-fast)
        slow += .09*(y-slow)

        t, sub, target = events[i]
        gap = t-last
        same = sub == topic
        x = (log1p(i)/4, log1p(gap)/10, gap >= 1440, same,
             totals[sub]/counts[sub], log1p(counts[sub]-3)/4, sub, fast, slow)
        fixed = (_prob(short, *x)+_prob(long, *x))/2
        logistic = _prob(joint, *x)
        lo, hi = (fixed, logistic) if fixed <= logistic else (logistic, fixed)
        center = (lo*lo+hi*(2-hi))*.5
        sign = 0
        if i > 1:
            cell = 8*min(4, int(5*center))+4*same+2*(i >= 9)+(fast > slow)
            best = 0.
            for j, prior in priors[cell]:
                value = .35*up_f+.65*up_s if j else .35*down_f+.65*down_s
                if value > 0 and prior+value >= best:
                    direction = ref.SIGNS[j]
                    if ref.safe(center+direction*step, lo, hi):
                        best, sign = prior+value, direction
        forecast = center+sign*step
        yield (forecast, sign) if trace else (forecast-target)**2


def decisions(events, model):
    """One (probability, signed movement) after each prefix. No delay mode."""
    return _stream(events, _prepare(model), True)


def losses(rows, model, arm):
    if arm != 'compact':
        return ref.losses(rows, model, _original(arm))
    prepared = _prepare(model)
    return [fmean(_stream(events, prepared, False)) for _, events in rows]


def measure(test, output):
    from research.round50 import cost
    from .cost import HERE, REG
    cost.measure(test, output, arms=ARMS, module='research.round55.compact',
                 parameters=subset, params_file=HERE/'lock.json', lock_id=REG)


def verify(bill, scores, meta, lock):
    from research.round50 import cost
    from .cost import REG
    return cost._verify(bill, scores, meta, lock, arms=ARMS, parameters=subset, lock_id=REG)


if __name__ == '__main__':
    import sys
    from research.round54.cost import worker
    if len(sys.argv) == 3:
        measure(*sys.argv[1:])
    else:
        worker(*sys.argv[1:], engine=sys.modules[__name__])
