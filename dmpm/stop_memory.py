"""R54 exploratory streaming implementation and matured-feedback exit controls.

A readout stop retains the observation stream. Only the purge control discards
the older part of the running mean. No prediction updates from a future label.
"""
from math import exp, fsum
from statistics import fmean

from . import reset_memory as ref

HEADS = ('dual', 'fast', 'trace', 'sign')
CONTROL = ('agree', 'contrary', 'purge')
COMMON = ('dynamic', 'reset', 'persist', 'base', 'half', 'logit', 'decay', 'window')
ARMS = HEADS + CONTROL + COMMON
COST = ref.DOSE**2 + ref.FEE


def index(arm, direction, latest, smooth):
    """Two bits of matured signed evidence, nested within the original direction."""
    if direction not in (-1, 1):
        raise ValueError('missing direction')
    fast, slow = int(direction*latest > COST), int(direction*smooth > COST)
    side = int(direction == 1)
    return {'sign': side, 'fast': 2*side+fast, 'trace': 2*side+slow,
            'dual': 4*side+2*fast+slow}[arm]


def fit(data, arm='all'):
    if arm not in ARMS+('all',):
        raise ValueError('invalid policy')
    original = 'dynamic' if arm in HEADS+CONTROL else arm
    model = ref.fit(data, original)
    selected = HEADS if arm == 'all' else (arm,) if arm in HEADS else ()
    if not selected:
        return model
    # Same calibration sample as the original heads. This is not cross-fitting.
    totals = {k: [[0., 0., 0] for _ in range({'sign': 2, 'fast': 4, 'trace': 4, 'dual': 8}[k])]
              for k in selected}
    for row in data['cal']:
        old = 0
        smooth = mass = previous = 0.
        for t in range(1, len(row)):
            b = ref.decide('base', model, row[:t])[0]
            _, old = ref.decide('dynamic', model, row[:t], old)
            if not old:
                break
            if t > 1:
                latest = 2*ref.DOSE*(int(row[t-1] >= .5)-previous)
                smooth, mass = .5*smooth+latest, .5*mass+1.
                gross = (0. if row[t] is None else
                         2*ref.DOSE*old*(int(row[t] >= .5)-b)-ref.DOSE**2)
                for k in selected:
                    cell = totals[k][index(k, old, latest, smooth/mass)]
                    cell[int(gross < 0)] += abs(gross)
                    cell[2] += 1
            previous = b
    for key, cells in totals.items():
        model[key] = [[g/(40+n), loss/(40+n), n] for g, loss, n in cells]
    return model


def subset(model, arm):
    if arm not in ARMS:
        raise ValueError('invalid policy')
    keys = ref.needed('dynamic' if arm in HEADS+CONTROL else arm)
    return {k: model[k] for k in keys+((arm,) if arm in HEADS else ())}


def sigmoid(z):
    return 1./(1.+exp(-max(-12., min(12., z))))


def sign_value(model, b, trend):
    i = min(4, int(b*5))*3 + (0 if trend < -.06 else 2 if trend > .06 else 1)
    down, up = model['heads'][i]
    # The two signed offers cannot both be positive on the locked development fit.
    a, c = down[0]-down[1]-ref.FEE, up[0]-up[1]-ref.FEE
    if min(a, c) > 0:
        raise ValueError('ambiguous signed offers')
    return 1 if c > 0 else -1 if a > 0 else 0


def allowed(b, h, s):
    p = b + s*ref.DOSE
    low, high = (b, h) if b < h else (h, b)
    return bool(s and 0 <= p <= 1 and
                max(p*p-low*low, (1-p)**2-(1-high)**2)+ref.FEE < ref.CAP-1e-14)


def stream(row, arm, model):
    """Fixed-size sequential state. The final target is never a model input."""
    if arm not in ARMS or len(row) < 2 or row[0] is None:
        raise ValueError('invalid stream')
    old = count = 0
    total = decay = mass = smooth = evidence = previous = last = prior = 0.
    out = []
    for t in range(len(row)-1):
        x = row[t]
        gap = x is None
        if not gap:
            if not 0 <= x <= 1:
                raise ValueError('rank')
            prior, last = last, x-.5
            total += last
            count += 1
        if arm in ('logit', 'decay', 'window'):
            if arm != 'window':
                decay = .5*decay+(0. if gap else last)
                mass = .5*mass+int(not gap)
            if arm == 'decay':
                z = model[arm][0]+model[arm][1]*decay/mass
            else:
                pair = (last+prior)/2 if count > 1 else last
                if arm == 'window':
                    z = model[arm][0]+model[arm][1]*pair
                else:
                    z = ref.probability(model, (last, total/count, decay/mass, pair, int(gap)), arm)
                    out.append((z, 0))
                    continue
            out.append((sigmoid(z), 0))
            continue
        slow = total/count
        r = sigmoid(model['recent'][0]+model['recent'][1]*last)
        u = sigmoid(model['slow'][0]+model['slow'][1]*slow)
        b, h = .65*r+.35*u, .5*(r+u)
        if arm in ('base', 'half'):
            out.append((b if arm == 'base' else h, 0))
            continue
        if not t:
            s = sign_value(model, b, last-slow)
            old = s if allowed(b, h, s) else 0
        elif old:
            if gap or arm == 'reset' or not allowed(b, h, old):
                old = 0
            elif arm != 'persist':
                if sign_value(model, b, last-slow) != old:
                    old = 0
                    if arm == 'purge':
                        # Only after a valuation stop, with no change to this forecast.
                        total, count = last, 1
                elif arm in HEADS+('agree', 'contrary'):
                    latest = 2*ref.DOSE*(int(x >= .5)-previous)
                    smooth, evidence = .5*smooth+latest, .5*evidence+1.
                    if arm in HEADS:
                        key = index(arm, old, latest, smooth/evidence)
                        g, loss, _ = model[arm][key]
                        keep = g-loss > ref.FEE
                    else:
                        keep = (old*latest > COST) == (arm == 'agree')
                    if not keep:
                        old = 0
        out.append((b+old*ref.DOSE, old))
        previous = b
    return out


def losses(rows, model, arm):
    values = []
    for _, row in rows:
        preds = stream(row, arm, model)
        obs = [(p-(v >= .5))**2 for (p, _), v in zip(preds, row[1:], strict=True)
               if v is not None]
        if obs:
            values.append(fmean(obs))
    return values
