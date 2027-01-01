"""Prospective SLP forecasting. All labels enter through the feedback queue."""
from collections import defaultdict, deque
from math import exp, log1p
from statistics import fmean

ARMS = ('virtual', 'fixed', 'logit', 'dynamic_q', 'window', 'center')
MIX = ('blend', 'blend_fast', 'blend_slow', 'consensus')
ABLATIONS = ('fast', 'slow', 'unconfirmed') + MIX
FEE, PROBE, STEP, CAP = .000025, .000005, .004, .008
SIGNS = (-1, 1)
TOL = 1e-14


def minimax(a, b):
    """Equalize the two worst signed deviations. Return center and free radius."""
    lo, hi = (a, b) if a <= b else (b, a)
    p = (lo*lo + hi*(2-hi))*.5
    return p, (p-lo)*(p+lo)


def risk(p, a, b, fee):
    return max(p*p - min(a, b)**2, (1-p)**2 - (1-max(a, b))**2) + fee


def safe(p, a, b):
    return 0 <= p <= 1 and risk(p, a, b, PROBE+FEE) <= CAP+TOL


def benefit(b, y, d):
    """Relative to free center, excluding the common shadow bill."""
    return d*(2*(y-b)-d)-FEE


class History:
    def __init__(self):
        self.fast = self.slow = 1/3
        self.past = deque(maxlen=5)
        self.n = 0
        self.last = None
        self.time = None
        self.local = [[1, 3] for _ in range(8)]

    def observe(self, t, sub, y):
        self.fast += .55*(y-self.fast)
        self.slow += .09*(y-self.slow)
        self.past.append(y)
        self.n += 1
        self.last = sub
        self.time = t
        self.local[sub][0] += y
        self.local[sub][1] += 1

    def features(self, t, sub):
        a, n = self.local[sub]
        gap = (t-self.time) if self.time is not None else 0
        return [1., log1p(self.n)/4, log1p(gap)/10, float(gap >= 1440),
                float(sub == self.last), a/n, log1p(n-3)/4, float(self.n == 0),
                *[float(sub == i) for i in range(7)], self.fast, self.slow]

    def window(self):
        return (1+sum(self.past))/(3+len(self.past))


def logistic(x, w):
    z = sum(a*b for a, b in zip(x, w, strict=True))
    return 1/(1+exp(-min(20., max(-20., z))))


def train_heads(rows, keys):
    import numpy as np
    records, labels = [], []
    for _, events in rows:
        h = History()
        for t, sub, y in events:
            if h.n:
                records.append(h.features(t, sub))
                labels.append(y)
            h.observe(t, sub, y)
    x, y = np.asarray(records), np.asarray(labels)
    ridge = np.eye(x.shape[1])*4
    ridge[0, 0] = .001
    result = {}
    for key in keys:
        z = x.copy()
        if key == 'short':
            z[:, -1] = 0
        if key == 'long':
            z[:, -2] = 0
        w = np.zeros(x.shape[1])
        for _ in range(10):
            p = 1/(1+np.exp(-np.clip(z@w, -20, 20)))
            w += np.linalg.solve(z.T@((p*(1-p))[:, None]*z)+ridge, z.T@(y-p)-ridge@w)
        result[key] = w.tolist()
    return result


def heads(x, model):
    a = logistic(x, model['short'])
    b = logistic(x, model['long'])
    c = logistic(x, model['joint'])
    return (a+b)/2, c, a, b


def cell(h, sub, center):
    return str(8*min(4, int(5*center)) + 4*(sub == h.last) +
               2*(h.n >= 9) + int(h.fast > h.slow))


def calibrate(rows, model):
    """Per direction, per cell: count, positive mass, adverse count and severity mass."""
    groups = defaultdict(lambda: [[0, 0., 0, 0.] for _ in SIGNS])
    for _, events in rows:
        h = History()
        for t, sub, y in events:
            if h.n:
                a, b, _, _ = heads(h.features(t, sub), model)
                p, _ = minimax(a, b)
                table = groups[cell(h, sub, p)]
                for j, sign in enumerate(SIGNS):
                    g = benefit(p, y, sign*STEP)
                    for row in (table[j], groups['all'][j]):
                        row[0] += 1
                        row[1] += max(0., g)
                        row[2] += int(g < 0)
                        row[3] += max(0., -g)
            h.observe(t, sub, y)
    out = {}
    for key, both in groups.items():
        out[key] = []
        for sample, pool in zip(both, groups['all']):
            n, helpful, adverse, harm = [v+50*w/pool[0] for v, w in zip(sample, pool)]
            out[key].append([helpful/n, adverse/n, harm/adverse if adverse else 0.])
    return out


def required(arm):
    if arm == 'window':
        return ()
    if arm == 'fixed':
        return ('short', 'long')
    if arm == 'logit':
        return ('joint',)
    if arm not in ARMS+ABLATIONS:
        raise ValueError('unknown arm')
    keys = ('short', 'long', 'joint')
    return keys if arm in ('center', 'dynamic_q') else keys+('table',)


def subset(model, arm):
    return {k: model[k] for k in required(arm)}


def fit(data, arm='virtual'):
    keys = required(arm)
    if not keys:
        return {}
    model = train_heads(data['fit'], [k for k in keys if k != 'table'])
    if 'table' in keys:
        model['table'] = calibrate(data['cal'], model)
    return model


class Shadow:
    """Virtual actions use the free center. A deployed choice never trains itself."""
    def __init__(self):
        self.fast, self.slow = [0., 0.], [0., 0.]
        self.n = 0

    def mature(self, center, y):
        self.n += 1
        for j, sign in enumerate(SIGNS):
            value = benefit(center, y, sign*STEP)
            self.fast[j] += .55*(value-self.fast[j])
            self.slow[j] += .09*(value-self.slow[j])

    def decide(self, a, b, p, evidence, arm):
        if self.n == 0 and arm != 'unconfirmed':
            return 0
        candidates = []
        for j, (helpful, prob, magnitude) in enumerate(evidence):
            prior = helpful - prob*magnitude
            if arm in MIX:
                fv = .85*prior + .15*self.fast[j]
                sv = .85*prior + .15*self.slow[j]
                if arm == 'blend_fast':
                    value = fv
                elif arm == 'blend_slow':
                    value = sv
                elif arm == 'consensus':
                    value = min(fv, sv)
                else:
                    value = .35*fv + .65*sv
                if value > 0 and safe(p+SIGNS[j]*STEP, a, b):
                    candidates.append((value, SIGNS[j]))
                continue
            if arm == 'unconfirmed':
                value = prior
            elif arm == 'slow':
                value = self.slow[j]
            elif arm == 'fast':
                value = self.fast[j]
            else:
                value = .35*self.fast[j] + .65*self.slow[j]
            # Require positive calibration AND recent support. Do not pay for volume.
            if prior > 0 and value > 0 and safe(p+SIGNS[j]*STEP, a, b):
                candidates.append((prior+value, SIGNS[j]))
        return max(candidates)[1] if candidates else 0


class DynamicQ:
    """Full feedback, per-person state-action values. No behavioral policy effects."""
    def __init__(self):
        self.q = defaultdict(lambda: [0.]*5)
        self.pending = None

    def predict(self, state, actions):
        q = self.q[state]
        if self.pending is not None:
            prev, rewards = self.pending
            target = .8*max(q)
            for j, reward in enumerate(rewards):
                prev[j] += .25*(reward+target-prev[j])
            self.pending = None
        return actions[max(range(len(actions)), key=q.__getitem__)]

    def observe(self, state, actions, y):
        # Reward relative to a common action removes a noisy state baseline.
        base = (actions[0]-y)**2
        self.pending = (self.q[state], [base-(p-y)**2 for p in actions])


def choice(h, t, sub, model, arm, shadow, q):
    x = h.features(t, sub)
    if arm == 'logit':
        return logistic(x, model['joint']), None
    if arm == 'fixed':
        return (logistic(x, model['short'])+logistic(x, model['long']))/2, None
    a, b, short, long = heads(x, model)
    if arm == 'dynamic_q':
        state = (sub == h.last, short > long, a > .5)
        actions = (b, a, short, long, h.window())
        return q.predict(state, actions), (state, actions)
    p, radius = minimax(a, b)
    if arm == 'center':
        return p, None
    table = model['table']
    prior = table.get(cell(h, sub, p), table['all'])
    sign = shadow.decide(a, b, p, prior, arm)
    return p+sign*STEP, (a, b, p, radius, sign, prior)


def run(events, model, arm, *, delayed=False, trace=False):
    if delayed and arm == 'dynamic_q':
        raise ValueError('day embargo diagnostic is for the correction and static controls')
    if arm == 'window':
        past, queue = deque(maxlen=5), deque()
        for i, (t, _, y) in enumerate(events):
            while queue and (not delayed or queue[0][0]//1440 < t//1440):
                past.append(queue.popleft()[1])
            if i:
                p = (1+sum(past))/(3+len(past))
                err = (p-y)**2
                yield (err, 0., p, y, None, None) if trace else err
            queue.append((t, y))
        return
    if arm not in ARMS+ABLATIONS:
        raise ValueError('unknown arm')
    active = arm in ('virtual', *ABLATIONS)
    h = History()
    shadow = Shadow() if active else None
    q = DynamicQ() if arm == 'dynamic_q' else None
    waiting = deque()
    for i, (t, sub, y) in enumerate(events):
        while waiting and (not delayed or waiting[0][0]//1440 < t//1440):
            t0, s0, y0, old = waiting.popleft()
            if old is not None:
                if active:
                    shadow.mature(old[2], y0)
                elif q:
                    q.observe(*old, y0)
            h.observe(t0, s0, y0)
        data = None
        if i:
            pred, data = choice(h, t, sub, model, arm, shadow, q)
            label = (pred-y)**2
            fee = (PROBE+FEE*abs(data[4])) if active else 0.
            if trace:
                yield (label, fee, pred, y, data,
                       (shadow.n, *shadow.fast, *shadow.slow) if active else None)
            else:
                yield label
        waiting.append((t, sub, y, data))


def losses(rows, model, arm):
    return [fmean(run(events, model, arm)) for _, events in rows]
