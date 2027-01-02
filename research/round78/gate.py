"""R78 forecast gate over one R75 flat head. PARTIAL / BLOCKED.

Same fitted parameters, three read permissions. Same-subject evidence
defines the default q. Revealing only other-subject exposure changes the
denominator. Revealing the answers gives the full offer t. A gate evaluates
the extra forecast displacement d=t-q using future observations in separate
fit schools. Neither this replay nor the masked histories identify a
causal effect of changing the original learning process.

Python still decodes the common input, including both history subjects.
Skipping a signal in the online calculation is not an I/O privacy boundary.
"""
from collections import defaultdict
from hashlib import sha256
from math import isfinite
from typing import NamedTuple

from research.round75 import student as old


LOCAL = ("route", "same", "amount", "full", "half", "constant", "pre")
ARMS = (*LOCAL, "flat", "known", "logit_center", "memory", "logit", "pooled")
ANCHORS = ("same", "flat", "logit_center")
MIN_SCHOOLS = 5
SHRINK = 24.


def _check(ok):
    if not ok:
        raise ValueError("R78 gate input or model mismatch")


def group(school):
    _check(type(school) in (int, str))
    return int(sha256(f"R78|{school}".encode()).hexdigest()[:8], 16) % 5


def _clip(p):
    return max(.01, min(.99, p))


def partition(history):
    """Index by public aliases without touching the answer payload."""
    data = ({}, {})
    for event in history:
        key = event[0]
        s = old._subject(key)
        data[s].setdefault(tuple(key), []).append(event)
    return tuple(dict(sorted(x.items())) for x in data)


class State:
    """At most two label reductions per person; query length is unknown."""
    def __init__(self, data, base):
        self.data = data
        self.head = base
        m = base["moments"]
        self.reg = sum(m["noise"])/sum(m["variance"])
        self.weights = tuple({k: 1/(1+m["rho"][s]*(len(events)-1))
                              for k, events in levels.items()} for s, levels in enumerate(data))
        self.mass = tuple(sum(len(events)*w[k] for k, events in levels.items())
                          for w, levels in zip(self.weights, data, strict=True))
        self.signal = {}

    def read(self, s):
        if s not in self.signal:
            center = self.head["moments"]["mean"][s]
            self.signal[s] = sum((sum(old.m._binary(e[1]) for e in events) - center*len(events))
                                 *self.weights[s][k] for k, events in self.data[s].items())
        return self.signal[s]

    def initial(self, s):
        b, slope = self.head["coefficients"][s]
        q = _clip(b+slope*(self.read(s)/(self.reg+self.mass[s])))
        cell = 2*s+int(self.mass[s] >= 4)
        return q, cell

    def additional(self, s, *, amount=False):
        b, slope = self.head["coefficients"][s]
        delta = self.read(s) + (0. if amount else self.read(1-s))
        return _clip(b+slope*(delta/(self.reg+sum(self.mass))))


def sample(rows, base):
    """Each person contributes total mass <=1 across the two subjects."""
    for school, _, _, history, tests in rows:
        state = State(partition(history), base)
        n, hits = old._targets(tests)
        for s in (0, 1):
            if not n[s] or not state.mass[1-s]:
                continue
            q, c = state.initial(s)
            d = state.additional(s)-q
            y = hits[s]/n[s]
            yield school, c, 2*c+int(d > 0), n[s]/len(tests), d*(y-q), d*d


def _flat(rows):
    return old.fit(dict(schema=old.m.SCHEMA, stage="dev", rows=rows), "flat")


def _oof(blocks):
    # Fold zero is never reused to fit either the offer or the OOF policy.
    totals = [[0., 0., 0.] for _ in range(13)]
    for i in range(1, 5):
        train = [row for j in range(1, 5) if j != i for row in blocks[j]]
        base = _flat(train)
        for _, c, side, w, linear, square in sample(blocks[i], base):
            for j in (0, 1+c, 5+side):
                t = totals[j]
                t[0] += w
                t[1] += w*linear
                t[2] += w*square
    mass, _, total = totals[0]
    prior = SHRINK*total/max(1., mass)
    doses = []
    for j, (_, u, v) in enumerate(totals):
        if j:
            parent = 0 if j <= 4 else (j-5)//2+1
            u += prior*doses[parent]
            v += prior
        doses.append(max(0., min(1., u/v)) if v else 0.)
    return doses


def _calibrate(held, base, doses, arm):
    # The permission is set BEFORE looking at this case's other responses.
    # The direction-specific dose (route only) is selected after reading.
    scores = [defaultdict(float) for _ in range(4)]
    for school, c, side, w, lin, sq in sample(held, base):
        alpha = doses[1+c if arm == "pre" else 5+side]
        scores[c][school] += w*alpha*(2*lin-alpha*sq)
    return [len(v) >= MIN_SCHOOLS and sum(v.values()) > 0 for v in scores]


def fit(data, arm=None):
    _check(arm is None or arm in ARMS)
    if arm in ARMS[len(LOCAL):]:
        return old.fit(data, arm)
    packet = old.m._packet(data, True)
    blocks = [[] for _ in range(5)]
    core = []
    for row in packet["rows"]:
        i = group(row[0])
        blocks[i].append(row)
        if i:
            core.append(row)
    _check(all(any(row[4] for row in block) for block in blocks))
    base = _flat(core)
    if arm in (None, "route", "pre", "constant"):
        doses = _oof(blocks)

    def make(name):
        if name not in LOCAL:
            return old.fit(packet, name)
        fitted = dict(arm=name, base=base, frozen=True)
        if name == "constant":
            fitted["dose"] = [doses[0]]
        if name in ("route", "pre"):
            fitted["dose"] = doses[1:5] if name == "pre" else doses[5:]
            fitted["allow"] = _calibrate(blocks[0], base, doses, name)
        return fitted

    return make(arm) if arm is not None else {k:make(k) for k in ARMS}


def subset(models, arm):
    _check(arm in ARMS and arm in models and models[arm].get("arm") == arm)
    return models[arm]


def compile_model(model, arm="route"):
    if "arm" not in model:
        model = subset(model, arm)
    _check(arm in ARMS and model.get("arm") == arm)
    if arm not in LOCAL:
        return old.compile_model(model, arm)
    old.compile_model(model["base"], "flat")
    n = dict(constant=1, pre=4, route=8).get(arm, 0)
    doses = model.get("dose", [])
    flags = model.get("allow", [])
    _check(model.get("frozen") is True and len(doses) == n and
           all(type(x) in (int, float) and isfinite(x) and 0 <= x <= 1 for x in doses))
    _check(len(flags) == (4 if arm in ("route", "pre") else 0)
           and all(type(g) is bool for g in flags))
    return old.Compiled(arm, model)


class Decision(NamedTuple):
    q: float
    p: float
    amount_read: bool
    responses_used: bool
    dose: float


def decide(state, s, model):
    a = model["arm"]
    q, cell = state.initial(s)
    if a == "same" or not state.mass[1-s]:
        return Decision(q, q, False, False, 0.)
    if a in ("pre", "route") and not model["allow"][cell]:
        return Decision(q, q, True, False, 0.)
    if a == "amount":
        return Decision(q, state.additional(s, amount=True), True, False, 1.)
    t = state.additional(s)
    if a == "full":
        dose = 1.
    elif a == "half":
        dose = .5
    else:
        j = 0 if a == "constant" else cell if a == "pre" else 2*cell+int(t > q)
        dose = model["dose"][j]
    p = t if dose == 1 else q+dose*(t-q)
    return Decision(q, p, True, True, dose)


def forecasts(row, compiled):
    if compiled.arm not in LOCAL:
        yield from old.forecasts(row, compiled)
        return
    state = State(partition(row[3]), compiled.core["base"])
    cache = {}
    for event in row[4]:
        s = old._subject(event[0])
        if s not in cache:
            cache[s] = decide(state, s, compiled.core).p
        yield cache[s]


def losses(data, model, arm="route"):
    from statistics import fmean
    packet = old.m._packet(data, False)
    compiled = compile_model(model, arm)
    return [fmean((p-old.m._binary(e[1]))**2 for e, p in
                  zip(row[4], forecasts(row, compiled), strict=True)) for row in packet["rows"]]


if __name__ == "__main__":
    import sys
    from research.round54.cost import worker
    worker(*sys.argv[1:], engine=sys.modules[__name__])
