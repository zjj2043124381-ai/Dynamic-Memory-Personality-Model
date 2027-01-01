"""Matched memory corrections. One causal decision, then an immutable schedule."""
from __future__ import annotations

from dmpm.activation import WARM, replay
from dmpm.exit_policy import screen
from dmpm.recovery_forecast import Forecast, SCALE, frequency
from research.round38.late import evidence
from research.round39.follow import checkpoint

SHORT = (1, 1, 3, 3, 0)
LONG = (1, 1, 1, 1, 4)
GAP = (1, 1, 3, 0, 3)
REVERSE = (1, 1, -1, -1, -4)
# Rows indexed by (no return, return), with the same decision time and lookup.
PLANS = dict(exit=(LONG, SHORT), short=(SHORT, SHORT), long=(LONG, LONG),
             inverse=(SHORT, LONG), timing=(GAP, SHORT), gap=(GAP, GAP),
             reverse=(LONG, REVERSE))
CONTROLS = ("calibrated", "fixed", "uniform", "window8", "dynamic_q", "adaptive")
POLICIES = (*PLANS, *CONTROLS)
UNIT = 200
DEN = 100000
FIXED = checkpoint()[0]


def clip(value):
    return min(99000, max(1000, round(DEN*value)))


def design(history):
    """Yield both cue forecasts before learning from a simultaneous batch."""
    model = Forecast("adaptive")
    sums = [0.]
    for t, batch in enumerate(history):
        if not batch:
            raise ValueError("empty timestamp")
        if t >= WARM:
            f, q, w, c0 = model._experts(0)
            c1 = frequency(model.context[1])
            weights = [max(1, 10**9//(250+r)**2) for r in model.risks]
            d = sum(weights)
            common = f*weights[0]+q*weights[1]+w*weights[2]
            last4 = (sums[-1]-sums[-5])/4
            n = min(t, 16)
            last16 = (sums[-1]-sums[-1-n])/n
            x = []
            for cue, c in enumerate((c0, c1)):
                a = ((common+c*weights[3])//d)/SCALE
                x.append((1., f/SCALE, q/SCALE, w/SCALE, c/SCALE, a, last4,
                          last16, abs(w-f)/SCALE, (w-f)/SCALE*min(t/100, 1.), cue))
            yield t, x, sums, batch
        model.update(batch)
        sums.append(sums[-1]+sum(y for _, y in batch)/len(batch))


def fit(train):
    import numpy as np
    if not train or any(len(h) <= WARM for h in train):
        raise ValueError("ineligible training history")
    rows, y, weights = [], [], []
    for h in train:
        for t, x, _, batch in design(h):
            for c, target in batch:
                rows.append(x[c])
                y.append(target-x[c][5])
                weights.append(1/len(train)/(len(h)-WARM)/len(batch))
    x = np.array(rows)
    xt = x.T*weights
    reg = .001*np.eye(x.shape[1])
    reg[0, 0] = 0.
    return tuple(np.linalg.solve(xt@x+reg, xt@y).tolist())


class Clock:
    def __init__(self, policy, force=None):
        self.policy, self.force = policy, force
        self.start = -1
        self.sign = self.decision = self.lookups = 0
        self.checks = self.ties = 0
        self.plan = None

    def step(self, t, sums, x):
        if len(sums) != t+1:
            raise ValueError("incorrect information horizon")
        if self.start < 0:
            if self.force is not None and self.force != t:
                return 0
            early = sums[-9]/(t-8)
            recent = (sums[-1]-sums[-9])/8
            if self.force is None:
                a = (sums[-5]-sums[-9])/4
                if t < 30 or not screen(t, early, recent, a, x[6]):
                    return 0
                self.checks += 1
                if evidence(sums, x[3]-x[1]) < 6:
                    return 0
            if abs(recent-early) < 1e-12:
                # Forced synthetic cases only. A null sign cannot realize a dose.
                self.ties += 1
                return 0
            self.start, self.early, self.recent = t, early, recent
            self.sign = 1 if recent > early else -1
        age = t-self.start
        if age < 2:
            return self.sign
        if age == 2:
            after = (sums[-1]-sums[-3])/2
            back = abs(after-self.early) <= abs(after-self.recent)+1e-12
            self.decision = 1 if back else -1
            self.plan = PLANS[self.policy][back]
            self.lookups += 1
        return self.sign*self.plan[age] if age < 5 else 0


def account(h, policy, coef=(), *, force=None, trace=None):
    """Row = loss, batches, onset, sign, return, L1 ticks, L2 squared ticks,
    billed units, likelihood tests, forced ties, linear term, quadratic term.
    """
    n = len(h)-WARM
    if n < 1 or policy not in POLICIES:
        raise ValueError("unscoreable input")
    if policy in CONTROLS[1:]:
        p = "static" if policy == "fixed" else policy
        return [replay(h, p, FIXED)[1], n, -1, 0, 0, 0, 0, n, 0, 0, 0., 0.]
    if len(coef) != 11:
        raise ValueError("model missing")
    clock = Clock(policy, force)
    loss = linear = quadratic = 0.
    l1 = l2 = 0
    for t, x, sums, batch in design(h):
        step = clock.step(t, sums, x[0]) if policy in PLANS else 0
        base = [clip(row[5]+sum(a*b for a, b in zip(coef, row))) for row in x]
        values = [p+step*UNIT for p in base]
        if not all(0 <= v <= DEN for v in values):
            raise ArithmeticError("out of range")
        if trace is not None:
            trace.append((t, step, tuple(base), tuple(values)))
        # Measure displacement from the prediction actually issued for each cue.
        diff = [v-p for v, p in zip(values, base)]
        if diff[0] != diff[1] or diff[0] != step*UNIT:
            raise ArithmeticError("movement mismatch")
        l1 += abs(diff[0])//UNIT
        l2 += diff[0]**2//UNIT**2
        loss += sum((values[c]/DEN-y)**2 for c, y in batch)/len(batch)
        linear += sum(2*(base[c]/DEN-y)*diff[c]/DEN for c, y in batch)/len(batch)
        quadratic += (diff[0]/DEN)**2
    return [loss/n, n, clock.start, clock.sign, clock.decision, l1, l2,
            n+clock.lookups, clock.checks, clock.ties, linear/n, quadratic/n]
