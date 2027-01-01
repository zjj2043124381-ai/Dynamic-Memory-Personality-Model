"""Predictable exit decisions for short memory overrides, R39."""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .activation import LIMIT, WARM, batch_loss, features, fit, mix, replay
from .recovery_forecast import Forecast, SCALE
from research.round38.late import TABLE, continuous

EXITS = ("hybrid", "fixed8", "full32", "return", "value")
REFERENCES = ("static", "old_static", "uniform", "window8", "dynamic_q", "adaptive")
ARMS = EXITS + REFERENCES
NETWORK = ("hybrid", "value", "dense")
WORKERS = ARMS + ("dense",)


@dataclass
class Value:
    hidden: np.ndarray
    coef: np.ndarray

    def __call__(self, vector):
        h = np.tanh(self.hidden @ vector)
        return float(self.coef[:len(vector)] @ vector + self.coef[len(vector):] @ h)


def frames(history, table):
    """Expose state before feedback, together with a separate completed batch."""
    if len(history) <= WARM:
        raise ValueError("need a scored suffix")
    m = Forecast("uniform")
    sums, gains = [0.], [0.]*4
    for t, batch in enumerate(history):
        if not batch:
            raise ValueError("empty timestamp")
        if t >= WARM:
            _, pair = features(m, t)
            base = tuple(mix(x, table.default) for x in pair)
            full, short = pair[0][0]/SCALE, pair[0][2]/SCALE
            early = sums[-9]/(t-8)
            recent = (sums[-1]-sums[-9])/8
            a, b = (sums[-5]-sums[-9])/4, (sums[-1]-sums[-5])/4
            state = (1., full, short, short-full, abs(short-full), a, b,
                     *gains[-4:], min(1., t/100))
            target = (short, short)
            yield t, base, target, early, recent, state, batch
            gains.append(batch_loss(base, batch)-batch_loss(target, batch))
        m.update(batch)
        sums.append(sums[-1]+sum(y for _, y in batch)/len(batch))


def train(data, policy):
    if policy not in WORKERS:
        raise ValueError("unknown policy")
    if policy in REFERENCES[1:]:
        return TABLE, None
    table = fit(data, static_only=True)
    if policy not in NETWORK:
        return table, None
    rows, targets, weights = [], [], []
    for h in data:
        for _, base, target, _, _, state, batch in frames(h, table):
            rows.append(state)
            targets.append(batch_loss(base, batch)-batch_loss(target, batch))
            weights.append(1 / ((len(h)-WARM)*len(data)))
    x = np.asarray(rows)
    # The first coordinate is one, so the first column supplies the offsets.
    hidden = np.random.Generator(np.random.PCG64(39000)).normal(size=(16, x.shape[1]))
    design = np.column_stack((x, np.tanh(x @ hidden.T)))
    xt = design.T * weights
    penalty = np.eye(design.shape[1])*.001
    penalty[0, 0] = 0.
    coef = np.linalg.solve(xt @ design + penalty, xt @ targets)
    return table, Value(hidden, coef)


def screen(t, early, recent, a, b):
    return (t >= 24 and abs(recent-early) >= .20
            and (a-early)*(b-early) > 0)


class Episode:
    def __init__(self, policy, net=None, force=False):
        if policy not in (*EXITS, "dense") or (policy in NETWORK and net is None):
            raise ValueError("invalid exit policy or missing model")
        self.policy, self.net, self.force = policy, net, force
        self.start = None
        self.available = self.bad = self.calls = self.offers = 0
        self.old = self.onset = 0.

    def decide(self, t, early, recent, state):
        """No current outcome, future length or oracle change labels."""
        dense = self.policy == "dense"
        if dense:
            value = self.net(state)
            self.calls += 1
        a, b = state[5:7]
        if self.start is None:
            alert = (t == 54 if self.force else
                     t >= self.available and screen(t, early, recent, a, b))
            if alert:
                self.start, self.available, self.bad = t, t+40, 0
                self.old, self.onset = early, recent
                self.offers += 1
            return alert
        age = t-self.start
        stop = age >= (8 if self.policy == "fixed8" else 32)
        if not stop and self.policy in ("return", "hybrid", "dense") and age >= 4:
            stop = abs(b-self.old) <= abs(b-self.onset) and abs(b-self.onset) >= .15
        if not stop and self.policy in NETWORK:
            if not dense:
                value = self.net(state)
                self.calls += 1
            if not isfinite(value):
                raise ValueError("non-finite value")
            self.bad = self.bad+1 if value <= 0 else 0
            stop = self.bad >= 2
        if stop:
            self.start = None
        return not stop


def account(history, policy, table, net=None, *, force=False, trace=None, gate=None):
    if policy in REFERENCES:
        name = "static" if policy == "old_static" else policy
        row = replay(history, name, TABLE if policy == "old_static" else table)
        return [row[0], row[1], 0, 0, 0., 0., 0]
    if gate is None:
        gate = Episode(policy, net, force)
    loss = peak = spent = mass = 0.
    active = 0
    for t, base, target, early, recent, state, batch in frames(history, table):
        on = gate.decide(t, early, recent, state)
        f = continuous(base, target, spent) if on else 0.
        prediction = tuple(x+f*(y-x) for x, y in zip(base, target))
        if trace is not None:
            trace.append((t, on, f, prediction))
        value = batch_loss(prediction, batch)
        if hasattr(gate, "observe"):
            gate.observe(batch)
        spent += value-batch_loss(base, batch)
        peak = max(peak, spent)
        if peak > LIMIT+1e-12:
            raise ArithmeticError("excess loss allowance")
        loss += value
        mass += f
        active += int(on)
    n = len(history)-WARM
    return [n, loss/n, gate.offers, active, mass, peak, gate.calls]
