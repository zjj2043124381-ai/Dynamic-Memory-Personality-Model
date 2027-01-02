"""Synthetic estimation of the value of past success at fixed retrieval cost.

Predictions are binary moves at a fixed dose. The reported confidence is
separate and never changes that dose. Learning sees only matured notices,
plus the same four 16-byte payloads and public metadata at each slot.
"""
from collections import defaultdict
from math import exp
from random import Random
from typing import NamedTuple


FIT = tuple(range(80001, 80009))
DEV = tuple(range(80009, 80013))
FORMAL = tuple(range(80071, 80101))
T = 48
CHECKS = 6
PRICE = .0125
SCENES = ("reliable", "null", "reverse", "poison", "selected", "saturated")
ARMS = ("dual", "blind", "success", "expert", "sparse", "slow", "fast",
        "unweighted", "copies", "logs", "probes", "veto", "bounded")


class Reference(NamedTuple):
    root: int
    value: bytes
    success: bool


class Request(NamedTuple):
    high: bool
    refs: tuple


class Signal(NamedTuple):
    high: bool
    support: int
    success: int


class Notice(NamedTuple):
    slot: int
    logged: bool
    probe: bool
    propensity: float
    alternative_right: bool


class Observation(NamedTuple):
    ready: tuple
    request: Request


class Truth(NamedTuple):
    alternative_right: bool
    probability: float
    checked: bool
    logged: bool
    paid: bool
    delay: int
    flipped: bool


class Forecast(NamedTuple):
    probability: float
    use: bool
    inverted_mark: bool
    evidence: int


def _bit(b):
    return int(b).to_bytes(16, "little")


def _base(high, support):
    return ((.02, .10, .98) if high else (.17, .32, .59))[support+1]


def _quality(scene, reliable, t, r):
    if scene == "train":
        return r if reliable else .5+.5*(r-.5)
    if scene == "null":
        return .5
    if scene == "poison" or (scene == "reverse" and t >= T//2):
        return .12 if reliable else .27
    if scene == "selected":
        return .40
    if scene not in SCENES:
        raise ValueError("unknown scene")
    return .88 if reliable else .73


def archive(seed, person, scene, perturb=False):
    """Exogenous logged actions. A buyer cannot choose or see pending labels.

    Scenarios share structural draws. The single positive success annotation
    moves to the competing root on an independent 30% of perturbed slots.
    Historical exposure and audit draws are identical under this mutation.
    """
    if (type(seed) is not int or seed not in FIT+DEV+FORMAL or type(person) is not int or person < 0
            or type(perturb) is not bool or (scene == "train") != (seed in FIT)):
        raise ValueError("invalid split")
    rng = Random(f"R80|{seed}|{person}")
    audits = set(rng.sample(range(T), CHECKS))
    profile = rng.choice((.48, .62, .80, .90))
    wire, labels = [], []
    queue = defaultdict(list)
    for t in range(T):
        anchor = rng.getrandbits(1)
        high = rng.random() < .15 or scene == "saturated"
        support = rng.choice((-1, 0, 0, 1))
        q = _base(high, support)
        y = rng.random() < q
        accuracy = _quality(scene, bool(support), t, profile)
        raw = y if rng.random() < accuracy else not y
        edited = rng.random() < .30 and perturb
        tag = raw ^ edited
        # In selected the historic logger used an unrecorded preview of
        # whether the original tag was right. Its published propensity is
        # wrong even conditional on visible information. Audits stay random.
        propensity = .78 if support == 1 else .16
        actual = (.92 if raw == y else .04) if scene == "selected" else propensity
        logged = rng.random() < actual
        paid = t in audits
        delay = rng.choice((1, 2, 4, 8))
        if logged or paid:
            queue[t+delay].append(Notice(t, logged, paid, propensity, y))
        # Two distinct proposals, one independent or copied witness, one
        # repeated record. Root IDs are local to a slot. All copies agree.
        a, b = _bit(anchor), _bit(1-anchor)
        copy = rng.getrandbits(1)
        refs = (Reference(0, a, not tag), Reference(1, b, tag),
                Reference(2 if support else copy, (a, b)[int(support > 0) if support else copy], False),
                Reference(copy, (a, b)[copy], False))
        wire.append(Observation(tuple(queue.pop(t, ())), Request(high, refs)))
        # Marginalize the undisclosed swap rather than giving its location
        # or the label to the history-aware forecast.
        rate = .3+.4*accuracy if perturb else accuracy
        chance = rate if tag else 1-rate
        oracle = q*chance/(q*chance+(1-q)*(1-chance))
        labels.append(Truth(y, oracle, logged or paid, logged, paid, delay, edited))
    return tuple(wire), tuple(labels)


def open_four(request, bill=None):
    """Exactly four payload reads, including for the fixed baselines."""
    refs = request.refs
    if len(refs) != 4 or type(request.high) is not bool:
        raise ValueError("invalid retrieval dose")
    values = []
    roots = {}
    for record in refs:
        if (type(record.value) is not bytes or len(record.value) != 16
                or type(record.root) is not int or type(record.success) is not bool):
            raise ValueError("invalid payload")
        bit = int.from_bytes(record.value, "little")
        if bit not in (0, 1) or roots.setdefault(record.root, bit) != bit:
            raise ValueError("source mismatch")
        if bill is not None:
            bill["reads"] += 1
            bill["bytes"] += len(record.value)
        values.append(bit)
    if (values[0] == values[1] or refs[0].root == refs[1].root or
            refs[2].root == refs[3].root == 2 or refs[3].root not in (refs[0].root, refs[1].root)
            or sum(r.success for r in refs) != 1 or refs[2].success or refs[3].success):
        raise ValueError("ambiguous proposals")
    sign = 0 if len(roots) == 2 else (1 if values[2] == values[1] else -1)
    return Signal(request.high, sign, int(refs[1].success))


def _cell(s):
    return 3*int(s.high)+s.support+1


def fit(arm=None):
    """Penalized sparse logistic regressions on mature development feedback.

    Six one-hot base cells. Two additional slopes for historical success,
    conditioned on whether support comes from an independent root.
    """
    if arm is not None and arm not in ARMS:
        raise ValueError("invalid fit arm")
    if arm in ("success", "expert"):
        return {}
    import numpy as np
    data = []
    for seed in FIT:
        for person in range(12):
            wire, _ = archive(seed, person, "train")
            seen = []
            for obs in wire:
                for r in obs.ready:
                    s = seen[r.slot]
                    row = [0.]*8
                    row[_cell(s)] = 1.
                    row[6+int(bool(s.support))] = 2*s.success-1
                    weight = 1/(r.propensity+(1-r.propensity)*CHECKS/T)
                    data.append((row, r.alternative_right, weight))
                seen.append(open_four(obs.request))
    design, y, w = map(np.asarray, zip(*data))
    def solve(width):
        x = design[:, :width]
        beta = np.zeros(width)
        eye = np.eye(width)*2
        for _ in range(12):
            prob = 1/(1+np.exp(-x@beta))
            h = x.T@((w*prob*(1-prob))[:, None]*x)+eye
            g = x.T@(w*(y-prob))-eye@beta
            beta += np.linalg.solve(h, g)
        return [round(float(b), 10) for b in beta]
    out = {"examples": len(data)}
    if arm != "sparse":
        out["base"] = solve(6)
    if arm is None or arm == "sparse":
        out["sparse"] = solve(8)
    return out


def _logistic(x):
    return 1/(1+exp(-x))


def _tilt(q, mark, r):
    z = r if mark else 1-r
    return q*z/(q*z+(1-q)*(1-z))


class Evidence:
    """Delayed support by independent-root status, with optional dedup failure.

    Keeping time at the event index discounts old feedback even when it
    arrives late. The fast clock is exponential. The slow one is flat.
    """

    def __init__(self):
        self.n = self.hit = self.sq = self.quick = self.good = self.ssq = 0.
        self.last = 0
        self.count = 0

    def add(self, slot, outcome, weight, copies):
        # Arrivals may be out of order. A common reference time avoids
        # subtracting contributions or revisiting the entire prefix.
        now = max(slot, self.last)
        discount = .8**(now-self.last)
        x = weight*.8**(now-slot)
        self.n += weight*copies
        self.hit += outcome*weight*copies
        self.sq += weight**2*copies
        self.quick = self.quick*discount+x*copies
        self.good = self.good*discount+x*outcome*copies
        self.ssq = self.ssq*discount**2+x*x*copies
        self.count += 1
        self.last = now

    def probability(self, t, arm):
        if self.count < 2:
            return .5
        # Scale single-slot ambiguity by Kish effective support. A duplicated
        # source must not count as an extra observation of the outcome.
        ess = self.n**2/self.sq
        slow = .5+(self.hit/self.n-.5)*ess/(ess+4)
        eff = self.quick**2/self.ssq
        fast = .5+(self.good/self.quick-.5)*eff/(eff+2)*.8**(t-1-self.last)
        if arm == "fast":
            return fast
        if arm == "slow":
            return slow
        return .45*slow+.55*fast


def weight(r, arm):
    if arm == "probes":
        return 1. if r.probe else 0.
    if arm == "logs":
        return (1/r.propensity) if r.logged else 0.
    if arm == "unweighted":
        return 1.
    return 1/(r.propensity+(1-r.propensity)*CHECKS/T)


def run(wire, model, arm, bill=None):
    """Serve a chronological stream with neither latent outcomes nor oracle."""
    if arm not in ARMS:
        raise ValueError("unregistered method")
    fixed = arm in ("blind", "success", "expert", "sparse")
    memory = (Evidence(), Evidence())
    probes = [0, 0]
    spent = 0
    signals, answers, matured = [], [], set()
    for t, obs in enumerate(wire):
        for r in obs.ready:
            if (any(type(v) is not bool for v in (r.logged, r.probe, r.alternative_right))
                    or type(r.slot) is not int or r.slot < 0 or r.slot >= t or r.slot in matured
                    or not (0 < r.propensity <= 1) or not (r.logged or r.probe)):
                raise ValueError("invalid maturity")
            matured.add(r.slot)
            if not fixed:
                s = signals[r.slot]
                if arm == "veto" and r.probe:
                    probes[int(r.alternative_right == s.success)] += 1
                coeff = weight(r, arm)
                if coeff:
                    copies = 3 if arm == "copies" and not s.support else 1
                    memory[bool(s.support)].add(r.slot, r.alternative_right == s.success, coeff, copies)
        s = open_four(obs.request, bill)
        signals.append(s)
        side = int(bool(s.support))
        if arm == "expert":
            q = ((.03, .12, .97) if s.high else (.18, .35, .60))[s.support+1]
            accuracy = .76 if side else .58
        elif arm == "success":
            q, accuracy = .5, .75
        elif arm == "sparse":
            q = _logistic(model["sparse"][_cell(s)])
            accuracy = _logistic(model["sparse"][6+side])
        else:
            q = _logistic(model["base"][_cell(s)])
            accuracy = .5 if fixed else memory[side].probability(t, arm)
        if arm == "veto" and (sum(probes) < 2 or (probes[1]-probes[0])*(accuracy-.5) <= 0):
            accuracy = .5
        p = _tilt(q, s.success, accuracy)
        inverse = _tilt(q, 1-s.success, accuracy)
        if arm == "bounded":
            # A changed fixed-dose answer costs at most .5 more Brier
            # than the matched unmarked baseline. Never refund spending.
            def allowed(value):
                return (value > .5) if spent < 2 and abs(value-.5) >= .12 else q > .5
            chosen = allowed(p)
            alternate = allowed(inverse)
            spent += int(chosen != (q > .5))
        else:
            chosen, alternate = p > .5, inverse > .5
        answers.append(Forecast(p, chosen, alternate, memory[side].count))
    return tuple(answers)
