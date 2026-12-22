"""History-dependent, local changes to event influence.

A trace's immutable content, its signed support for an action, its persistent
strength and its instantaneous retrieval score are different quantities.
The hinge network is a testable model, not an estimate of synaptic weights.
No external services, training data or wall clock are used.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from decimal import Context, Decimal, localcontext
from math import ceil, fsum, nextafter, sqrt

from .memory import Memory, Prediction, _finite, _unit, predict


def _name(s: str) -> str:
    if not isinstance(s, str) or not s.strip() or s != s.strip():
        raise ValueError("use a nonempty identifier without surrounding spaces")
    return s


def _cues(items: Iterable[str]) -> tuple[str, ...]:
    if isinstance(items, (str, bytes)):
        raise ValueError("supply a collection of distinct cues")
    labels = tuple(sorted(_name(x) for x in items))
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("expected nonempty, distinct cues")
    return labels


def _cos(a: tuple[str, ...], b: tuple[str, ...]) -> float:
    """Cosine of binary indicator vectors, without fitting any vocabulary."""
    return len(set(a).intersection(b)) / sqrt(len(a) * len(b))


@dataclass(frozen=True)
class Episode:
    owner: str
    key: str
    day: float
    available: float
    cues: tuple[str, ...]
    value: float
    initial: float = 0.6

    def __post_init__(self):
        _name(self.owner)
        _name(self.key)
        object.__setattr__(self, "cues", _cues(self.cues))
        if _finite(self.day, "day") > _finite(self.available, "available"):
            raise ValueError("an event cannot be available before it happens")
        if abs(_finite(self.value, "value")) > 1:
            raise ValueError("support must be signed and bounded")
        _unit(self.initial, "initial")


@dataclass(frozen=True)
class Rule:
    """Two slopes of a capped piecewise-linear response with a true dead zone."""
    rate: float = 0.55
    bridge_scale: float = 0.125
    onset: float = 0.20
    trough: float = 0.45
    peak: float = 0.95
    surprise_share: float = 0.30
    mode: str = "full"
    batch_pool: str = "magnitude"

    def __post_init__(self):
        for k in ("rate", "onset", "trough", "peak", "surprise_share"):
            _unit(getattr(self, k), k)
        if not 0 < self.onset < self.trough < self.peak <= 1:
            raise ValueError("require 0 < onset < trough < peak <= 1")
        if _finite(self.bridge_scale, "bridge_scale") <= 0:
            raise ValueError("bridge scale must be positive")
        if self.mode not in ("full", "append", "direct", "fixed", "monotone", "recovery", "no_rebound"):
            raise ValueError("unknown update rule")
        if self.batch_pool not in ("magnitude", "active"):
            raise ValueError("unknown batch pooling rule")

    def _pool(self, drives: list[float]) -> float:
        """Combine simultaneous proposals without counting zero crossings."""
        if self.batch_pool == "active":
            active = [d for d in drives if d]
            return fsum(active)/len(active) if active else 0.
        scale = max(map(abs, drives), default=0.)
        if not scale:
            return 0.
        # Scaling the weights first keeps even a tiny isolated drive intact.
        return fsum(d*(abs(d)/scale) for d in drives) / fsum(abs(d)/scale for d in drives)

    def response(self, activation: float) -> float:
        """ReLU hinge interpolation through 0, -1 and +1, then saturation."""
        a = _unit(activation, "activation")
        if self.mode == "append" or a <= self.onset:
            return 0.0
        if a >= self.peak:
            return 1.0
        if self.mode == "monotone":
            return min(1.0, (a - self.onset) / (self.peak - self.onset))
        if a <= self.trough:
            return -(a - self.onset) / (self.trough - self.onset)
        return min(1.0, (2 * a - (self.trough + self.peak)) / (self.peak - self.trough))


@dataclass(frozen=True)
class Change:
    key: str
    before: float
    relevance: float
    activation: float
    drive: float
    after: float


@dataclass(frozen=True)
class Trace:
    event: Episode
    strength: float

    def __post_init__(self):
        _unit(self.strength, "strength")


@dataclass(frozen=True)
class State:
    owner: str
    traces: tuple[Trace, ...] = ()

    def __post_init__(self):
        _name(self.owner)
        items = tuple(self.traces)
        if any(t.event.owner != self.owner for t in items):
            raise ValueError("mixed histories")
        if len({t.event.key for t in items}) != len(items):
            raise ValueError("repeated source")
        object.__setattr__(self, "traces", tuple(sorted(items, key=lambda t: t.event.key)))

    @property
    def clock(self) -> float:
        return max((t.event.available for t in self.traces), default=-float("inf"))

    def read(self, cues: Iterable[str], day: float, *, cue: str | None = None,
             multiplier: float = 1.0, gain: float = 3.6) -> Prediction:
        """An ordinary read never mutates a trace or initiates a write."""
        if _finite(day, "day") < self.clock:
            raise ValueError("replay an earlier prefix for a historical prediction")
        x = _cues(cues)
        snapshot = [Memory(t.event.key, t.event.day, t.event.value, 0.8, t.strength)
                    for t in self.traces]
        matches = {t.event.key: _cos(t.event.cues, x) for t in self.traces}
        return predict(snapshot, day, matches=matches, cue=cue, multiplier=multiplier, gain=gain)

    def transplant(self, source: State, keys: Iterable[str]) -> State:
        """Clamped-state counterfactual on identical histories, for audits only.

        Swap selected persistent strengths. Keep every other trace, event,
        retrieval setting and clock fixed. No causal claim about a person.
        """
        if (self.owner != source.owner or
                tuple(t.event for t in self.traces) != tuple(t.event for t in source.traces)):
            raise ValueError("transplant requires the same exact event log")
        chosen = set(_cues(keys))
        if not chosen <= {t.event.key for t in self.traces}:
            raise ValueError("unknown target for transplant")
        return State(self.owner, tuple(b if a.event.key in chosen else a
                                      for a, b in zip(self.traces, source.traces, strict=True)))

    def changes(self, event: Episode, rule: Rule = Rule()) -> tuple[Change, ...]:
        """Each potential update reads the *same* pre-event memory."""
        if event.owner != self.owner or event.available <= self.clock:
            raise ValueError("use a later availability time and the same owner")
        if any(t.event.key == event.key for t in self.traces):
            raise ValueError("duplicate event")
        sim = [_cos(t.event.cues, event.cues) for t in self.traces]
        out = []
        for i, trace in enumerate(self.traces):
            prior = trace.strength
            link = fsum(
                (0.5 if rule.mode == "fixed" else other.strength)
                * sim[j] * _cos(trace.event.cues, other.event.cues)
                for j, other in enumerate(self.traces)
                if j != i and sim[j] > 0
            )
            indirect = 0 if rule.mode == "direct" else link / (link + rule.bridge_scale)
            match = min(1.0, sim[i] + (1 - sim[i]) * indirect)
            gate_strength = 0.5 if rule.mode == "fixed" else prior
            a = match * (0.5 + gate_strength / 2)
            if rule.mode in ("recovery", "no_rebound"):
                # Reinstatement requires both direct overlap and prior links.
                a = max(a, sim[i]*indirect)
            # Surprise modulates the size, not the sign. It is calculated only
            # after the new outcome is available. No current label at read time.
            surprise = abs(event.value - trace.event.value) / 2
            gain = rule.rate * (1 - rule.surprise_share * (1 - surprise))
            drive = rule.response(a) * gain
            # Counterfactual restriction at the original unit-match crossing.
            if rule.mode == "no_rebound" and 0.5 + prior / 2 <= (rule.trough + rule.peak) / 2:
                drive = min(0., drive)
            after = prior + drive * (1 - prior if drive > 0 else prior)
            out.append(Change(trace.event.key, prior, match, a, drive, after))
        return tuple(out)

    def observe(self, batch: Iterable[Episode], rule: Rule = Rule()) -> State:
        """One simultaneous batch. An unrelated event cannot dilute an update.

        By default each proposal has weight proportional to its absolute drive.
        Opposing drives can cancel. Peers never train on one another.
        """
        incoming = sorted(batch, key=lambda e: e.key)
        if not incoming or len({e.available for e in incoming}) != 1:
            raise ValueError("provide one nonempty batch per availability time")
        if len(incoming) != len({e.key for e in incoming}):
            raise ValueError("duplicate event within batch")
        proposals = [self.changes(e, rule) for e in incoming]
        updated = []
        for trace, col in zip(self.traces, zip(*proposals), strict=True):
            net = rule._pool([c.drive for c in col])
            if not net:
                updated.append(trace)
                continue
            w = trace.strength
            updated.append(Trace(trace.event, w + net * (1 - w if net > 0 else w)))
        return State(self.owner, tuple(updated) + tuple(Trace(e, e.initial) for e in incoming))


def replay(owner: str, log: Iterable[Episode], until: float, rule: Rule = Rule(),
           *, excluded: Iterable[str] = ()) -> State:
    """Rebuild from eligible source events after deletion, including downstream effects."""
    from itertools import groupby

    _finite(until, "until")
    if isinstance(excluded, (str, bytes)):
        raise ValueError("exclude a collection of keys")
    excluded = {_name(k) for k in excluded}
    events = [e for e in log if e.owner == owner and e.available <= until and e.key not in excluded]
    events.sort(key=lambda e: e.available)
    state = State(owner)
    for _, batch in groupby(events, key=lambda e: e.available):
        state = state.observe(batch, rule)
    return state


def demonstration() -> dict:
    """Matched, synthetic histories. The current cue never names the target."""
    rows = []
    for w in (0.0, 0.2, 0.95):
        anchor = Episode("demo", "target", 0, 0, ("review",), 1, 0.90)
        link = Episode("demo", "link", 0, 0, ("review", "edit"), 0, w)
        new = Episode("demo", "input", 1, 1, ("edit",), -1)
        state = State("demo").observe([anchor, link])
        change = next(c for c in state.changes(new) if c.key == "target")
        full = state.observe([new])
        frozen = state.observe([new], Rule(mode="append"))
        clamped = full.transplant(frozen, ["target"])

        def probe(s):
            return s.read(("review",), 8).probability

        rows.append(dict(bridge=w, **asdict(change), delayed=probe(full),
                         target_restored=probe(clamped), target_effect=probe(full) - probe(clamped),
                         append_only=probe(frozen), difference=probe(full) - probe(frozen)))
    return {"source": "synthetic", "days_after_event": 7, "cases": rows}


def balanced_history(prior: float, condition: str, *, bridge=.20) -> State:
    """Equal timed exposures, strength histogram and weighted cue marginals.

    The two connected conditions also have the same unweighted pair counts.
    Only the allocation of strength to pairs differs. The disconnected arm
    additionally changes pair identity, so use it as a negative control.
    """
    pairs = {
        "disconnected": ("AD", "BC", "AC", "BD"),
        "weak": ("AB", "CD", "AC", "BD"),
        "strong": ("AC", "BD", "AB", "CD"),
    }
    if condition not in pairs:
        raise ValueError("unknown history")
    log = [Episode("demo", "target", 0, 0, ("A",), 1, prior)]
    if not .15 <= _unit(bridge, "bridge") <= .575:
        raise ValueError("bridge must be the lower weight in a pair totaling 1.15")
    weights = (bridge, bridge, 1.15-bridge, 1.15-bridge)
    for key, weight in zip(pairs[condition], weights, strict=True):
        log.append(Episode("demo", key, 0, 0, tuple(key), 0., weight))
    return State("demo").observe(log)


def _next_event(written: State, restored: State, rule: Rule, ratio: float) -> dict:
    """Test a target-only read adjustment on a cue orthogonal to the target.

    Both states use the same rule from now on. A read multiplier is never
    applied during learning. Only the AB trace can transmit A's changed
    strength to the B probe in the two connected histories.
    """
    second = Episode("demo", "second", 2, 2, ("A",), -1)

    def probe(state, key="target", gain=1.0):
        return state.read(("B",), 8, cue=key, multiplier=gain).probability

    def pair(update):
        return written.observe([second], update), restored.observe([second], update)

    left, right = pair(rule)
    p, q = probe(left), probe(right, gain=ratio)
    # Two distinct ways to remove the effect: equalize the mediator or
    # relax the read model by giving it an oracle gain on AB as well.
    bridge = "AB" if any(t.event.key == "AB" for t in left.traces) else None
    if bridge:
        equalized = probe(left.transplant(right, [bridge]))

        def strength(state):
            return next(t.strength for t in state.traces if t.event.key == bridge)

        flexible = probe(right, bridge, strength(left) / strength(right))
    else:
        equalized, flexible = p, q
    controls = {}
    for mode in ("direct", "fixed", "append"):
        u, v = pair(Rule(mode=mode))
        controls[mode] = probe(u) - probe(v, gain=ratio)
    return dict(written=p, restored=q, gap=p-q,
                before_gap=probe(written)-probe(restored, gain=ratio),
                bridge_reset_gap=equalized-q, extra_gain_gap=p-flexible,
                controls=controls)


def _probe_budget(cells) -> dict:
    """Necessary information for one B response per independent reset.

    A decision declares 'written' with probability >= .80 under the
    written model and <= .05 under the restored model. Even an oracle
    cannot get more information per response than the best cell in
    each direction. This is not a sufficient sample size.
    """
    def kl(p, q):
        return p * (p/q).ln() + (1-p) * ((1-p)/(1-q)).ln()

    # The log terms almost cancel for the near-identical predictions.
    with localcontext(Context(prec=64)):
        pairs = [(Decimal(c["second"]["written"]), Decimal(c["second"]["restored"]))
                 for c in cells]
        forward = max(kl(p, q) for p, q in pairs)
        reverse = max(kl(q, p) for p, q in pairs)
        hit, false_alarm = Decimal("0.80"), Decimal("0.05")
        bound = None
        if forward and reverse:
            bound = ceil(max(kl(hit, false_alarm) / forward,
                             kl(false_alarm, hit) / reverse))
        return dict(power=float(hit), alpha=float(false_alarm),
                    max_kl_written=float(forward), max_kl_restored=float(reverse),
                    necessary_responses=bound)


def factorial():
    """A 2 x 2 intervention plus disconnected controls and an exact read twin."""
    studies = {}
    reminder = Episode("demo", "input", 1, 1, ("B",), -1)
    for mode in ("full", "direct", "fixed", "monotone", "append"):
        rule = Rule(mode=mode)
        cells, effects, errors = [], {}, []
        for prior in (.4, .9):
            for condition in ("disconnected", "weak", "strong"):
                state = balanced_history(prior, condition)
                step = next(c for c in state.changes(reminder, rule) if c.key == "target")
                final = state.observe([reminder], rule)
                restored = final.transplant(state.observe([reminder], Rule(mode="append")),
                                            ["target"])
                # Give only the restored target a query-time multiplier. All
                # other traces have identical strengths on the two sides.
                for day in (1, 8, 46, 181):
                    for cues in (("A",), ("B",), ("A", "C")):
                        p = final.read(cues, day).probability
                        q = restored.read(cues, day, cue="target",
                                          multiplier=step.after/prior).probability
                        errors.append(abs(p-q))
                change = step.after - prior
                effects[prior, condition] = change
                cells.append(dict(prior=prior, condition=condition, delta=change,
                                  second=_next_event(final, restored, rule, step.after/prior),
                                  activation=step.activation, after=step.after,
                                  isolated=final.read(("A",), 8).probability -
                                  restored.read(("A",), 8).probability))
        def contrast(w):
            return effects[w, "strong"] - effects[w, "weak"]
        studies[mode] = dict(cells=cells, interaction=contrast(.9)-contrast(.4),
                             probe_budget=_probe_budget(cells),
                             matched_queries=len(errors), max_read_twin_error=max(errors))
    return {"source":"synthetic", "studies":studies}


def cue_transfer(prior=.58, bridge=.247, scale=.123, rate=.537, *,
                 mode="full", cut=False, pulses=10):
    """Carry a change in A into a newly introduced cue Z.

    Written and restored differ initially at one target strength. Both
    paths continue under the same rule. Each response starts from a fresh
    history. No inference about a human participant is built in.
    """
    if type(pulses) is not int or not 0 <= pulses <= 10:
        raise ValueError("use zero to ten intervening events")
    start = balanced_history(prior, "disconnected" if cut else "weak", bridge=bridge)
    rule = Rule(rate=rate, bridge_scale=scale, mode=mode)
    event = Episode("demo", "input", 1, 1, ("B",), -1)
    written = start.observe([event], rule)
    restored = written.transplant(start.observe([event], Rule(mode="append")), ["target"])

    def strength(state, key):
        return next(t.strength for t in state.traces if t.event.key == key)

    def advance(state):
        initial = strength(state, "target")
        for day in range(2, 8):
            state = state.observe([Episode("demo", f"repeat{day}", day, day,
                                           ("A",), -1, .02)], rule)
        day7 = strength(state, "target")
        state = state.observe([Episode("demo", "probe", 8, 8, ("A", "Z"), 1)], rule)
        for day in range(9, 9+pulses):
            state = state.observe([Episode("demo", f"mix{day}", day, day,
                                           ("A", f"novel{day}"), -1, .05)], rule)
        return state, dict(day1=initial, day7=day7, z=strength(state, "probe"))

    def ask(state, gain):
        return state.read(("Z",), 25, cue="probe", multiplier=gain).probability

    w_state, w = advance(written)
    r_state, r = advance(restored)
    w["p"], r["p"] = ask(w_state, 1.), ask(r_state, 1.)
    # If the restored path erased Z completely, a zero denominator would
    # prevent this particular read adjustment. With the default settings
    # the new Z trace stays strictly positive.
    mimic = w["z"]/r["z"] if r["z"] else None
    return dict(written=w, restored=r, imitate_gain=mimic,
                imitate_p=ask(r_state, mimic) if mimic is not None else None)


def _read_calibration_bound():
    """Can the budget also detect a modest read shift on a known marker?

    Compare no drift with symmetric log-multiplier changes in the two
    arms. Only one positive trace contributes to each independent probe.
    This is a different test from the written-vs-restored comparison.
    """
    from math import log

    def binary_kl(p, q):
        return p * log(p/q) + (1-p) * log((1-p)/(1-q))

    gap, alpha, target, budget = .191, .05, .8, 320
    # logit = 3.6*x/(1+x). Its derivative in log(x) is at most 3.6/4.
    # The Bernoulli log-partition has curvature at most 1/4.
    cap = ((3.6/4) * (gap/2))**2 / 8
    needed = binary_kl(target, alpha)
    # Data processing: KL(power || alpha) <= budget * cap for power >= alpha.
    low, high = alpha, target
    for _ in range(50):
        mid = (low + high) / 2
        if binary_kl(mid, alpha) <= budget * cap:
            low = mid
        else:
            high = mid
    return dict(log_multiplier_gap=gap, alpha=alpha, target_power=target,
                per_response_kl_upper=cap, required_kl=needed,
                necessary_n=ceil(needed/cap), budget=budget, power_upper=high)


def _read_calibration_examples():
    """Fixed, directional drift checks. Each row specifies a different design."""
    from itertools import accumulate
    from math import exp

    def binomial(n, p):
        # Work outwards from the mode. At n=2919, starting at k=0
        # underflows, while converting the central binomial to float overflows.
        mode = int((n+1)*p)
        weight = [0.] * (n+1)
        weight[mode] = 1.
        odds = p / (1-p)
        for k in range(mode, n):
            weight[k+1] = weight[k] * (n-k) * odds / (k+1)
        for k in range(mode, 0, -1):
            weight[k-1] = weight[k] * k / ((n-k+1)*odds)
        total = fsum(weight)
        return [w/total for w in weight]

    def arm(n, mass, shift):
        marker = Memory("only", 0., 1., .8, mass)
        p = predict([marker], 0., cue="only", multiplier=exp(shift)).probability
        return binomial(n, p)

    def rates(n, a, b, *, copies=1, randomize=False):
        def reject(shift):
            left, right = arm(n, a, shift), arm(n, b, -shift)
            cdf = list(accumulate(right))

            def tail(x):
                if randomize:
                    # X-Y > 9, plus random rejection at equality.
                    return ((cdf[x-10] if x >= 10 else 0.) +
                            (.6299*right[x-9] if x >= 9 else 0.))
                # 51 X - 50 Y >= 4887 on the recorded counts.
                limit = (51*copies*x-4887)//(50*copies)
                return cdf[min(limit, n)] if limit >= 0 else 0.

            return fsum(px*tail(x) for x, px in enumerate(left))

        return dict(independent_per_arm=n, copies=copies, masses=[a, b],
                    false_positive=reject(0.), power=reject(.0955))

    return dict(matched=rates(2919, .6, .6), triplicated=rates(973, .6, .6, copies=3),
                unequal_randomized=rates(2914, .57112308, .63388608, randomize=True))


def transfer_demo():
    """Exact decision probabilities for two independent binomial arms."""
    from .dissociation import _cutoffs, _mass

    # The existing exact one-sided test is fixed at 1/40. The cut
    # arm should have MORE positive responses than the connected arm.
    critical, _ = _cutoffs(160)

    def decision(p, q):
        left, right = _mass(160, p), _mass(160, q)
        paired = fsum(left[:95]) * fsum(right[98:])
        separated = fsum(left[x]*right[y] for x in range(95) for y in range(98, 161)
                         if y >= critical[x+y])
        return dict(connected=p, cut=q, single=fsum(_mass(96, p)[:59]),
                    same_budget_single=fsum(_mass(320, p)[:189]), paired=paired,
                    paired_exact=separated)

    decisions = {}
    for mode in ("full", "direct", "fixed", "monotone", "append"):
        a, b = cue_transfer(mode=mode), cue_transfer(mode=mode, cut=True)
        decisions[mode] = decision(a["written"]["p"], b["written"]["p"])
        if mode == "full":
            example = a
            decisions["restore"] = decision(a["restored"]["p"], b["restored"]["p"])
    decisions["constant"] = decision(.60, .60)
    return dict(source="synthetic", probe_day=25, example=example,
                fixed_parameter_decisions=decisions,
                read_calibration=_read_calibration_bound(),
                calibration_examples=_read_calibration_examples())


def order_demo():
    """Swap availability, never event occurrence or within-batch input order."""
    from itertools import product

    levels = (0., .25, .4, .65, .9, 1.)
    bridges = (0., .2, .95)
    cues = ("A", "B", "C", "AB", "AC", "BC")
    totals = {}
    witness = None
    for mode in ("full", "direct", "fixed", "append"):
        rule = Rule(mode=mode)
        changes = remote = total = no_match = 0
        for w, h in product(levels, bridges):
            start = State("p").observe([
                Episode("p", "target", 0, 0, ("A",), 1, w),
                Episode("p", "bridge", 0, 0, ("A", "B"), 0, h),
            ], rule)
            for x, y, vx, vy in product(cues, cues, (-1, 1), (-1, 1)):
                external = "A" not in x+y
                total += 1
                no_match += external
                endpoints = []
                for dx, dy in ((1, 2), (2, 1)):
                    events = (Episode("p", "x", 0, dx, tuple(x), vx),
                              Episode("p", "y", 0, dy, tuple(y), vy))
                    first, second = events if dx < dy else events[::-1]
                    final = start.observe([first], rule).observe([second], rule)
                    endpoints.append(next(t.strength for t in final.traces
                                          if t.event.key == "target"))
                gap = abs(endpoints[0]-endpoints[1])
                if gap > 1e-12:
                    changes += 1
                    remote += external
                if (mode == "full" and external and
                        (witness is None or gap > witness["gap"])):
                    witness = dict(target=w, bridge=h, x=x, y=y, vx=vx, vy=vy,
                                   xy=endpoints[0], yx=endpoints[1], gap=gap)
        totals[mode] = dict(cells=total, changed=changes, indirect_cells=no_match,
                            indirect_changed=remote)
    return dict(source="synthetic", threshold=1e-12, counts=totals,
                largest_indirect=witness)


def _feedback_input(index):
    """One fixed block of 1,024 draws. No model output affects sampling."""
    state = 90707031
    draws = 0

    def advance():
        nonlocal state
        state = (1664525*state + 1013904223) % (2**32)
        return state

    for _ in range(1024*index):
        advance()

    def pick(n):
        nonlocal draws
        draws += 1
        return (advance()*n) // (2**32)

    def strength():
        return (.25, .6, .9)[pick(3)]

    def sign():
        return 2*pick(2)-1

    initial = []
    for i, cues in enumerate(("AB", "BE", "CF", "CD")):
        weight = strength()
        initial.append(Episode("p", f"h{i}", 0, 0, tuple(cues), sign(), weight))
    initial.append(Episode("p", "z", 0, 0, ("Z",), 1, .5))
    error = Episode("p", "X", 1, 1, ("A",), sign(), .9)
    plan = []
    for _ in range(6):
        u = (pick(2**32)+.5) / (2**32)
        cues = ("AB", "AC", "B", "C", "D", "BD", "CD")[pick(7)]
        plan.append((u, tuple(cues), strength(), pick(5) == 0, sign()))
    suffix = []
    for day in range(8, 16):
        pool = list("ABCDEF")
        cues = [pool.pop(pick(len(pool))) for _ in range(1+pick(2))]
        weight = strength()
        suffix.append(Episode("p", f"s{day}", day, day, tuple(sorted(cues)), sign(), weight))
    return initial, error, plan, suffix, draws


def _feedback_log(index, actor):
    initial, error, plan, suffix, draws = _feedback_input(index)
    # Clean history, mistaken attribution with live feedback, and the same
    # mistake with the clean arm's actions imposed as a negative control.
    logs = [initial.copy(), initial+[error], initial+[error]]
    paths = [replay("p", log, 1, actor) for log in logs]
    loss = [0., 0., 0.]
    changed = 0
    for day, (u, cues, w, flip, label) in enumerate(plan, 2):
        p = [s.read(("A",), day).probability for s in paths]
        actions = [1 if score >= u else -1 for score in p]
        actions[2] = actions[0]
        changed += actions[0] != actions[1]
        for a, action in enumerate(actions):
            loss[a] += (p[a] - (label+1)/2)**2
            event = Episode("p", f"m{day}", day, day, cues, -action if flip else action, w)
            logs[a].append(event)
            paths[a] = paths[a].observe([event], actor)

    return logs, suffix, dict(index=index, draws=draws, changed=changed, loss=loss)


def _feedback_pair(record, rule):
    """Replay observed events with a specified learner, keeping actions fixed."""
    logs, suffix, accounting = record
    paths = [replay("p", log, 7, rule, excluded=("X",)) for log in logs]
    def clean_control(day):
        return paths[0] == paths[2] and all(
            paths[0].read((key,), day) == paths[2].read((key,), day)
            for key in "ABCDEFZ"
        )

    control = clean_control(7.5)
    for event in suffix:
        paths = [s.observe([event], rule) for s in paths]
        control = clean_control(event.day+.5) and control
    gaps = {}
    for cue in "ABCDEFZ":
        p = [s.read((cue,), 16).probability for s in paths]
        gaps[cue] = abs(p[1]-p[0])
        control = control and p[0] == p[2]
    return dict(**accounting, control=control,
                peak=max(gaps[k] for k in "BCDEF"), remote=max(gaps["E"], gaps["F"]),
                isolated=gaps["Z"])


def _feedback_summary(records, mode, actor):
    """Can a prediction change later evidence that survives an exact correction?"""
    rule = Rule(mode=mode)
    rows = [_feedback_pair(record, rule) for record in records]
    failures = [row["index"] for row in rows if row["peak"] <= .01]
    return dict(source="synthetic", mode=mode, actor=actor, pairs=len(rows), failures=failures,
                above_threshold=len(rows)-len(failures),
                changed_actions=sum(r["changed"] for r in rows),
                affected_pairs=sum(r["changed"] > 0 for r in rows),
                mean_gap=fsum(r["peak"] for r in rows)/len(rows),
                remote_above_threshold=sum(r["remote"] > .01 for r in rows),
                isolated_max=max(r["isolated"] for r in rows),
                control_violations=sum(not r["control"] for r in rows),
                draws=sum(r["draws"] for r in rows),
                issued_brier=[fsum(r["loss"][i] for r in rows)/(6*len(rows))
                              for i in range(3)])


def feedback_demo():
    full_logs = [_feedback_log(i, Rule()) for i in range(48)]
    out = {"full": _feedback_summary(full_logs, "full", "full")}
    for mode in ("append", "direct", "fixed"):
        own = [_feedback_log(i, Rule(mode=mode)) for i in range(48)]
        out[mode] = _feedback_summary(own, mode, mode)
        # Past actions and issued scores belong to the actor, not the learner.
        out[mode]["on_full_actions"] = _feedback_summary(full_logs, mode, "full")
    return out


def boundary_demo():
    """Separate evidence for a cue from the strength of the original source."""
    target = Episode("p", "h", 0, 0, ("A", "Z"), 1, .25)
    history = [target] + [Episode("p", f"r{day}", day, day, ("A",), 1)
                          for day in range(1, 7)]
    paths = {}
    for mode in ("full", "append", "fixed", "monotone"):
        rows = []
        state = State("p")
        for event in history:
            state = state.observe([event], Rule(mode=mode))
            rows.append(dict(day=event.day, original=state.traces[0].strength,
                             common=state.read(("A",), event.day).probability,
                             unique=state.read(("Z",), event.day).probability))
        paths[mode] = rows
    pair = [Episode("p", "s", 1, 1, ("A", "B"), 1),
            Episode("p", "t", 1, 1, ("A", "C"), 1)]
    batch = []
    for w in (.4, nextafter(.4, 1.)):
        origin = State("p").observe([Episode("p", "h", 0, 0, ("A", "B"), 1, w)])
        batch.append(dict(before=w, drives=[origin.changes(e)[0].drive for e in pair],
                          magnitude=origin.observe(pair).traces[0].strength,
                          active=origin.observe(pair, Rule(batch_pool="active")).traces[0].strength))
    return dict(source="synthetic", histories=paths, simultaneous=batch)


def recovery_demo():
    """A candidate route out of the weak region and two ways to fool it."""
    candidate = Rule(mode="recovery")
    seed = Episode("p", "h", 0, 0, ("A",), 1, .25)
    copies = [Episode("p", str(day), 0, day, ("A",), 1) for day in range(1, 4)]
    def original(state):
        return next(t.strength for t in state.traces if t.event.key == "h")

    sequential = [original(replay("p", [seed, *copies], k, candidate)) for k in range(4)]
    joint = [Episode("p", e.key, 0, 1, ("A",), 1) for e in copies]
    simultaneous = original(replay("p", [seed, *joint], 1, candidate))

    def probe(mode, support):
        old = Episode("p", "h", 0, 0, tuple("ABCZ"), 1, .25)
        state = State("p").observe([old])
        history = []
        for day in range(7):
            if day:
                event = Episode("p", str(day), 0, day, tuple("ABC"), support)
                state = state.observe([event], Rule(mode=mode))
            # A fixed read day holds the age of each event constant.
            history.append(dict(available=day, original=original(state),
                                common=state.read(tuple("ABC"), 8).probability,
                                unique=state.read(("Z",), 8).probability))
        return history

    return dict(source="synthetic", sequential=sequential, simultaneous=simultaneous,
                aligned={m:probe(m, 1) for m in ("full", "append", "recovery", "no_rebound")},
                contrary=probe("recovery", -1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tests = parser.add_mutually_exclusive_group()
    parser.set_defaults(experiment=demonstration)
    for option, experiment in (("--factorial", factorial), ("--transfer", transfer_demo),
                               ("--order", order_demo), ("--feedback", feedback_demo),
                               ("--boundary", boundary_demo), ("--recovery", recovery_demo)):
        tests.add_argument(option, action="store_const", dest="experiment", const=experiment)
    result = parser.parse_args().experiment()
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
