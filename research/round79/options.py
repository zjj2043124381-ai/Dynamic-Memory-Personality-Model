"""R79. Synthetic and development-only projected history opportunity clocks.

All probabilities are quantized in thousandths before proposing moves.
FEE and START are assumed costs in micro-Brier, never hardware prices.
A loss arrives on the declared feedback clock, not at forecast issuance.
The static payoff of a read can be scored on all logged outcomes here
because no action affects later labels, requests or observation. This is
not an assumption justified for deployed learning interventions.
"""
from collections import Counter, defaultdict
from random import Random
from typing import NamedTuple

DEV = tuple(range(79001, 79013))
FRESH = tuple(range(79071, 79101))
TRAIN, CAL, CHECK = DEV[:8], DEV[8:10], DEV[10:]
REGIMES = ("stable", "shift", "return", "shock", "null", "opposed")
HORIZONS = (0, 2, 4)
ARMS = ("value", "myopic", "two", "debt", "settled", "q", "window", "always", "fixed", "first_stop")
PENALTIES = (0, .10, .25)
FEE, START, DOSE = 200, 100, 20
BINS = (-64000, -32000, -16000, -8000, 0, 1, 8001, 16001, 32001, 64001)


class Query(NamedTuple):
    tick: int
    q: int
    sign: int
    source: int
    lag: int | None


class Case(NamedTuple):
    short: bool
    inputs: tuple
    labels: tuple
    total: int                 # for scoring only, includes ineligible queries
    regime: str


class Visible(NamedTuple):
    state: tuple
    window: int
    arrivals: tuple


def require(ok):
    if not ok:
        raise ValueError("invalid R79 trajectory")


def gain(e, y):
    """Brier(reference)-Brier(read) in exact millionths."""
    require(type(y) is int and y in (0, 1))
    move = DOSE*e.sign
    return move*(2*(1000*y-e.q)-move)


def panel(seed):
    """Matched shifts and reporting lags. No data-dependent stopping.

    The simulator draws an unobserved stopping clock. Duplicated origins
    replay the same query and answer, never another independent innovation.
    """
    require(type(seed) is int and seed in DEV+FRESH)
    for regime in REGIMES:
        for i in range(12):
            rng = Random(f"R79-signals-{seed}-{i}")
            short = i%2 == 0
            length = rng.choice((1, 3, 6, 14, 27, 49)) if short else rng.choice((18, 35, 57, 80))
            switch = rng.randrange(5, 14)
            size = .16 if not short else .08
            labels = Random(f"R79-gold-{seed}-{i}")
            noise = Random(f"R79-reporting-{seed}-{i}")
            inputs, y = [], []
            for t in range(length):
                replicate = t > 0 and noise.random() < (0.45 if i%3 == 0 else .08)
                lag = noise.choice((1, 2, 5, 7, None)) if i%3 else noise.choice((1, 2))
                if replicate:
                    inputs.append(inputs[-1]._replace(tick=t, lag=lag))
                    y.append(y[-1])
                    continue
                q = rng.choice((240, 420, 580, 760))
                sign = rng.choice((-1, 1))
                positive = dict(stable=True, opposed=False, shift=t < switch,
                                shock=not switch <= t < switch+2,
                                **{"return":not switch <= t < 2*switch}).get(regime)
                effect = 0 if positive is None else size if positive else -size
                inputs.append(Query(t, q, sign, t, lag))
                y.append(int(labels.random() < q/1000+effect*sign))
            yield Case(short, tuple(inputs), tuple(y), length, regime)


def clocks(case, *, dedupe=True):
    """Only matured labels are dereferenced. Each origin votes at most once.

    All receipts affect the actual historical balance if acted upon.
    For belief, keep the first reported instance at each registered source.
    An anonymous educational alias may group distinct questions.
    """
    known = set()
    receipts = defaultdict(list)
    recent = []
    evidence_tick = -1
    last = -1
    for i, e in enumerate(case.inputs):
        require(type(e.tick) is int and e.tick > last and type(e.q) is int and
                DOSE <= e.q <= 1000-DOSE and type(e.sign) is int and e.sign in (-1, 1)
                and type(e.source) is int and e.source >= 0
                and (e.lag is None or (type(e.lag) is int and e.lag >= 1)))
        received = []
        for t in range(last+1, e.tick+1):
            for j, previous in receipts.pop(t, ()):
                v = gain(previous, case.labels[j])
                received.append((j, v))
                origin = previous.source if dedupe else j
                if origin not in known:
                    known.add(origin)
                    recent = (recent + [v-FEE])[-4:]
                    evidence_tick = t
        support = min(len(known), 3)
        trend = sum(recent)
        state = (case.short, e.sign, support, int(trend > 0), int(e.tick-evidence_tick > 3),
                 int(i >= 8))
        yield Visible(state, trend, tuple(received))
        last = e.tick
        if e.lag is not None:
            receipts[e.tick+e.lag].append((i, e))


def outcome(rewards, i, h, previous):
    """Unobserved opportunities beyond the end contribute zero, not exclusion."""
    part = rewards[i:i+h+1]
    on = sum(part)-FEE*len(part)-START*(not previous)
    later = sum(part[1:])-FEE*(len(part)-1)-START if len(part) > 1 else 0
    return on, 0, later


def _stats(values):
    """Mean, downside probability, downside mass and full discrete histogram."""
    from bisect import bisect_right
    n = len(values)
    loss = [-g for g in values if g < 0]
    hist = [0]*(len(BINS)+1)
    for g in values:
        hist[bisect_right(BINS, g)] += 1
    return (sum(values)/n, len(loss)/n, sum(loss)/n, tuple(hist))


def dataset(cases, *, dedupe=True):
    # Supervision explicitly separated from online predictors.
    costs = defaultdict(list)
    transitions = defaultdict(Counter)
    for case in cases:
        states = [x.state for x in clocks(case, dedupe=dedupe)]
        pay = tuple(gain(e, y) for e, y in zip(case.inputs, case.labels, strict=True))
        for i in range(1, len(states)):
            s = states[i]
            costs[s].append(pay[i:i+5])
            if i+1 < len(states):
                transitions[s][states[i+1]] += 1
    return costs, transitions


def fit(cases, *, dedupe=True):
    observed, transitions = dataset(cases, dedupe=dedupe)
    require(observed)
    table = {}
    for state, samples in observed.items():
        for prior in (False, True):
            for h in HORIZONS:
                choices = [outcome(path, 0, h, prior) for path in samples]
                table[state, prior, h] = tuple(_stats(x) for x in zip(*choices, strict=True))
    # Finite empirical state transitions, terminal mass implicit. Both
    # actions receive full feedback. Previous enabled status affects entry.
    v = {(s, last):0. for s in observed for last in (False, True)}
    for _ in range(40):
        values = {}
        for s, samples in observed.items():
            follow = [sum(n*v[next_state, enabled] for next_state, n in transitions[s].items())
                      *.9/len(samples) for enabled in (False, True)]
            for last in (False, True):
                reward = table[s, last, 0][0][0]
                values[s, last] = (follow[0], reward+follow[1])
        v = {key:max(x) for key, x in values.items()}
    return table, values


def decide(model, name, visible, previous, debt, i, penalty):
    """No future length, label, seed or regime is an argument."""
    if i == 0:
        return True
    if name == "first_stop":
        return False
    if name == "always":
        return True
    if name == "fixed":
        return i%2 == 0
    if name == "window":
        return visible.window > START*(not previous)
    table, q = model
    key = visible.state, previous
    if key not in q:
        return False
    if name == "q":
        return q[key][1] > q[key][0]
    h = 0 if name == "myopic" else 2 if name == "two" else 4
    on, _, later = table[*key, h]
    if name in ("debt", "settled"):
        return debt > 0 and on[0] >= debt
    utility = on[0]-penalty*on[2]
    return utility > max(0., later[0]-penalty*later[2])


class Decision(NamedTuple):
    enabled: bool
    debt: int        # realized deficit from received labels and all incurred fees
    start: bool
    supported: bool
    settled_debt: int   # includes fees ONLY from resolved, previously active slots


def run(case, model, name, penalty=0., *, dedupe=True):
    require(name in ARMS and penalty in PENALTIES)
    decisions = []
    balance = settled = 0
    previous = False
    for i, visible in enumerate(clocks(case, dedupe=dedupe)):
        for j, g in visible.arrivals:
            if decisions[j].enabled:
                balance += g
                settled += g-FEE-START*decisions[j].start
        debt = max(0, -balance)
        target = max(0, -settled) if name == "settled" else debt
        enabled = decide(model, name, visible, previous, target, i, penalty)
        start = enabled and not previous
        item = Decision(enabled, debt, start, (visible.state, previous) in model[1], max(0, -settled))
        decisions.append(item)
        if enabled:
            balance -= FEE+START*start
        previous = enabled
        yield item


def total(case, decisions, price=1):
    return sum(gain(e, y)-price*(FEE+START*a.start) for e, y, a in
               zip(case.inputs, case.labels, decisions, strict=True) if a.enabled)


def calibrate(model, held, *, dedupe=True):
    """Predeclared calibration on independent streams. No test adaptation."""
    def objective(weight):
        values = sorted(total(c, run(c, model, "value", weight, dedupe=dedupe))/c.total
                        for c in held)
        k = (len(values)+19)//20
        return sum(values)/len(values)+.15*sum(values[:k])/k
    require(held)
    return max(PENALTIES, key=objective)
