"""R79 independent sequence and valuation oracle. Synthetic/claim limits apply.

The policy and the oracle share the simulated inputs, statistical design,
and fitted table. Reconstruct every receipt from its original timestamps,
compute Brier differences from squared integers, and simulate the choices
without the policy's generator. Rebuild the training histograms and check
the empirical Q iteration. No per-person output is published.
"""
from collections import Counter, defaultdict
from math import fsum, isclose
from . import options as o


def price(e, y):
    target = 1000*y
    return (e.q-target)**2-(e.q+20*e.sign-target)**2


def inspect(case, dedupe=True):
    raw = [price(e, y) for e, y in zip(case.inputs, case.labels, strict=True)]
    visible = []
    for i, e in enumerate(case.inputs):
        arrived = sorted((a.tick+a.lag, j) for j, a in enumerate(case.inputs[:i])
                         if a.lag is not None and a.tick+a.lag <= e.tick)
        first = {}
        for t, j in arrived:
            source = case.inputs[j].source if dedupe else j
            first.setdefault(source, (t, j))
        seen = list(first.values())
        net = sum(raw[j]-200 for t, j in seen[-4:])
        age = e.tick - (seen[-1][0] if seen else -1)
        key = (case.short, e.sign, min(3, len(first)), int(net > 0), int(age >= 4), int(i > 7))
        visible.append((key, net, tuple(j for t, j in arrived)))
    return raw, visible


def label(raw, i, ahead, previous):
    """Counterfactual options with explicit states and no future imputation."""
    def score(actions):
        enabled = previous
        total = 0
        for active, r in zip(actions, raw[i:i+ahead+1]):
            if active:
                total += r-200-(0 if enabled else 100)
            enabled = active
        return total
    return score([True]*5), 0, score([False]+[True]*4)


def check(model, case, choices, penalty, *, dedupe=True):
    raw, history = inspect(case, dedupe)
    table, q = model
    o.require(type(case.total) is int and case.total >= max(1, len(raw)))
    for name, acts in choices.items():
        o.require(name in o.ARMS and len(acts) == len(raw))
        fees = 0
        flags = []
        for i, ((state, adv, seen), decision) in enumerate(zip(history, acts, strict=True)):
            debt = max(0, fees-sum(raw[j] for j in seen if flags[j]))
            net = sum(raw[j]-200-100*(j == 0 or not flags[j-1]) for j in seen if flags[j])
            resolved = max(0, -net)
            last = bool(i and flags[-1])
            valid = (state, last) in q
            if not i or name == "always":
                enabled = True
            elif name == "fixed":
                enabled = not i%2
            elif name == "window":
                enabled = adv > (0 if last else 100)
            elif name == "first_stop" or not valid:
                enabled = False
            elif name == "q":
                a, b = q[state, last]
                enabled = b > a
            else:
                h = {"two":2, "myopic":0}.get(name, 4)
                a, _, later = table[state, last, h]
                if name in ("debt", "settled"):
                    enabled = 0 < (resolved if name == "settled" else debt) <= a[0]
                else:
                    enabled = a[0]-penalty*a[2] > max(later[0]-penalty*later[2], 0)
            start = enabled and not last
            o.require(tuple(decision) == (enabled, debt, start, valid, resolved))
            fees += 200*enabled+100*start
            flags.append(enabled)
        o.require(sum(a*b for a, b in zip(raw, flags))-fees == o.total(case, acts))
    return raw, history


def check_fit(train, model, *, dedupe=True):
    samples = defaultdict(list)
    links = defaultdict(list)
    for c in train:
        raw, history = inspect(c, dedupe)
        for i in range(1, len(raw)):
            state = history[i][0]
            links[state].append(history[i+1][0] if i+1 < len(raw) else None)
            for last in (False, True):
                for h in (0, 2, 4):
                    samples[state, last, h].append(label(raw, i, h, last))
    table, q = model
    o.require(table.keys() == samples.keys())
    for k, rows in samples.items():
        for val, dist in zip(zip(*rows), table[k], strict=True):
            avg, probability, harm, hist = dist
            n = len(rows)
            o.require(avg == sum(val)/n and probability == sum(x < 0 for x in val)/n)
            o.require(harm == -sum(min(0, x) for x in val)/n)
            bins = Counter(sum(x >= b for b in o.BINS) for x in val)
            o.require(tuple(bins[i] for i in range(11)) == hist)
    # Q targets include terminal observations with zero continuation.
    # This aggregation intentionally uses a different reduction order.
    estimates = {(state, last):(0., 0.) for state in links for last in (False, True)}
    for _ in range(40):
        scores = {key:max(v) for key, v in estimates.items()}
        for s, future in links.items():
            off, on = (fsum(scores.get((j,b), 0.) for j in future)*.9/len(future)
                       for b in (False, True))
            for last in (False, True):
                estimates[s, last] = off, table[s, last, 0][0][0]+on
    o.require(set(q) == set(estimates))
    for key, pair in q.items():
        o.require(all(isclose(x,y,abs_tol=1.e-7,rel_tol=1.e-11)
                      for x,y in zip(pair, estimates[key], strict=True)))
    return True
