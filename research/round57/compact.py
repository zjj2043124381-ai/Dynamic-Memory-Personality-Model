"""Exploratory R57 service implementation. No change to the fitted policy.

The window has only 20 possible (size, count) states. Prepare both signed
actions and both binary losses for each state, inside every measured call.
Never cache a student's history or a result between calls.
"""
from statistics import fmean

from dmpm import forward_memory as ref

ARMS = ("compact", "forward", "window")


def _original(arm):
    if arm not in ARMS:
        raise ValueError("unknown compact comparison")
    return "forward" if arm == "compact" else arm


def fit(data, arm="compact"):
    return ref.fit(data, _original(arm))


def subset(model, arm):
    return ref.subset(model, _original(arm))


def _plan(w, table):
    """Cache losses without using a label to select a decision."""
    baseline = (w**2, (1-w)**2)

    def option(d, fee):
        p = w + d * ref.STEP
        loss = (p**2, (1-p)**2)
        excess = tuple(x+fee-b for x, b in zip(loss, baseline))
        return p, d, fee, loss, excess

    free = option(0, 0.)
    veto = option(0, ref.PROBE)
    directions = []
    for d in (-1, 1):
        action = option(d, ref.PROBE + ref.MOVE)
        # Preserve rounding: the original admission bound adds the fees
        # after subtracting baseline loss, unlike a settled transaction.
        worst = max(x-b for x, b in zip(action[3], baseline)) + action[2]
        index = 1000 * (d > 0) + 100 * min(4, int(5*w))
        fallback = table["dir" + str(d)]
        cases = []
        for offset in (0, 1, 2, 3, 10, 11, 12, 13):
            estimates = table.get(str(index + offset), fallback)
            permit = all(gain - prob * size > ref.PROBE for gain, prob, size in estimates)
            cases.append(action if permit else veto)
        directions.append((worst, cases))
    return w, free, directions


def _prepare(model):
    return 4*model["mu"], [tuple(_plan((1+j)/(3+n), model["table"])
                                  for j in range(n+1)) for n in range(1, 6)]


def _stream(events, prepared, trace):
    prior, windows = prepared
    limit = ref.LIMIT + ref.EPS
    latest = {}
    balance = 0.
    total = hits = 0
    for n, (_, key, y) in enumerate(events):
        old = latest.get(key)
        if n:
            w, chosen, directions = windows[n-1 if n < 5 else 4][hits]
            groups = len(latest)
            if groups >= 3:
                pooled = (prior + total) / (4 + groups)
                p = pooled if old is None else .8*pooled + .2*old
                if p != w:
                    bound, cases = directions[p > w]
                    if balance + bound <= limit:
                        cell = 4*(old is not None) + 2*(n >= 9) + (abs(p-w) >= .1)
                        chosen = cases[cell]
            prediction, action, fee, losses_by_label, excess = chosen
            balance += excess[y]
            if balance > limit:
                raise ValueError("compact risk violation")
            yield (prediction, action, fee) if trace else losses_by_label[y]
        # R57 immediate feedback. Keep one value per group, but every write
        # contributes to the rolling window, including a repeated observation.
        total += y if old is None else y-old
        latest[key] = y
        hits += y
        if n >= 5:
            hits -= events[n-5][2]


def decisions(events, model):
    """One (forecast, signed action, fee) per prediction."""
    return _stream(events, _prepare(model), True)


def losses(rows, model, arm):
    if arm != "compact":
        return ref.losses(rows, model, _original(arm))
    prepared = _prepare(model)
    return [fmean(_stream(events, prepared, False)) for _, events in rows]


def check(rows, model):
    """Compare every path locally, returning only aggregate counts and status."""
    prepared = _prepare(model)
    count = 0
    for _, events in rows:
        expected = ref.run(events, model, "forward", True)
        for (p, d, fee), event in zip(_stream(events, prepared, True), expected, strict=True):
            if (p.hex(), d, fee.hex()) != (event.p.hex(), event.action, event.fee.hex()):
                raise ValueError("compact decision mismatch")
            count += 1
    actual = losses(rows, model, "compact")
    original = losses(rows, model, "forward")
    if any(x.hex() != y.hex() for x, y in zip(actual, original, strict=True)):
        raise ValueError("compact mean mismatch")
    return dict(people=len(rows), predictions=count, exact=True)


def measure(test, output):
    from research.round50 import cost
    from .cost import HERE, REG
    cost.measure(test, output, arms=ARMS, module="research.round57.compact",
                 parameters=subset, params_file=HERE/"lock.json", lock_id=REG)


def verify(bill, scores, meta, lock):
    from research.round50 import cost
    from .cost import REG
    return cost._verify(bill, scores, meta, lock, arms=ARMS, parameters=subset, lock_id=REG)


if __name__ == "__main__":
    import sys
    from research.round54.cost import worker
    if len(sys.argv) == 3:
        measure(*sys.argv[1:])
    else:
        worker(*sys.argv[1:], engine=sys.modules[__name__])
