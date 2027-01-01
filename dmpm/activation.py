"""R38. Predictable conditional mixtures with an account-local loss allowance."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import exp, isfinite

from .recovery_forecast import ARMS, SCALE, Forecast, frequency

FITTED = ("guarded", "threshold", "conditional", "static")
POLICIES = (*FITTED, "hedge", *ARMS)
GRID = tuple(w for w in product(range(11), repeat=4) if sum(w) == 10)
LIMIT = .04
PRICE = .0005
WARM = 10


def features(model, t):
    """Both possible cue forecasts, before seeing any event at time t."""
    x = model._experts(0)
    full, q, short, _ = x
    key = (8 * (t >= 30) + 4 * (abs(short-full) >= 2000)
           + 2 * ((q-full)*(short-full) > 0) + (full <= 2500 or full >= 7500))
    return key, (x, [full, q, short, frequency(model.context[1])])


def mix(x, w):
    return sum(a*b for a, b in zip(x, w)) / (10*SCALE)


def batch_loss(p, batch):
    return sum((p[c]-y)**2 for c, y in batch) / len(batch)


def safe_fraction(base, advice, spent):
    """Choose using neither the observed cue mix nor the batch outcomes."""
    if not isfinite(spent) or spent > LIMIT + 1e-12:
        raise ValueError("invalid excess ledger")
    for f in (1., .5, .25, .125):
        if all((a+f*(b-a)-y)**2-(a-y)**2 <= LIMIT-spent
               for a, b in zip(base, advice, strict=True) for y in (0, 1)):
            return f
    return 0.


@dataclass(frozen=True)
class Table:
    default: tuple
    weights: tuple
    gains: tuple
    mass: tuple


def fit(accounts, *, static_only=False):
    """One pass. For simplex weights Brier is a quadratic in expert errors."""
    import numpy as np

    if not accounts:
        raise ValueError("empty training sample")
    grams = np.zeros((16, 4, 4))
    mass = np.zeros(16)
    for history in accounts:
        if len(history) <= WARM:
            raise ValueError("unscoreable training account")
        m = Forecast("uniform")
        for t, batch in enumerate(history):
            if t >= WARM:
                k, pair = features(m, t)
                if static_only:
                    k = 0
                mass[k] += 1 / (len(history)-WARM)
                scale = 1 / ((len(history)-WARM) * len(batch) * SCALE**2)
                for cue, y in batch:
                    err = [p-SCALE*y for p in pair[cue]]
                    grams[k] += np.outer(err, err) * scale
            m.update(batch)
    if not np.isclose(mass.sum(), len(accounts)):
        raise ValueError("training weights")
    w = np.array(GRID, dtype=float) / 10
    values = np.einsum("gi,kij,gj->kg", w, grams, w)
    avg = values.sum(axis=0) / len(accounts)

    def best(row):
        # Resolve numerical ties at the scale of Gram accumulation.
        return int(np.flatnonzero(row <= row.min()+1e-12)[0])

    j = best(avg)
    if static_only:
        return Table(GRID[j], (), (), ())
    risks = (values + 25*avg) / (mass[:, None]+25)
    idx = [best(row) for row in risks]
    return Table(GRID[j], tuple(GRID[i] for i in idx),
                 tuple(float(row[j]-row[i]) for row, i in zip(risks, idx)),
                 tuple(map(float, mass)))


def replay(history, policy, table=None, *, trace=None):
    """One complete account. Optional trace is for offline diagnostics only."""
    if policy not in POLICIES or (policy in FITTED and table is None):
        raise ValueError("unknown arm or missing development fit")
    if len(history) <= WARM:
        raise ValueError("insufficient prefix")
    m = Forecast(policy if policy in ARMS else "uniform")
    errors = [0.] * 4
    loss = spent = peak = 0.
    requested = blocked = attenuated = 0
    for t, batch in enumerate(history):
        if not batch:
            raise ValueError("empty batch")
        if policy == "hedge":
            # Even prefix losses enter the next mixture. Subtract the minimum
            # for stability on long histories.
            _, pair = features(m, t)
            low = min(errors)
            w = [exp(-2*(v-low)) for v in errors]
            p = [sum(a*b for a, b in zip(x, w))/(SCALE*sum(w)) for x in pair]
            for i in range(4):
                errors[i] += sum((pair[c][i]/SCALE-y)**2 for c, y in batch)/len(batch)
        if t >= WARM:
            if policy in FITTED:
                k, pair = features(m, t)
                base = [mix(x, table.default) for x in pair]
                p = base
                f = 0.
                if policy != "static":
                    ask = policy == "conditional" or table.gains[k] >= PRICE
                    if ask:
                        requested += 1
                        advice = [mix(x, table.weights[k]) for x in pair]
                        f = safe_fraction(base, advice, spent) if policy == "guarded" else 1.
                        blocked += f == 0
                        attenuated += 0 < f < 1
                        p = [a+f*(b-a) for a, b in zip(base, advice)]
                    if trace is not None:
                        alt = [mix(x, table.weights[k]) for x in pair]
                        trace.append((k, ask, f, batch_loss(base, batch) -
                                      batch_loss(alt, batch), tuple(p)))
                if policy == "guarded":
                    spent += batch_loss(p, batch) - batch_loss(base, batch)
                    peak = max(spent, peak)
                    if peak > LIMIT+1e-12:
                        raise ArithmeticError("pathwise loss guard failed")
            elif policy in ARMS:
                p = {c: m.predict(c)/SCALE for c, _ in batch}
            loss += batch_loss(p, batch)
        m.update(batch)
    n = len(history)-WARM
    return [n, loss/n, requested, blocked, attenuated, peak]
