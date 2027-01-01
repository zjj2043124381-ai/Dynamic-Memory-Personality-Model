"""R43. Group-causal forecasts from item difficulty and residual memory."""
from collections import deque
from math import isfinite

WARM = 10
GATE = ("raw", "uniform", "fixed", "adaptive", "q", "window")
ARMS = ("source", *GATE, "item", "ess", "section", "future", "first")
MIX = ("uniform", "fixed", "adaptive")
VALUE = ("future", "first")
GRID = (0., .125, .25, .5)


def priors(histories):
    """One frozen prior per item, or the corresponding part prior if unseen."""
    counts = [[1, 2] for _ in range(8)]
    seen = {}
    for h in histories:
        for _, part, items in h:
            for q, y in items:
                row = seen.setdefault(q, [part, 0, 0])
                if row[0] != part:
                    raise ValueError("inconsistent part")
                row[1] += y
                row[2] += 1
                counts[part][0] += y
                counts[part][1] += 1
    if not seen:
        raise ValueError("empty prior fit")
    parts = [a/n for a, n in counts]
    lookup = [None]*(max(seen)+1)
    for q, (p, a, n) in seen.items():
        lookup[q] = (a+20*parts[p])/(n+20)
    return dict(parts=parts, items=lookup)


def inputs(batch, fit):
    _, part, items = batch
    lookup, fallback = fit["items"], fit["parts"][part]
    return [lookup[i] if 0 <= i < len(lookup) and lookup[i] is not None else fallback
            for i, _ in items]


def issue(base, delta):
    return [min(.99, max(.01, b+delta)) for b in base]


def error(pred, items):
    return sum((x-y)**2 for x, (_, y) in zip(pred, items, strict=True))/len(items)


def residual(base, items):
    return sum(y-x for x, (_, y) in zip(base, items, strict=True))/len(items)


class Evidence:
    """Concentration and sum of means, both updated in constant expected time."""
    def __init__(self):
        self.n = self.squares = 0
        self.mass = self.total = 0.
        self.by_bundle = {}

    def add(self, bundle, z):
        m, old = self.by_bundle.get(bundle, (0, 0.))
        new = old+(z-old)/(m+1)
        self.by_bundle[bundle] = m+1, new
        self.mass += new-old
        self.total += z
        self.n += 1
        self.squares += 2*m+1

    def distinct(self):
        return self.mass/(len(self.by_bundle)+6)

    def effective(self):
        return self.n**2/self.squares if self.n else 0.

    def offset(self, p):
        if p == "source":
            return self.distinct()
        if p == "raw":
            return self.total/(self.n+6)
        if p == "ess":
            return self.total*self.n/(self.n*self.n+6*self.squares) if self.n else 0.
        raise ValueError("unknown evidence rule")


def q_update(q, z):
    return q+(z-q)*(.5 if abs(q-z) >= .30 else .125)


def cell(t, evidence, q):
    return (4*int(t >= 30)+2*int(5*evidence.n < 4*evidence.squares)
            +int(abs(q-evidence.distinct()) >= .12))


def fit_table(panel, fit, first=False):
    sums = [[0.]*len(GRID) for _ in range(8)]
    count = 0
    for h in panel:
        if len(h) <= WARM:
            raise ValueError("short route fit")
        count += 1
        memory, q = Evidence(), 0.
        for t, batch in enumerate(h):
            bundle, _, items = batch
            base = inputs(batch, fit)
            if t >= WARM:
                if (t-WARM) % 4 == 0:
                    k = cell(t, memory, q)
                if not first or (t-WARM) % 4 == 0:
                    p = memory.distinct()
                    offers = [issue(base, p+w*(q-p)) for w in GRID]
                    for i, pred in enumerate(offers):
                        sums[k][i] += error(pred, items)/(len(h)-WARM)
            z = residual(base, items)
            memory.add(bundle, z)
            q = q_update(q, z)
    if not count:
        raise ValueError("empty route fit")
    return [GRID[min(range(len(GRID)), key=row.__getitem__)] for row in sums]


def mix(values, arm, risks):
    if arm == "uniform":
        return sum(values)/4
    if arm == "fixed":
        a, b, c, d = values
        return .4*a+.3*b+.1*c+.2*d
    weights = [1/(.025+r)**2 for r in risks]
    return sum(w*v for w, v in zip(weights, values))/sum(weights)


def score(h, arm, fit, *, delay=0, trace=None):
    """Return one account loss. Released feedback alone advances the memory."""
    if arm not in ARMS or len(h) <= WARM or delay not in (0, 1):
        raise ValueError("invalid rollout")
    if arm in VALUE:
        table = fit.get("table", ())
        if len(table) != 8 or any(not isfinite(x) or x not in GRID for x in table):
            raise ValueError("invalid routing table")
    combined = arm in MIX
    adaptive = arm == "adaptive"
    use_window = combined or arm == "window"
    use_section = combined or arm == "section"
    use_q = combined or arm == "q" or arm in VALUE
    memory = Evidence() if arm in ("source", "ess", *VALUE) else None
    q = total = running = loss = weight = 0.
    count = 0
    sections = [[0., 0], [0., 0]]
    risks = [.25]*4
    window = deque()
    pending = None
    key = -1
    for t, batch in enumerate(h):
        bundle, part, items = batch
        base = inputs(batch, fit)
        idx = int(part > 4)
        if t >= WARM or adaptive or trace is not None:
            if combined:
                a, b = sections[idx]
                values = (total/(count+6), a/(b+6), q, running/(len(window)+2))
                delta = mix(values, arm, risks)
                if adaptive:
                    alternatives = [issue(base, v) for v in values]
            elif arm == "item":
                delta = 0.
            elif arm == "section":
                a, b = sections[idx]
                delta = a/(b+6)
            elif arm == "q":
                delta = q
            elif arm == "window":
                delta = running/(len(window)+2)
            elif arm == "raw":
                delta = total/(count+6)
            elif arm in VALUE:
                if t >= WARM and (t-WARM) % 4 == 0:
                    key = cell(t, memory, q)
                    weight = table[key]
                d = memory.distinct()
                delta = d+weight*(q-d)
            else:
                delta = memory.offset(arm)
            pred = issue(base, delta)
            if t >= WARM:
                err = error(pred, items)
                loss += err
                if trace is not None:
                    trace.append((tuple(pred), err, delta, key, weight))
        if arm == "item":
            continue
        z = residual(base, items)
        losses = [error(x, items) for x in alternatives] if adaptive else None
        if delay:
            old, pending = pending, (bundle, idx, z, losses)
            if old is None:
                continue
            bundle, idx, z, losses = old
        if memory is not None:
            memory.add(bundle, z)
        if combined or arm == "raw":
            total += z
            count += 1
        if use_q:
            q = q_update(q, z)
        if use_window:
            if len(window) == 8:
                running -= window.popleft()
            window.append(z)
            running += z
        if use_section:
            sections[idx][0] += z
            sections[idx][1] += 1
        if adaptive:
            for i, e in enumerate(losses):
                risks[i] += (e-risks[i])/8
    return loss/(len(h)-WARM)
