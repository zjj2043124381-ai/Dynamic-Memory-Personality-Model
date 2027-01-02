"""Exact R68 three-anchor certificates. Diagnostic only. PARTIAL / BLOCKED.

Question and quantifiers
------------------------
Fix an entire finite sequence of visible queries. Their three anchor forecasts
are independent of all target labels. Can one choose a probability path,
knowing these keys but never the labels, that for EVERY binary response path
has cumulative excess Brier <= B=1/125 against EVERY anchor at EVERY prefix?
This relaxes online deployment by revealing all keys and the horizon. It is
stronger than checking a recorded label path. Neither alternative is scored
here. Different occurrences of an alias may receive different probabilities.

Proof
-----
For proposal p and anchor a, max over y in {0,1} of the excess is
g(p,a) = max(p^2-a^2, (1-p)^2-(1-a)^2) >= 0. Labels can maximize each
summand independently for a given anchor. Thus the exact condition is
max_j sum_t g(p_t,a_tj) <= B. The maximizing labels need not be the same
for different anchors. Nonnegativity covers all prefixes.

For a single step the extremes l,h dominate the middle. Their equalizer is
z=(l^2+2h-h^2)/2, in [l,h]. Write b_t=max_j g(z_t,a_tj). Either max b_t>B
or sum b_t>3B rules out every solution. If the z path fits each of the
three accounts, it witnesses feasibility.

For any fixed nonnegative weights with sum 1, the weighted sum of the three
account totals is at most their maximum. Minimize that weighted sum over
the free p_t independently per step. Sort the anchors l <= m <= h and move
their weights u,v,w WITH them, keeping the original account weights fixed
over time. On [l,m] the derivative is 2(p-v-w), on [m,h] it is 2(p-w).
Outside [l,h] projection onto this interval cannot raise loss. Convexity
gives the unique minimizer clip(median(m,w,1-u),l,h), valid also for zero
weights and ties. Weighted cost > B at these minimizers is a certificate
of impossibility. Any path with all three costs <= B is a witness of
feasibility, including EXACT equality. Every bound is tested by integer
cross-products. Search only finds witnesses. No grid density, convergence
assumption or strong duality is needed. Search exhaustion returns unknown.

Indistinguishable futures
-------------------------
The same first triple (.496,.504,.500) can be followed by (.800,.786,.784)
or (.786,.800,.784). Both paths are feasible offline at predictions
(.496,.786) or (.504,.786), respectively. No causal readout can always
serve both. If its first p >= .5, give it the first future, else the
second. The anchor ending at .8 already consumed >= .003984. At step two
weight this anchor by .8 and the one ending at .784 by .2. Their minimum
weighted debit at that step is .0050688, attained at p=.8. Total weighted
cost >= .8 * .003984 + .0050688 = .008256 > B. This argument uses just
two possible next keys. For unbounded horizons, repeating a nonconstant
triple with b>0 more than 3B/b times violates the sum bound.

Anchor access
-------------
Without a certified bound on a skipped reference, even one query can
force excess >= .2499. An unseen q in [.01,.99] permits the pair
(q,y)=(.01,0) or (.99,1), so the cost is at least
max(p^2,(1-p)^2) - .0001 >= .2499. This is an information bound, not a
runtime bound. Trusted intervals can replace exact reads, but constructing
and maintaining those intervals must also be costed.

The supplementary readout is causal and may decline to certify a step.
It is not a registered arm. It neither predicts with hindsight nor converts
abstention into a performance credit. No timing or test-label input.
"""
from collections import Counter
from fractions import Fraction as F
from math import isfinite, isqrt, lcm
from typing import NamedTuple

from . import reserve


B = F(1, 125)
MAX_BITS = 14
ROW_LIMIT = 1700
TOTAL_CELLS = 3_000_000
GRID = 1 << 36


class Proof(NamedTuple):
    verdict: str
    method: str
    weights: tuple = ()
    cells: int = 0


def _triplet(row):
    q = tuple(row)
    if len(q) != 3 or any(type(x) not in (float, int, F) or not isfinite(x)
                          or not 0 <= x <= 1 for x in q):
        raise ValueError("expected three probabilities")
    return q


def _scale(path):
    d = 1 << MAX_BITS
    ratios = []
    for query in path:
        row = [p.as_integer_ratio() for p in _triplet(query)]
        ratios.append(row)
        for _, denominator in row:
            d = lcm(d, denominator)
            if d.bit_length() > 2048:
                raise ValueError("excessive denominator size")
    if not ratios:
        raise ValueError("empty query sequence")
    return [tuple(n*(d//k) for n, k in row) for row in ratios], d


def _risk(p, a, d):
    return (p-a)*(p+a if p >= a else p+a-2*d)


def _quick(rows, d):
    """Three cheap exact tests. The equalizer denominator is 2*d^2."""
    total = [0, 0, 0]
    unit = 4*d**4
    summed = 0
    for row in rows:
        lo, hi = min(row), max(row)
        z = lo*lo+hi*(2*d-hi)
        b = z*z-4*d*d*lo*lo
        if 125*b > unit:
            return Proof("impossible", "one_step")
        summed += b
        if 125*summed > 3*unit:
            return Proof("impossible", "sum_bound")
        for i, q in enumerate(row):
            total[i] += _risk(z, 2*d*q, 2*d*d)
    if 125*max(total) <= unit:
        return Proof("feasible", "equalizer")
    return None


def _point(row, order, weights, step):
    i, j, k = order
    lo = weights[k]*step
    hi = (weights[k]+weights[j])*step
    return min(row[k], max(row[i], min(hi, max(lo, row[j]))))


def _grid(bits, center):
    size = 1 << bits
    if center is None:
        x1, x2, y1, y2 = 0, size, 0, size
    else:
        a, b = 2*center[0], 2*center[1]
        x1, x2, y1, y2 = max(0, a-5), min(size, a+5), max(0, b-5), min(size, b+5)
    for x in range(x1, x2+1):
        for y in range(y1, min(size-x, y2)+1):
            yield (x, y, size-x-y)


def certify(path, *, cells=TOTAL_CELLS):
    """Return a checkable witness or unknown. Path contains anchor triples only.

    At most 1700 weight proposals per pupil. Identical triples share exact
    contributions. A cell charges one distinct triple at one weight.
    """
    if type(cells) is not int or cells < 0:
        raise ValueError("invalid work limit")
    rows, d = _scale(path)
    result = _quick(rows, d)
    if result is not None:
        return result
    grouped = [(row, sorted(range(3), key=row.__getitem__), count)
               for row, count in Counter(rows).items()]
    used = attempts = 0
    center = None
    for bits in range(5, MAX_BITS+1):
        step = d >> bits
        best = -1
        for weights in _grid(bits, center):
            if attempts >= ROW_LIMIT or used+len(grouped) > cells:
                return Proof("unknown", "work_limit", cells=used)
            attempts += 1
            used += len(grouped)
            cost = [0, 0, 0]
            for row, order, n in grouped:
                p = _point(row, order, weights, step)
                for i, q in enumerate(row):
                    cost[i] += n*_risk(p, q, d)
            if 125*max(cost) <= d*d:
                return Proof("feasible", "simplex", weights, used)
            lower = sum(x*y for x, y in zip(cost, weights))
            if 125*lower > (d*d << bits):
                return Proof("impossible", "simplex", weights, used)
            if lower > best:
                best, center = lower, weights
    return Proof("unknown", "resolution_limit", cells=used)


def _direct(p, q):
    return max((p-y)**2-(q-y)**2 for y in (0, 1))


def _enumerate(row, weights):
    """Independent verification by breakpoints, without sorting-weight formula.

    Between distinct breakpoints the minimizer is the total weight strictly
    above the current interval. Check all such values and the knots exactly.
    """
    knots = sorted({F(0), F(1), *row})
    candidates = set(knots)
    for lo, hi in zip(knots, knots[1:]):
        mid = (lo+hi)/2
        root = sum((w for q, w in zip(row, weights) if q > mid), F(0))
        if lo < root < hi:
            candidates.add(root)
    return min(candidates, key=lambda p: sum(w*_direct(p, q) for w, q in zip(weights, row)))


def verify(path, result):
    """Independently verify a decisive witness with rational arithmetic.

    Unknown is not a proof. Malformed and unsupported claims return False.
    """
    rows = [tuple(map(F, _triplet(r))) for r in path]
    if not rows or result.verdict not in ("impossible", "feasible"):
        return False
    if result.method == "simplex":
        w = result.weights
        if len(w) != 3 or any(type(x) is not int or x < 0 for x in w) or not sum(w):
            return False
        weights = [F(x, sum(w)) for x in w]
        ps = [_enumerate(row, weights) for row in rows]
    else:
        if result.weights or result.method not in ("one_step", "sum_bound", "equalizer"):
            return False
        ps = [(1+min(q)**2-(1-max(q))**2)/2 for q in rows]
    risks = [[_direct(p, q) for q in row] for p, row in zip(ps, rows)]
    sums = list(map(sum, zip(*risks)))
    if result.verdict == "feasible":
        return result.method in ("equalizer", "simplex") and max(sums) <= B
    if result.method == "one_step":
        return max(map(max, risks)) > B
    if result.method == "sum_bound":
        return sum(map(max, risks)) > 3*B
    if result.method == "simplex":
        return sum(w*cost for w, cost in zip(weights, sums)) > B
    return False


def causal_step(anchors, balances):
    """Serve one query using the current triple and remaining balances."""
    row = _triplet(anchors)
    return envelope_step(row, row, balances)


def envelope_step(lower, upper, balances):
    """Conservative current-step readout with certified anchor intervals.

    For any q in [l,h] and remaining budget r, both possible labels are
    covered iff 1-sqrt((1-h)^2+r) <= p <= sqrt(l^2+r). Intersect inward-
    rounded intervals on a binary grid. Recompute each debit exactly at
    the emitted float, taking the worst endpoint. None is a refusal to
    certify for this state and grid, not a universal impossibility result.
    """
    lower, upper = _triplet(lower), _triplet(upper)
    if any(type(q) not in (int, float) for q in lower+upper):
        raise ValueError("binary64 readout requires floats")
    if any(l > h for l, h in zip(lower, upper)):
        raise ValueError("invalid interval")
    if len(balances) != 3 or any(type(x) is not int or not 0 <= x <= reserve.BUDGET
                                 for x in balances):
        raise ValueError("invalid accounts")
    if min(lower) == max(upper):
        return lower[0], tuple(balances)

    def radius(a, d, ticks):
        return isqrt(GRID**2*(a*a*reserve.SCALE + ticks*d*d)//(d*d*reserve.SCALE))

    lo, hi = 0, GRID
    for l, h, ticks in zip(lower, upper, balances):
        a, d = h.as_integer_ratio()
        lo = max(lo, GRID-radius(d-a, d, ticks))
        hi = min(hi, radius(*l.as_integer_ratio(), ticks))
        if hi < lo:
            return None
    z = (1+min(lower)**2-(1-max(upper))**2)/2
    p = min(hi, max(lo, round(z*GRID)))/GRID
    remaining = tuple(b-max(reserve.charge(p, l), reserve.charge(p, h))
                      for l, h, b in zip(lower, upper, balances))
    if min(remaining) < 0:
        raise ArithmeticError("inward grid overspent")
    return p, remaining


def report(data, models, *, cells=TOTAL_CELLS):
    """Aggregate only. A shared work cap is spent in input order.

    The online readout sees one triple and three balances per step. The
    offline certificates receive the full sequence of triples. Both omit
    target labels entirely. A complete online path is also an existence
    witness. Offline unknowns are left unchanged for auditability.
    """
    if type(cells) is not int or not 0 <= cells <= TOTAL_CELLS:
        raise ValueError("out of range work budget")
    if data.get("stage") not in ("test", "validation") or data.get("schema") != "r66-frozen-v1":
        raise ValueError("provide an already projected R66 validation or test packet")
    heads = [reserve.compile_model(models, a) for a in reserve.ANCHORS]
    counts = Counter(feasible=0, impossible=0, unknown=0)
    reasons, served = Counter(), Counter()
    spent = people = events = accepted = 0
    for _, _, fold, history, target in data["rows"]:
        if (fold not in ("test", "first", "recover") or (fold == "test") != (data["stage"] == "test")):
            raise ValueError("wrong fold")
        blind = (None, None, None, history, [(x[0],) for x in target])
        streams = [reserve.forecasts(blind, head) for head in heads]
        path = []
        balances = (reserve.BUDGET,)*3
        active = True
        for row in zip(*streams, strict=True):
            path.append(row)
            if active:
                step = causal_step(row, balances)
                if step is None:
                    active = False
                else:
                    accepted += 1
                    _, balances = step
        proof = certify(path, cells=cells-spent)
        spent += proof.cells
        counts[proof.verdict] += 1
        reasons[proof.method] += 1
        people += 1
        events += len(path)
        if active:
            if proof.verdict == "impossible":
                raise ArithmeticError("causal witness contradicts impossibility")
            served[proof.verdict] += 1
    return dict(status="PARTIAL", release="BLOCKED", retrospective=True,
                scope="all binary labels on the given key paths, not utility",
                anchors=list(reserve.ANCHORS), threshold="1/125", people=people, events=events,
                offline=dict(counts), methods=dict(reasons), cells=spent, cell_limit=cells,
                row_limit=ROW_LIMIT, maximum_grid=1 << MAX_BITS,
                causal=dict(complete=sum(served.values()), refused_or_stopped=people-sum(served.values()),
                            complete_by_offline_verdict=dict(served), emitted=accepted, grid=GRID))
