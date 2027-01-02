"""Fixed binary anchors, retrospective R96. No evaluation target in a Case."""
from collections import defaultdict
from dataclasses import dataclass
from math import sqrt
from random import Random

B = .008
TOL = 1e-12
FEE = .00003
DOSE = .001


def gap(p, q, x, y):
    return (x-y)**2 - min((p-y)**2, (q-y)**2)


def worst(p, q, x):
    return max(gap(p, q, x, y) for y in (0, 1))


def clip(x, lo, hi):
    return max(lo, min(x, hi))


def solve(p, q):
    """Unrestricted and personal-safe minimax points, and two outcome cutoffs."""
    if not (.005 <= p <= .995 and .005 <= q <= .995):
        raise ValueError("invalid anchor")
    a, d = sorted((p, q))
    m = (1 + a*a - (1-d)**2) / 2 if a != d else p
    safe = clip(m, 1 - sqrt((1-p)**2+B), sqrt(p*p+B))
    return m, safe, sqrt(a*a+B), 1 - sqrt((1-d)**2+B)


def bisect(p, q, protect):
    """Independent solution in prediction space, enumerating both labels."""
    lo, hi = .005, .995
    for _ in range(56):
        x = (lo+hi)/2
        u, v = [((x-y)**2 - (p-y)**2, (x-y)**2 - (q-y)**2) for y in (0, 1)]
        if protect and u[0] > B:
            hi = x
        elif protect and v[0] > B:
            lo = x
        elif max(u) > max(v):
            hi = x
        else:
            lo = x
    return (hi+lo)/2


def bin_id(p, q):
    return int(p*5), q > p


def calibrate(records):
    """Each entry is (p, q, y) for a member of an R83 calibration school."""
    estimates = defaultdict(lambda: [0, 0])
    for p, q, y in records:
        if not (.005 <= p <= .995 and .005 <= q <= .995 and type(y) is int and y in (0, 1)):
            raise ValueError("invalid calibration observation")
        entry = estimates[bin_id(p, q)]
        entry[0] += y
        entry[1] += 1
    return dict(estimates)


def posterior(estimates, p, q):
    successes, n = estimates.get(bin_id(p, q), (0, 0))
    return (successes + 20*p)/(n+20) if n else p


@dataclass(frozen=True)
class Case:
    site: int
    tie: int
    p: float
    q: float
    dual: float
    r: float
    m: float
    safe: float
    low: float   # largest x protecting outcome zero
    high: float  # smallest x protecting outcome one
    cap: float
    hard_cap: float

    @property
    def impossible(self):
        return self.high > self.low

    def probability(self, trained=True):
        if not self.impossible:
            return 0.
        value = self.r if trained else self.p
        return value if self.q > self.p else 1-value

    def options(self):
        # Keep original R83 predictions on feasible pairs except unconditional arms.
        out = dict(personal=self.p, dual=self.dual, minimax_all=self.m)
        for name, r in (("cal", self.r), ("prior", self.p)):
            out[name+"_count"] = ((self.low if r <= .5 else self.high)
                                  if self.impossible else self.dual)
            out[name+"_excess"] = (clip(r, self.low, self.high)
                                   if self.impossible else self.dual)
        return out


def case(site, tie, p, q, dual, r):
    m, safe, low, high = solve(p, q)
    if not (0 <= r <= 1 and .005 <= dual <= .995):
        raise ValueError("invalid probability")
    if high > low:
        if abs(dual-safe) > TOL:
            raise ValueError("expected personal-safe conflict endpoint")
    elif worst(p, q, dual) > B+TOL:
        raise ValueError("dual exceeded feasible limit")
    return Case(site, tie, p, q, dual, r, m, safe, low, high,
                max(0., worst(p, q, m)), max(0., worst(p, q, safe)))


def make(sites, p, q, dual, estimates, seed):
    order = list(range(len(sites)))
    Random(seed).shuffle(order)
    return [case(s, i, a, b, d, posterior(estimates, a, b))
            for s, i, a, b, d in zip(sites, order, p, q, dual, strict=True)]


def priority(row, mode):
    return {
        "minimax": row.cap,
        "protected": row.hard_cap,
        "probability": row.probability(),
        "severity": row.probability()*max(0., row.hard_cap-B),
        "random": 0.
    }[mode], row.tie


def school_quota(rows, k):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row.site].append(i)
    n = len(rows)
    seats = {s: k*len(v)//n for s, v in groups.items()}
    rank = sorted(groups, key=lambda s: (-(k*len(groups[s]) % n),
                                         min(rows[i].tie for i in groups[s])))
    for site in rank[:k-sum(seats.values())]:
        seats[site] += 1
    return groups, seats


def choose(rows, k, mode):
    if type(k) is not int or not 0 <= k <= len(rows) or not rows:
        raise ValueError("invalid seat count")
    if mode == "by_school":
        groups, seats = school_quota(rows, k)
        return frozenset(i for s, indices in groups.items()
                         for i in sorted(indices, key=lambda j: priority(rows[j], "minimax"))[:seats[s]])
    return frozenset(sorted(range(len(rows)), key=lambda i: priority(rows[i], mode))[:k])


def seats_bound(rows, k, by_school=False):
    if by_school:
        groups, seats = school_quota(rows, k)
        return sum(max(0, seats[s]-sum(not rows[i].impossible for i in ix))
                   for s, ix in groups.items())
    return max(0, k-sum(not row.impossible for row in rows))


def direction_roster(rows):
    eligible = [i for i, row in enumerate(rows) if .005+DOSE <= row.p <= .995-DOSE]
    k = len(rows)//2
    if len(eligible) < k:
        raise ValueError("not enough common-dose slots")
    return frozenset(sorted(eligible, key=lambda i: rows[i].tie)[:k])


def movements(row):
    toward = DOSE if row.q >= row.p else -DOSE
    return dict(toward_q=toward, away_q=-toward, toward_cal=DOSE if row.r >= row.p else -DOSE,
                hold=0.)
