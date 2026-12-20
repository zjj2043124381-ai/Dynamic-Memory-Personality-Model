"""Synthetic observations can agree exactly while interventions diverge.

Python 3.10+. Run python -B -m dmpm.feedback for the short report. Add --json
for exact sequence counts, probability bounds and prospective power. No human
outcomes enter the calculations.
"""

import argparse
import json
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations, product
from math import fsum, prod


E = F(3, 5)
R = F(3, 4)
SLOW = F(19, 20)
A, B = "010110000011", "000111000101"
C, D = "010000110011", "000001110101"
EXTRA = "000011100101"


def _step(state, sign, e, r):
    return r*(state+e*sign)/(1+state*e*sign)


def forecast(word, e=E, r=R, *, write=1):
    """Chance of a 1 after imposed reports. A zero write gain ignores them."""
    if not (0 <= e < 1 and 0 <= r <= 1 and 0 <= write <= 1):
        raise ValueError("use 0 <= e < 1, 0 <= r, write <= 1")
    if not isinstance(word, str) or set(word)-{"0", "1"}:
        raise ValueError("history must be a binary string")
    state = F(0)
    for bit in word:
        state = _step(state, 1 if bit == "1" else -1, e*write, r)
    return (1+e*state)/2


def _natural(n, e, r):
    """Compare a two-state forward algorithm with a history-driven generator."""
    # Joint masses ending in the negative and positive hidden states.
    half = F(1, 2)
    latent = {"": (half, half)}
    policy = {"": (F(1), F(0))}
    stay = (1+r)/2
    worst = F(0)
    checked = 0
    for _ in range(n):
        updated, new = {}, {}
        for key, (minus, plus) in latent.items():
            for bit, sign in (("0", -1), ("1", 1)):
                left = minus*(1-sign*e)/2
                right = plus*(1+sign*e)/2
                updated[key+bit] = (stay*left+(1-stay)*right, stay*right+(1-stay)*left)
        for key, (mass, state) in policy.items():
            for bit, sign in (("0", -1), ("1", 1)):
                weight = mass*(1+sign*e*state)/2
                new[key+bit] = (weight, _step(state, sign, e, r))
                worst = max(worst, abs(weight-sum(updated[key+bit])))
                checked += 1
        latent, policy = updated, new
    return dict(prefixes=checked, strings=len(latent), max_gap=float(worst),
                mass=float(sum(m for m, _ in policy.values())))


def _summary(word):
    return word[0], word[-1], word.count("1"), sum(a != b for a, b in zip(word, word[1:]))


def _search(n, e, r, *, matched):
    """Largest smaller signed gap among reversals with identical bit differences."""
    bins = defaultdict(list)
    for bits in product("01", repeat=n):
        word = "".join(bits)
        bins[_summary(word) if matched else None].append((int(word, 2), forecast(word, e, r)))
    pairs = groups = reversals = 0
    best = F(0)
    example = None
    for items in bins.values():
        extremes = {}
        for (j, pj), (i, pi) in combinations(items, 2):
            # For i > j these masks specify all +1 and -1 positions.
            key = i & ~j, j & ~i
            d = pi-pj
            point = (d, i, j)
            if key not in extremes:
                extremes[key] = [point, point]
            else:
                ends = extremes[key]
                if d < ends[0][0]:
                    ends[0] = point
                if d > ends[1][0]:
                    ends[1] = point
            pairs += 1
        groups += len(extremes)
        for (lo, a, b), (hi, c, d) in extremes.values():
            if lo < 0 < hi:
                reversals += 1
                if min(-lo, hi) > best:
                    best = min(-lo, hi)
                    example = [format(i, f"0{n}b") for i in (c, d, a, b)]
    return dict(length=n, pairs=pairs, groups=groups, reversals=reversals,
                margin=float(best), example=example)


def _add(a, b, sign=1):
    c = a.copy()
    for k, v in b.items():
        c[k] = c.get(k, 0)+sign*v
    return c


def _mul(a, b):
    c = defaultdict(int)
    for (i, j), x in a.items():
        for (k, m), y in b.items():
            c[i+k, j+m] += x*y
    return dict(c)


def _response_poly(word, edges):
    # e=(lo+hi*u)/(unit*(1+u)), r likewise with a second variable v.
    (a, b, c), (d, f, g) = edges
    e = {(0, 0): a, (1, 0): b}
    h = {(0, 0): c, (1, 0): c}
    r = {(0, 0): d, (0, 1): f}
    k = {(0, 0): g, (0, 1): g}
    num, den = {}, {(0, 0): 1}
    for bit in word:
        s = 1 if bit == '1' else -1
        x = _add(_mul(h, num), _mul(e, den), s)
        y = _add(_mul(h, den), _mul(e, num), s)
        num, den = _mul(r, x), _mul(k, y)
    # Probability is (1+e*m)/2.
    v = _mul(h, den)
    return _add(v, _mul(e, num)), _add(v, v)


def _bounds(a, b, edges=((5, 7, 10), (36, 39, 40))):
    """Coefficient ratios bound P(a)-P(b) on a closed parameter rectangle."""
    x, y = _response_poly(a, edges)
    z, t = _response_poly(b, edges)
    num = _add(_mul(x, t), _mul(z, y), -1)
    den = _mul(y, t)
    assert num.keys() <= den.keys() and min(den.values()) > 0
    ratios = [F(num.get(k, 0), d) for k, d in den.items()]
    return min(ratios), max(ratios)


def _mixture():
    """An exact population counterexample. No history-dependent coefficients."""
    a, b, c, d = [forecast(w, E, SLOW) for w in (A, B, C, D)]
    weights = (b, c-b, a-b, d-c, 1-d-a+b)
    assert min(weights) >= 0 and sum(weights) == 1

    def predict(w):
        votes = (1, w[6] == "1", w[1] == w[3] == "1", w[5] == w[6] == "1", 0)
        return sum(v*q for v, q in zip(votes, weights))

    assert tuple(map(predict, (A, B, C, D))) == (a, b, c, d)
    return dict(weights=list(map(float, weights)), initial_max_gap=0.,
                extra=float(predict(EXTRA)), extra_gap=float(predict(D)-predict(EXTRA)))


def _additional():
    """Keep all four positions inspected by the mixture, and the last four reports."""
    def match(w):
        return _summary(w), w[1], w[3], w[5], w[6], w[-4:]

    base = (A, B, C, D)
    pool = ["".join(x) for x in product("01", repeat=12)]
    options = [(abs(forecast(w, E, SLOW)-forecast(v, E, SLOW)), w, v)
               for w in base for v in pool if v not in base and match(v) == match(w)]
    margin, w, v = max(options)
    return dict(candidates=len(options), original=w, extra=v, margin=float(margin))


def _critical(n):
    """First upper-tail count with null probability <= 1/40. Integer arithmetic."""
    term, total = 1, 0
    for j in range(n+1):
        if 40*(total+term) > 1 << n:
            return n-j+1, total/(1 << n)
        total += term
        term = term*(n-j)//(j+1)
    raise ArithmeticError("unreachable binomial tail")


def _tail(n, k, p):
    """Binomial upper tail from the mode. Here 0 < p < 1."""
    mode = int((n+1)*p)
    mass = [0.]*(n+1)
    mass[mode] = 1.
    for j in range(mode, 0, -1):
        mass[j-1] = mass[j]*j/(n-j+1)*(1-p)/p
    for j in range(mode, n):
        mass[j+1] = mass[j]*(n-j)/(j+1)*p/(1-p)
    return fsum(mass[k:])/fsum(mass)


def _allocation(sizes, gaps):
    """Each group randomly assigns independent units 50:50 within a single pair."""
    if len(sizes) != len(gaps) or any(type(n) is not int or n < 1 for n in sizes):
        raise ValueError("give one positive sample size per pair")
    info = []
    for n, gap in zip(sizes, gaps):
        cutoff, size = _critical(n)
        power = _tail(n, cutoff, (1+float(gap))/2)
        info.append(dict(n=n, critical=cutoff, null=size, power=power))
    return dict(total=sum(sizes), tests=info, all_pass=prod(t["power"] for t in info))


def _gaps(e=E, r=SLOW, write=1):
    a, b, c, d, extra = [forecast(w, e, r, write=write) for w in (A, B, C, D, EXTRA)]
    return a-b, d-c, d-extra



def allocation_grid():
    """At fixed 6,144 independent units compare all positive splits by 128."""
    gaps = _gaps()
    tab = {n: _allocation((n,)*3, gaps)["tests"] for n in range(128, 6144, 128)}
    best = 0.
    count = 0
    for i in range(1, 47):
        for j in range(1, 48-i):
            count += 1
            ns = (128*i, 128*j, 128*(48-i-j))
            power = prod(tab[n][k]["power"] for k, n in enumerate(ns))
            if power > best:
                best, selected = power, ns
    equal = _allocation((2048,)*3, gaps)
    chosen = _allocation(selected, gaps)
    sensitivity = []
    for e, r, g in ((E, R, 1), (F(11, 20), F(39, 40), 1), (F(13, 20), F(37, 40), 1),
                    (E, SLOW, F(3, 4)), (E, SLOW, F(1, 2)), (E, SLOW, 0)):
        delta = _gaps(e, r, g)
        power = _allocation(selected, delta)["all_pass"]
        sensitivity.append(dict(e=float(e), r=float(r), write=float(g),
                                gaps=list(map(float, delta)), all_pass=power))
    return dict(candidates=count, equal=equal, selected=chosen, sensitivity=sensitivity)


def study():
    """Exact history comparison and illustrative power under the stated generator."""
    return dict(
        synthetic=True, e=float(E), r=float(R), alternative_r=float(SLOW),
        natural=_natural(12, E, SLOW),
        unrestricted=[_search(k, E, R, matched=False) for k in range(1, 6)],
        matched=[_search(k, E, R, matched=True) for k in range(1, 13)],
        slower=[_search(k, E, SLOW, matched=True) for k in range(1, 13)],
        imposed={w: float(forecast(w, E, SLOW)) for w in (A, B, C, D, EXTRA)},
        gaps=list(map(float, _gaps())), mixture=_mixture(), probe=_additional(),
        bounds=dict(e=[.5, .7], r=[.9, .975],
                    gaps=[list(map(float, _bounds(a, b))) for a, b in ((A, B), (D, C), (D, EXTRA))]),
        power=allocation_grid())


def main():
    cli = argparse.ArgumentParser(description="Synthetic state feedback and forced-history contrasts.")
    cli.add_argument("--json", action="store_true")
    args = cli.parse_args()
    result = study()
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    print("Synthetic only. Two mechanisms agree on all 4096 natural histories of length 12.")
    print("Imposed reports, full write, e=0.60, r=0.95")
    for w, p in result["imposed"].items():
        print(f"  {w}   P(next=1) {p:.6f}")
    print("Contrasts (A-B, D-C, D-extra):", " ".join(f"{x:+.6f}" for x in result["gaps"]))
    print("A population mixture matches the first four forecasts exactly.")
    for key in ("equal", "selected"):
        record = result["power"][key]
        print(f"{key}  n {[t['n'] for t in record['tests']]}  all pass {record['all_pass']:.4f}")
    print("Separate randomized pairs with independent units. No human effect size estimated.")


if __name__ == "__main__":
    main()
