"""Exact checks for short-window countermodels in balanced forced histories.

A row is two action histories A and B, with common signed evidence z.
The interval is [1/5,4/5] in both alpha and 1-alpha. No observations
from people enter the search. The design space fixes equal *actual*
outcomes within each pair, which is stronger than just equal z.
"""

from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from math import acosh, comb, cosh, exp, fsum, log, prod, sinh, tanh


DESIGNS = {
    "ten_two": (
        ("1121121222", "1221121122", "0000+000-0"),
        ("2111211222", "2211211122", "0000-000+0"),
    ),
    "twelve_one": (("111211221222", "112211221122", "00000+-00000"),),
    "twelve_two": (
        ("112111221222", "122111221122", "0000++-000-0"),
        ("211112211222", "221112211122", "0000+--000+0"),
    ),
}


def window_vector(a, b, z, k):
    """Signed histogram using the actual action and outcome at every time."""
    delta = Counter()
    for s, side in ((a, 1), (b, -1)):
        u = tuple(v if arm == "2" else -v for arm, v in zip(s, z))
        for polarity in (1, -1):
            path = tuple((arm, polarity * v) for arm, v in zip(s, u))
            for t in range(1, len(s)+1):
                delta[t, path[max(0, t-k):t]] += side * polarity
    return {key: v for key, v in delta.items() if v}


# A feasible multi-pair design, not an assertion of unrestricted optimality.
# Equal weights suffice to beat the cap for one or two ten-step pairs.
_EXTRA = (
    ("2111211222", "2211211122", "0000-000+0"),
    ("1121211222", "1221211122", "+00+-000-0"),
    ("1121121222", "1221121122", "-00-++0000"),
    ("2111211222", "2211211122", "000+-0+0-0"),
    ("1121211222", "1221211122", "+00+--0000"),
    ("1121121222", "1211122122", "000-+-00+0"),
    ("2121111222", "2211112122", "000-++00-0"),
    ("2111112222", "2221111122", "-00-++0000"),
    ("2111122212", "2221121112", "+00-+-0000"),
    ("2111211222", "2211211122", "000+-0-0+0"),
    ("1121212212", "1221212112", "000+--00+0"),
    ("1121122212", "1221122112", "-000++00-0"),
)


def _switches(path):
    return sum(a != b for a, b in zip(path, path[1:]))


def _ages(path):
    return [path[i+1:].count(action) for i, action in enumerate(path)]


def _polynomial(a, b, z):
    """Ascending coefficients of [Q(A)-Q(B)] / alpha in r=1-alpha."""
    c = [0] * (len(a)//2)
    for arm, sign in ((a, 1), (b, -1)):
        for k, value in zip(_ages(arm), z):
            c[k] += sign * value
    return c


def _certificate(coefficients, left=Fraction(1, 5), right=Fraction(4, 5)):
    """Exact Bernstein coefficients on [left, right]. Bound by their minimum."""
    n = len(coefficients)-1
    span = right - left
    powers = [sum(v * comb(j, i) * left**(j-i) * span**i
                  for j, v in enumerate(coefficients) if j >= i) for i in range(n+1)]
    return [sum(powers[i] * Fraction(comb(j, i), comb(n, i)) for i in range(j+1))
            for j in range(n+1)]


def _check(a, b, code):
    n = len(a)
    if (n != len(b) or n != len(code) or n % 2 or a == b or a[-2:] != b[-2:]
            or not a.endswith("2") or _switches(a) != _switches(b)
            or any(set(s) != {"1", "2"} or s.count("1") != n//2 for s in (a, b))):
        raise ValueError("expected balanced action pairs, matched switches and suffix")
    z = tuple("-0+".index(c)-1 for c in code)
    if (not any(z) or sum(z) or z[-1] or
            any(x != y and v for x, y, v in zip(a, b, z))):
        raise ValueError("outcomes must match at every step with balanced signed evidence")
    return z


def verify(rows, multiplicity=None):
    """Certify the exact interval minimum if attained at the low-alpha endpoint."""
    if not rows:
        raise ValueError("empty design")
    weights = [1]*len(rows) if multiplicity is None else list(multiplicity)
    if (len(rows) != len(weights) or any(type(w) is not int or w <= 0 for w in weights)
            or len({len(a) for a, _, _ in rows}) != 1):
        raise ValueError("expected positive integer multiplicities and a common length")
    totals = {3: Counter(), 4: Counter()}
    c = [0] * (len(rows[0][0])//2)
    for (a, b, code), w in zip(rows, weights):
        z = _check(a, b, code)
        for k in totals:
            for key, value in window_vector(a, b, z, k).items():
                totals[k][key] += w*value
        for i, v in enumerate(_polynomial(a, b, z)):
            c[i] += w*v
    if any(totals[3].values()):
        raise ValueError("a three-step countermodel can detect this contrast")
    # Interaction equals 2*(1-r)*C(r) averaged over rows.
    power = [Fraction(2*(v-u), sum(weights)) for v, u in zip(c+[0], [0]+c)]
    bernstein = _certificate(power)
    if not 0 < min(bernstein) == bernstein[-1]:
        raise ValueError("no positive lower-endpoint certificate")
    return dict(rows=[list(row) for row in rows], multiplicities=weights,
                coefficients=list(map(str, power)), bernstein=list(map(str, bernstein)),
                minimum=str(bernstein[-1]), four_step_imbalance=sum(map(abs, totals[4].values())))


def _bound(values, total):
    """Maximum digit dot product at fixed sum, digits in {-1, 0, 1}."""
    order = sorted(values, reverse=True)
    # Start all digits at -1, spend two increments at each largest weight.
    count, extra = divmod(total + len(order), 2)
    return 2*sum(order[:count]) - sum(order) + (order[count] if extra else 0)


def _index(m):
    """Group pairs by the action windows that can see a given outcome."""
    n = 2*m
    groups = defaultdict(list)
    for indices in combinations(range(n-1), m):
        s = "".join("1" if i in indices else "2" for i in range(n))
        groups[s[-2:], _switches(s)].append(s)
    shared, rows = defaultdict(list), []
    counts = Counter()
    for group in groups.values():
        for a, b in combinations(group, 2):
            # Endpoint 2*alpha*r**age, multiplied by the common factor 5**m.
            def value(k):
                return 2 * 4**k * 5**(m-1-k)

            w = [value(x)-value(y) for x, y in zip(_ages(a), _ages(b))]
            free, exposed = [], {}
            for i in range(n-1):
                if a[i] != b[i]:
                    continue  # signal must vanish here to match rewards
                diff = [(t, a[max(0, t-2):t+1], b[max(0, t-2):t+1])
                        for t in range(i, min(n, i+3))
                        if a[max(0, t-2):t+1] != b[max(0, t-2):t+1]]
                if not diff:
                    free.append(i)
                    continue
                # Canonicalize the orientation of the whole list, not each
                # window independently. One sign must work in all of them.
                sign = 1 if diff[0][1] < diff[0][2] else -1
                key = (i, tuple((t, x, y) if sign == 1 else (t, y, x)
                                for t, x, y in diff))
                exposed[i] = key, sign
                shared[key].append(len(rows))
            # A single row can use only unexposed positions. Deduplicate z/-z.
            for digits in product((-1, 0, 1), repeat=len(free)):
                if sum(digits) or digits <= tuple(-x for x in digits):
                    continue
                z = [0]*n
                for j, v in zip(free, digits):
                    z[j] = v
                counts["single"] += 1
                counts["nonzero"] += int(any(_polynomial(a, b, z)))
            limits = {u: _bound((w[i] for i in free), u)
                      for u in range(-len(free), len(free)+1)}
            cap = _bound((w[i] for i in free + list(exposed)), 0)
            rows.append((w, limits, exposed, cap))
    return shared, rows, counts


def _joint(left, right, minimum_index, incumbent):
    """Necessary constraints for a two-row cancellation, sufficient for an upper bound."""
    x, f, a, u = left
    y, g, b, v = right
    if u + v <= incumbent:
        return incumbent
    same, opposite = [], []
    for i, (key, orientation) in a.items():
        if i not in b or key != b[i][0]:
            continue
        if i < minimum_index:
            return incumbent  # counted already
        if orientation == b[i][1]:
            opposite.append(x[i] - y[i])
        else:
            same.append(x[i] + y[i])
    if sum(map(abs, same + opposite)) + max(f.values()) + max(g.values()) <= incumbent:
        return incumbent
    # A common digit sum i and a sign-reversing sum j leave free sums
    # -i-j and -i+j. This relaxation keeps every feasible exact design.
    p, q = len(same), len(opposite)
    for i in range(-p, p+1):
        for j in range(-q, q+1):
            if -i-j in f and -i+j in g:
                bound = _bound(same, i) + _bound(opposite, j) + f[-i-j] + g[-i+j]
                incumbent = max(incumbent, bound)
    return incumbent


@lru_cache(maxsize=2)
def _limits(m):
    """Upper bound the interval minimum by the value at alpha=1/5."""
    if m not in (5, 6):
        raise ValueError("implemented for ten and twelve steps")
    groups, rows, counts = _index(m)
    single = max(f[0] for _, f, _, _ in rows)
    # If both rows cancel separately, mixing cannot improve the best one.
    # Two copies of the same action pair yield a fractional single row after
    # averaging, also covered by the integral greedy bound. Otherwise a
    # nonzero coordinate of magnitude one forces equal absolute weights.
    peak = 2*single
    for (i, _), indices in groups.items():
        for j, k in combinations(indices, 2):
            peak = _joint(rows[j], rows[k], i, peak)
    return (len(rows), counts["single"], counts["nonzero"],
            str(Fraction(single, 5**m)), str(Fraction(peak, 2*5**m)))


def _mixture():
    """Equal mixing of two intercepts, identical populations in all four cells."""
    def contrast(values):
        return (values[0] - values[1] - values[2] + values[3]) / 2

    # In twelve_one, z at position 6 is +1 forward, -1 reversed.
    # Action-only biases 0 and 2 are unchanged by reward reversal.
    rows = [[b + bias + z for z in (1, -1) for bias in (0, 2)] for b in (-2., 2.)]
    probs = [sum(1/(1+exp(-v)) for v in pair)/2 for pair in zip(*rows)]
    return dict(conditional=[contrast(row) for row in rows],
                marginal=contrast([log(p/(1-p)) for p in probs]))


def _logistic(x):
    return 1. / (1. + exp(-x))


def _mass(n, p):
    """Normalized binomial weights around the mode, including very large n."""
    if type(n) is not int or n < 0 or not 0 <= p <= 1:
        raise ValueError("invalid binomial parameters")
    mode = min(int((n + 1)*p), n)
    weights = [0.] * (n + 1)
    weights[mode] = 1.
    for i in range(mode, 0, -1):
        weights[i-1] = weights[i] * (i * (1-p)) / ((n-i+1)*p)
    for i in range(mode, n):
        weights[i+1] = weights[i] * ((n-i)*p) / ((i+1)*(1-p))
    total = fsum(weights)
    return [v/total for v in weights]


def _power(n, null, alternative, *, lower=False):
    """Largest nonrandomized one-sided 5% rejection set for a binomial."""
    null_mass = _mass(n, null)
    alt_mass = _mass(n, alternative)
    size, power = 0., 0.
    threshold = -1 if lower else n + 1
    for j in (range(n+1) if lower else range(n, -1, -1)):
        if size + null_mass[j] > .05:
            break
        threshold = j
        size += null_mass[j]
        power += alt_mass[j]
    return dict(n=n, null=null, rate=alternative, lower=lower,
                threshold=threshold, size=size, power=power)


def _four_cells(inclusion, positive):
    """Stop after 100 informative patterns or keep a fixed recruitment size."""
    test = _power(100, .5, positive)
    if not .01 <= inclusion <= 1. or test["power"] <= .8:
        raise ValueError("fixed calibration cannot reach requested power in this example")
    # If the cap binds before 100 patterns, do not reject.
    def capped(n):
        return test["power"] * fsum(_mass(n, inclusion)[100:])

    lo, hi = 99, 100
    while capped(hi) < .8:
        hi *= 2
    while hi-lo > 1:
        mid = (lo + hi)//2
        if capped(mid) >= .8:
            hi = mid
        else:
            lo = mid

    # Alternative fixed-N design. Condition on every possible informative
    # count m and calibrate its cutoff exactly in integers under p = 1/2.
    count_mass, conditional = [1.], [0.]
    first = None
    examples = {}
    for n in range(1, hi+1):
        count_mass = [a*(1-inclusion) + b*inclusion
                      for a, b in zip(count_mass + [0.], [0.] + count_mass)]
        term, total = 1, 0
        for j in range(n, 0, -1):
            if 20*(total + term) > 1 << n:
                break
            total += term
            term = term*j//(n+1-j)
        conditional.append(fsum(_mass(n, positive)[j+1:]))
        power = fsum(x*y for x, y in zip(count_mass, conditional))
        if first is None and power >= .8:
            first = n
        if n in (750, hi) or n == first:
            examples[str(n)] = power
    sensitivity = [_power(100, _logistic(d), positive) for d in (.05, .1, .2)]
    return dict(test=test, expected=100/inclusion, inclusion=inclusion, cap=hi,
                capped_power=capped(hi), previous_power=capped(lo),
                fixed_first=first, fixed_power=examples, sensitivity=sensitivity)


def _correlated(hit):
    """Recover the same 16 pattern masses by mixing local dependent responders."""
    patterns = list(product((0, 1), repeat=4))
    q = [prod(p if h else 1-p for h, p in zip(row, hit)) for row in patterns]

    def means(mass):
        return [fsum(v*row[j] for row, v in zip(patterns, mass)) for j in range(4)]

    def contrast(mass):
        return fsum(log(p/(1-p)) for p in means(mass))

    components, weights, roots = [], [], []
    for j in range(4):
        # Attribute each pattern equally to its misses, or to all if perfect.
        piece = [v/4 if all(row) else v*(1-row[j])/row.count(0)
                 for row, v in zip(patterns, q)]
        mass = fsum(piece)
        other = [v/mass for v in piece]

        def mix(t):
            return [(1-t)*x + t*y for x, y in zip(q, other)]

        if not contrast(other) < 0 < contrast(q):
            raise ArithmeticError("failed to bracket local mixture")
        left, right = 0., 1.
        for _ in range(60):
            mid = (left+right)/2
            if contrast(mix(mid)) > 0:
                left = mid
            else:
                right = mid
        components.append(mix(mid))
        weights.append(mass/mid)
        roots.append(mid)
    weights = [w/fsum(weights) for w in weights]
    combined = [fsum(w*z for w, z in zip(weights, column)) for column in zip(*components)]
    lower = [fsum(w*max(0., 2*p-1) for w, p in zip(weights, column))
             for column in zip(*(means(c) for c in components))]
    return dict(weights=weights, roots=roots, local_error=max(abs(contrast(c)) for c in components),
                max_error=max(abs(x-y) for x, y in zip(q, combined)),
                repeat_lower=lower, repeat_upper=hit, repeat_target=[p*p for p in hit])


def repeated():
    """Synthetic distinguishability under stable types with independent resets."""
    row = DESIGNS["twelve_one"][0]
    z = _check(*row)
    if window_vector(row[0], row[1], z, 3):
        raise ArithmeticError("expected exact three-step cancellation")
    a, b = [2*fsum(.4*v*.6**k for v, k in zip(z, _ages(s))) for s in row[:2]]
    d = acosh(sinh(a)/tanh(b/2) - cosh(a))
    types = [[a, a+sign*d, -a, -a+sign*d] for sign in (-1, 1)]
    true = list(map(_logistic, (a, b, -a, -b)))
    x, y = true[:2]
    hit = [x, 1-y, x, 1-y]
    right, wrong = prod(hit), prod(1-p for p in hit)
    repeat = fsum((1-p)**2 for p in hit)/4
    return dict(logits=[a, b, -a, -b], target=true, local_logits=types,
                mixture=[fsum(map(_logistic, pair))/2 for pair in zip(*types)],
                repeat=_power(1500, .25, repeat, lower=True),
                opposite=_power(365000, .5, (1+(x-y)**2)/2),
                three=_power(6250, .5, (1+right-wrong)/2),
                four=_four_cells(right+wrong, right/(right+wrong)),
                dependent=_correlated(hit))


def study():
    designs = {name: verify(rows) for name, rows in DESIGNS.items()}
    keys = ("action_pairs", "single_cancel", "single_nonzero", "one_upper", "two_upper")
    limits = {str(2*m): dict(zip(keys, _limits(m))) for m in (5, 6)}
    for name, report in designs.items():
        bound = limits[str(len(report["rows"][0][0]))]
        key = "one_upper" if len(report["rows"]) == 1 else "two_upper"
        if report["minimum"] != bound[key]:
            raise ArithmeticError("attainable lower bound and endpoint upper bound differ")
    designs["ten_twelve"] = verify(_EXTRA)
    return dict(designs=designs, limits=limits, mixture=_mixture(), repeated=repeated(),
                scope="Matched outcomes at every step, alpha in [0.2,0.8]. "
                      "Optimality covers at most two pairs at the specified length, "
                      "with a common linear scale for conditional logits.")
