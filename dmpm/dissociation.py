"""Known-curve synthetic clock check, with two independent binomial samples.

The diagonal calibrates no mixing weight. Off-diagonal probabilities are
evaluated without refitting. The statistical calculations describe this
specified example only, with no human observations or estimated nuisance terms.
"""

from functools import lru_cache
from math import comb, exp, fsum, isclose, isfinite, log, log2


_PHI = {4: 2, 8: 9}
_CELLS = ((2, 4), (2, 8), (9, 4), (9, 8))
_N = 320
_DENOMINATOR = 40  # One prespecified upper tail at alpha = 1/40.


def _sigmoid(z):
    return 1 / (1 + exp(-z))


def _p(t):
    return _sigmoid(3.25 / (1 + 2 ** (t / 6.5)))


def _age(p):
    """Invert the response curve before testing the constrained age range."""
    if not .5 < p < _sigmoid(3.25):
        raise ValueError("probability outside the invertible response range")
    return 6.5 * log2(3.25 / log(p / (1-p)) - 1)


def _clock(days, count, rho):
    if count not in _PHI or not 0 <= rho <= 1:
        raise ValueError("expected a calibrated count and a mixture in [0, 1]")
    return _p(rho * days + (1-rho) * _PHI[count])


def _constraint(a, b):
    ta, tb = _age(a), _age(b)
    # The sum alone is insufficient if either age is outside [2, 9].
    inside = all(2-1e-10 <= t <= 9+1e-10 for t in (ta, tb))
    return dict(a=a, b=b, contrast=a-b, age_a=ta, age_b=tb, age_sum=ta+tb,
                compatible=inside and isclose(ta+tb, 11, rel_tol=0, abs_tol=1e-10))


def _kl(p, q):
    """Expected excess natural-log loss when q forecasts a Bernoulli(p) event."""
    return p * log(p/q) + (1-p) * log((1-p)/(1-q))


def _check_n(n):
    if type(n) is not int or n < 1:
        raise ValueError("each arm must have a positive integer size")


def _fisher(n, x, y):
    """Exact conditional probability of at least x successes in A given x+y."""
    _check_n(n)
    if any(type(k) is not int or not 0 <= k <= n for k in (x, y)):
        raise ValueError("success counts must be integers in [0, n]")
    total = x+y
    tail = sum(comb(n, k) * comb(n, total-k) for k in range(x, min(n, total)+1))
    return tail / comb(2*n, total)


@lru_cache(maxsize=8, typed=True)
def _cutoffs(n):
    """First rejecting A count and attained size for each pooled success count.

    A cutoff above the upper support point denotes an empty rejection region.
    Integer comparisons include the equality boundary without float rounding.
    """
    _check_n(n)
    choose = [comb(n, j) for j in range(n+1)]
    cuts, sizes = [], []
    for total in range(2*n+1):
        lo, hi = max(0, total-n), min(n, total)
        denominator, tail, first = comb(2*n, total), 0, hi+1
        for k in range(hi, lo-1, -1):
            candidate = tail + choose[k] * choose[total-k]
            if _DENOMINATOR * candidate > denominator:
                break
            tail, first = candidate, k
        cuts.append(first)
        sizes.append(tail / denominator)
    return tuple(cuts), tuple(sizes)


def _mass(n, p):
    if type(p) not in (int, float) or not isfinite(p) or not 0 <= p <= 1:
        raise ValueError("expected a binomial probability in [0, 1]")
    return [comb(n, k) * p**k * (1-p)**(n-k) for k in range(n+1)]


def _power(n, p_a, p_b):
    """Unconditional probability of rejecting in the fixed direction A > B."""
    cuts, _ = _cutoffs(n)
    a, b = _mass(n, p_a), _mass(n, p_b)
    return fsum(px * py for x, px in enumerate(a) for y, py in enumerate(b)
                if x >= cuts[x+y])


def _latent_clock():
    # On the four observed cells, a monotone change of the scale of D+N
    # reproduces rho=.75. Adding (6, 4) creates a tie in D+N with (2, 8).
    knots = [(6, 2.), (10, 3.75), (13, 7.25), (17, 9.)]
    mapped = dict(knots)
    return dict(
        index="D+N with a monotone, otherwise unrestricted response function",
        knots=[list(pair) for pair in knots], rho=.75,
        max_abs_error=max(abs(_p(mapped[d+n])-_clock(d, n, .75)) for d, n in _CELLS),
        equal_index_probe=dict(cells=[[2, 8], [6, 4]], index=10,
                               mixture_gap=_clock(2, 8, .75)-_clock(6, 4, .75),
                               index_gap=0.),
        affine_rho=7/11, affine_age="(7*(D+N)-20)/11 for N in {4, 8}",
        affine_max_abs_error=max(abs(_p((7*(d+n)-20)/11)-_clock(d, n, 7/11))
                                 for d, n in _CELLS),
        scope="Four ordered cells do not uniquely identify a latent clock. "
              "A decreasing D+N response cannot fit a negative A-B contrast.")


def _overlap():
    """Separate positive control. The extra interference cost is stipulated."""
    base = _p(9)
    penalty = .10
    conditions = []
    for days in ([], [1, 3, 6, 8]):
        prob = _sigmoid(log(base/(1-base)) - penalty * len(days))
        conditions.append(dict(overlap_days=days, clock_only=base, content_model=prob))
    return dict(
        intervening_days=list(range(1, 9)), test_day=9, final_cue="same neutral cue",
        conditions=conditions, log_odds_cost_per_overlap=penalty,
        clock_gap=0., content_gap=conditions[0]["content_model"]-conditions[1]["content_model"],
        assumption="Only target-feature overlap changes. Matched difficulty, exposure and "
                   "cue effectiveness, additive log-odds interference, no recency interaction.")


# Histories are fixed before the probe. The probe itself has no observed action.
# Each term of signed reward z = (2 * arm - 3) * (points - 50)/49 lies in {-1,0,1}.
_PAIRS = {
    "P1": ("21111222", "22111122", "--+++-00"),
    "P2": ("12212112", "11212212", "--+++-00"),
    "S": ("11211222", "12211122", "-0-++000"),
    "H": ("12111222", "12211122", "--0++000"),
    "sign_change": ("11211222", "12211122", "-0+-+000"),
}


def _payoffs(actions, z):
    return tuple(v if arm == "2" else -v for arm, v in zip(actions, z))


def _values(actions, z, alpha):
    """The chosen-arm value difference and a frozen countermodel without Q states."""
    u = _payoffs(actions, z)
    q = {"1": 0., "2": 0.}
    for arm, reward in zip(actions, u):
        q[arm] += alpha * (reward - q[arm])
    repeat = [a == b for a, b in zip(actions, actions[1:])]
    r = 1 - alpha
    w = alpha**2 * ((1 + r + r*r) * (u[0]*repeat[0] - u[2]) + u[4]*repeat[3]
                    - repeat[1] * (r*r*u[1] + (1 + r + 2*r*r)*z[1]))
    return q["2"] - q["1"], w


def _coefficients(a, b, z):
    """Factor Q(A)-Q(B) as alpha**2 * (g0 + g1*r + g2*r**2), r = 1-alpha."""
    c = [0] * 4
    for arm_seq, sign in ((a, 1), (b, -1)):
        for i, (arm, signal) in enumerate(zip(arm_seq, z)):
            c[arm_seq[i+1:].count(arm)] += sign * signal
    return c[0], c[0] + c[1], -c[3]


def _classify(g):
    """Sign on the closed interval. Include an interior vertex, not just a grid."""
    a, b, c = g
    values = [25*a + 5*b + c, 25*a + 20*b + 16*c]
    if c and 1/5 < -b/(2*c) < 4/5:
        # Only the sign matters. Multiply the vertex value by 4*abs(c).
        values.append((4*a*c - b*b) * (1 if c > 0 else -1))
    if min(values) > 0:
        return "positive"
    if max(values) < 0:
        return "negative"
    if (a, b, c) == (0, 0, 0):
        return "zero"
    return "crossing" if min(values) < 0 < max(values) else "touching"


_WINDOW_PAIRS = (
    ("21122112", "21221112", "+00-0000"),
    ("21211122", "21112122", "+00000-0"),
    ("11122122", "11221122", "000+00-0"),
)


def _window_vector(a, b, z, k):
    """Signed histogram using the actual action and outcome at every time."""
    from collections import Counter

    delta = Counter()
    for s, side in ((a, 1), (b, -1)):
        u = _payoffs(s, z)
        for polarity in (1, -1):
            path = tuple((arm, polarity * v) for arm, v in zip(s, u))
            for t in range(1, 9):
                delta[t, path[max(0, t-k):t]] += side * polarity
    return {key: v for key, v in delta.items() if v}


def _interactions(k, selected):
    from collections import Counter

    totals, results = Counter(), []
    for i in selected:
        a, b, code = _WINDOW_PAIRS[i]
        z = tuple("-0+".index(c) - 1 for c in code)
        totals.update(_window_vector(a, b, z, k))
        results.append(_coefficients(a, b, z))
    terms = [sum(v) for v in zip(*results)]
    scores = []
    for alpha in (.2, .4, .8):
        value = 2 * alpha**2 * sum(c * (1-alpha)**j for j, c in enumerate(terms))
        scores.append(value / len(selected))
    return dict(window=k, pair_numbers=[i+1 for i in selected],
                imbalance=sum(map(abs, totals.values())), quadratic_sum=terms,
                interaction=scores, direction=_classify(terms))


def _minimum(groups):
    """Count one- and two-pair certificates, allowing either sign and real weights.

    Nonzero coordinates are +/-1. Two nonzero rows can cancel only up to
    sign with equal absolute weights. The Q polynomial must be oriented along
    with the row. Count cancellation separately from having a strict effect.
    """
    from collections import Counter

    singles = groups.pop(frozenset(), [])
    good = {"positive", "negative"}
    pair_count = strict = nonzero = 0
    for values in groups.values():
        by_poly = Counter(values)
        pair_count += len(values) * (len(values) - 1) // 2
        for left, m in by_poly.items():
            for right, n in by_poly.items():
                if left < right:
                    nonzero += m*n
                    if _classify(tuple(a-b for a, b in zip(left, right))) in good:
                        strict += m*n
    return (len(singles), sum(any(g) for g in singles),
            sum(_classify(g) in good for g in singles), pair_count, nonzero, strict)


def _windows(counts):
    designs = []
    for k, selected in enumerate(((0,), (0, 2), (0, 1, 2)), 1):
        row = _interactions(k, selected)
        row["longer_imbalance"] = _interactions(k+1, selected)["imbalance"]
        keys = ("single_cancel", "single_nonzero", "single_strict",
                "two_cancel", "two_nonzero", "two_strict")
        row["census"] = dict(zip(keys, counts[k-1]))
        designs.append(row)
    return dict(
        stimuli=[dict(a=a, b=b, z=z) for a, b, z in _WINDOW_PAIRS],
        alpha=[.2, .4, .8], designs=designs,
        estimand="Mean over pairs of half the forward-minus-reverse difference "
                 "of A-B conditional logits. Assume logit = 2*(Q2-Q1) + action bias.",
        comparison="Action bias and a sum of arbitrary time-specific functions of "
                   "the last k action/reward pairs. Functions shared across stimuli.",
        census="Drop all-zero z and merge opposite signs. Two-pair counts only "
               "include pairs of nonzero window vectors. Nonzero refers to the "
               "Q polynomial, strict means one sign on alpha in [.2,.8].",
        limit="On this balanced domain separate functions of the first and "
              "last four trials recover Q exactly. No separation for k >= 4.",
    )


@lru_cache(maxsize=1)
def _census():
    """Independent grouping by per-arm outcome histograms within a fixed z."""
    from collections import Counter, defaultdict
    from itertools import combinations, product

    groups = defaultdict(list)
    for first in product("12", repeat=7):
        if first.count("2") == 3:
            s = "".join(first) + "2"
            groups[s[-2:], sum(x != y for x, y in zip(s, s[1:]))].append(s)
    window_groups = [defaultdict(list) for _ in range(3)]
    feasible, matched, best, ties = 0, Counter(), -1, 0
    for prefix in product((-1, 0, 1), repeat=7):
        if sum(prefix):
            continue
        z = prefix + (0,)
        representative = next((x for x in prefix if x), 0) == 1
        for sequences in groups.values():
            strata = defaultdict(list)
            for s in sequences:
                u = _payoffs(s, z)
                key = tuple(sorted(zip(s, u)))
                strata[key].append((s, u))
            for rows in strata.values():
                for (a, ua), (b, ub) in combinations(rows, 2):
                    feasible += 1
                    g = _coefficients(a, b, z)
                    if representative:
                        for k, group in enumerate(window_groups, 1):
                            v = _window_vector(a, b, z, k)
                            orient = v[min(v)] if v else 1
                            key = frozenset((p, orient*w) for p, w in v.items())
                            group[key].append(tuple(orient*c for c in g))
                    if ua != ub:
                        continue
                    matched[_classify(g)] += 1
                    # |delta| at alpha=2/5, as an integer multiple of 1/625.
                    score = abs(4 * (25*g[0] + 15*g[1] + 9*g[2]))
                    if score > best:
                        best, ties = score, 1
                    elif score == best:
                        ties += 1
    counts = tuple(_minimum(group) for group in window_groups)
    return feasible, tuple(sorted(matched.items())), best / 625, ties, counts


def _forced():
    feasible, matched, best, ties, counts = _census()
    pairs = {}
    for label, (a, b, code) in _PAIRS.items():
        z = tuple("-0+".index(c) - 1 for c in code)
        g = _coefficients(a, b, z)
        scores = []
        for alpha in (.2, .4, .8):
            va, wa = _values(a, z, alpha)
            vb, wb = _values(b, z, alpha)
            scores.append(dict(alpha=alpha, q_difference=va-vb, rival_difference=wa-wb))
        pairs[label] = dict(a=a, b=b, z=list(z), points_a=[50+49*v for v in _payoffs(a, z)],
                            points_b=[50+49*v for v in _payoffs(b, z)],
                            quadratic=list(g), direction=_classify(g), scores=scores)
    return dict(
        design="Eight forced choices then one probe. Reset each series. Arm 1=-1, 2=+1. "
               "Points=50+49*arm*z. Reverse by negating z. Same z fixes every common time kernel.",
        contrast="If log odds = 2*V + history bias unchanged by reversal, half the difference "
                 "of forward and reversed A-B log odds is twice the forward V difference.",
        comparison="Average P1,P2 equally to cancel linear raw-reward rules. S,H separately "
                   "have identical payoffs within pair. H challenges the fixed rival W. "
                   "Constructed contrasts, no human observations or uniqueness claim.",
        search="A<B, four of each arm, same last two actions, final arm 2 and same switch "
               "count. Ternary z, zero sum and last zero. Same per-arm payoff histograms. "
               "Count both signs. For identical payoff paths classify the quadratic in "
               "r=1-alpha after removing alpha**2 over [0.2,0.8]. P2 is reoriented.",
        admissible=feasible, identical_payoffs=dict(matched), best_abs_at_point_four=best,
        best_count=ties, examples=pairs, windows=_windows(counts),
    )


def study() -> dict:
    """Return a finite, aggregate-only report for the frozen synthetic design."""
    rows = []
    for rho in (0., .25, .5, .75, 1.):
        short, a, b, long = (_clock(d, n, rho) for d, n in _CELLS)
        rows.append(dict(rho=rho, diagonal=[short, long], **_constraint(a, b),
                         reject_a_greater=_power(_N, a, b)))
    high, low = _p(2), _p(9)
    x, y = round(_N*high), round(_N*low)
    cuts, sizes = _cutoffs(_N)
    high_low, low_high = _kl(high, low), _kl(low, high)
    return dict(
        synthetic=True,
        design=dict(diagonal=[[2, 4], [9, 8]], a=[2, 8], b=[9, 4], contrast="A minus B",
                    phi_4=2, phi_8=9, clock="rho*D+(1-rho)*phi(N)",
                    response="sigmoid(3.25/(1+2**(t/6.5)))",
                    constraint="A age = 9-7*rho, B age = 2+7*rho, sum = 11",
                    scope="Known probabilities. The diagonal leaves rho unidentified."),
        grid=rows, zero_contrast_counterexample=_constraint(_p(4), _p(4)),
        latent=_latent_clock(),
        pure_models=dict(
            units="other endpoint's excess loss per binary outcome in A, B order, "
                  "equal cell weights and identical Brier excess in each cell",
            calendar_truth_kl_nats=[high_low, low_high], count_truth_kl_nats=[low_high, high_low],
            mean_kl_nats=(high_low+low_high)/2, excess_brier=(high-low)**2),
        fisher=dict(
            n_per_cell=_N, alpha=1/_DENOMINATOR, direction="A > B fixed before observation",
            illustrative_counts=[x, y], total=x+y, critical_a=cuts[x+y],
            conditional_p=_fisher(_N, x, y), reversed_counts_p=_fisher(_N, y, x),
            conditional_size=sizes[x+y], max_conditional_size=max(sizes),
            type_i_equal_probability=_p(5.5), type_i=rows[2]["reject_a_greater"],
            type_i_at_half=_power(_N, .5, .5),
            calendar_truth_power=rows[-1]["reject_a_greater"],
            count_truth_rejection=rows[0]["reject_a_greater"],
            scope="Independent binomial groups, one response per unit. Rounded counts "
                  "are an illustration. These calculations do not establish human-study power."),
        content_overlap=_overlap(), forced_history=_forced())
