"""Frozen forecasts and finite-sample checks on a fixed synthetic panel.

Each entry counts x = (2*y - 1)*sign = +1 at lags 2 and 10 days. Scores
are mean natural-log losses. No future window ever changes a fitted model.
"""

from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from math import comb, exp, factorial, fsum, log, prod
from statistics import fmean

from .memory import sigmoid
from .simulation import Trial, _fit, _probability


LAGS = (2, 10)
N = 16
D = (27, 22)  # 32 trials per lag in development, 16 elsewhere.
H = ((12, 8),) * 4 + ((15, 14),) * 4
W1 = ((12, 8), (13, 7), (13, 9), (12, 9), (15, 14), (15, 13), (14, 13), (16, 14))
W2 = ((13, 7), (13, 8), (13, 10), (14, 9), (14, 12), (15, 12), (14, 13), (15, 14))
BASELINES = ("G", "B", "I")
DELTA = 0.001


def _logit(p):
    return log(p / (1 - p))


def _select(row, n):
    # By sign symmetry x=+1 has probability _probability(h, 1, t).
    return _fit([Trial(1, t, int(j < k)) for t, k in zip(LAGS, row) for j in range(n)])


def _intercept(row, logits):
    # The score is zero when fitted and observed totals agree. These two
    # endpoints put both probabilities below or above the observed mean.
    target = sum(row) / (2 * N)
    lo, hi = _logit(target) - max(logits), _logit(target) - min(logits)
    for _ in range(60):
        mid = (lo + hi) / 2
        if fmean(sigmoid(z + mid) for z in logits) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _curve(h):
    return [_probability(h, 1, t) for t in LAGS]


def _fit_panel():
    shared = _select(D, 32)
    personal = [_select(row, N) for row in H]
    base = [k / 32 for k in D]
    logits = list(map(_logit, base))
    offsets = [_intercept(row, logits) for row in H]
    probs = {
        "G": [_curve(shared) for _ in H],
        "B": [base.copy() for _ in H],
        "I": [[sigmoid(z + b) for z in logits] for b in offsets],
        "P": [_curve(h) for h in personal],
    }
    return {"G_h": shared, "P_h": personal, "I_offsets": offsets, "probabilities": probs}


def _cell_loss(k, p, n=N):
    return -(k * log(p) + (n - k) * log(1 - p)) / n


def _loss(row, probs):
    return fmean(map(_cell_loss, row, probs))


def _permutation(windows, probs):
    # Assign the two history types to whole people, keeping both futures
    # together. Under exchangeability each 4+4 assignment is equally likely.
    types = list(dict.fromkeys(map(tuple, probs["P"])))
    observed = tuple(i for i, p in enumerate(probs["P"]) if tuple(p) == types[0])
    gains = [[fmean(_loss(w[i], probs["B"][i]) - _loss(w[i], p) for w in windows)
              for p in types] for i in range(len(H))]

    def statistic(group):
        return fmean(row[int(i not in group)] for i, row in enumerate(gains))

    actual = statistic(observed)
    values = [statistic(g) for g in combinations(range(len(H)), len(observed))]
    tail = sum(v >= actual for v in values)
    return {"observed": actual, "assignments": len(values), "ties": values.count(actual),
            "at_least": tail, "p": tail / len(values), "mean": fmean(values),
            "min": min(values), "max": max(values)}


def _deployment(rows, baseline, personal):
    # Every edited gain is affine in the long-lag weight, so it suffices to
    # check both endpoints. At either endpoint, a flip changes gain by a
    # fixed weighted log-odds difference. The largest reductions come first.
    def endpoint(weight):
        terms, edits = [], []
        for i, (row, x, p) in enumerate(zip(rows, baseline, personal), 1):
            for t, k, q, r, w in zip(LAGS, row, x, p, (1 - weight, weight)):
                terms.append(w * (_cell_loss(k, q) - _cell_loss(k, r)))
                slope = _logit(r) - _logit(q)
                step = -1 if slope > 0 else 1
                capacity = k if step < 0 else N - k
                edits.append((abs(slope) * w / (N * len(rows)), i, t, step, capacity))
        gain = fsum(terms) / len(rows)
        value, flips, witness = gain, 0, []
        for drop, i, t, step, capacity in sorted(edits, key=lambda e: -e[0]):
            used = 0
            while value > DELTA and used < capacity and drop > 0:
                value -= drop
                used += 1
            if used:
                flips += used
                witness.append({"person": i, "lag": t, "change": step * used})
        return {"long_weight": weight, "gain": gain, "flips": flips if value <= DELTA else None,
                "after": value, "witness": witness}

    ends = [endpoint(w) for w in (0.2, 0.8)]
    worst = min(ends, key=lambda e: e["gain"])
    minimum = min(e["flips"] for e in ends if e["flips"] is not None)
    return {"worst_gain": worst["gain"], "worst_weight": worst["long_weight"],
            "min_flips": minimum, "endpoints": ends}


def _convolve(left, right):
    out = Counter()
    for i, a in left.items():
        for j, b in right.items():
            out[i + j] += a * b
    return out


def _conditional(windows, personal):
    # Under conditionally independent trials with logit(q_iwt)=a_iw+b_wt,
    # fixing each person's total and each window's short count removes both
    # nuisance terms. Select the direction from H alone, before seeing W1/W2.
    slopes = [_logit(s) - _logit(l) for s, l in personal]
    group = [i for i, slope in enumerate(slopes) if slope == max(slopes)]
    mass, observed = {0: 1}, 0
    for rows in windows:
        sides = [{0: 1}, {0: 1}]
        for i, row in enumerate(rows):
            m = sum(row)
            ways = {k: comb(N, k) * comb(N, m - k)
                    for k in range(max(0, m - N), min(m, N) + 1)}
            side = int(i in group)
            sides[side] = _convolve(sides[side], ways)
        short = sum(row[0] for row in rows)
        observed += sum(rows[i][0] for i in group)
        window = {k: v * sides[0][short - k] for k, v in sides[1].items() if short - k in sides[0]}
        mass = _convolve(mass, window)
    total = sum(mass.values())
    tail = sum(v for k, v in mass.items() if k >= observed)
    # Keep the observed margins fixed. Under a common between-group difference
    # in short-vs-long log odds, a count k gets the multiplier exp(theta * k).
    # This illustrative power assumes the two fitted types really are correct.
    theta = max(slopes) - min(slopes)
    cutoff, reject = None, 0
    for k in sorted(mass, reverse=True):
        if 40 * (reject + mass[k]) > total:  # inclusive right tail at alpha .025
            break
        cutoff, reject = k, reject + mass[k]
    top = max(mass)
    tilted = {k: v * exp(theta * (k - top)) for k, v in mass.items()}
    alt_reject = fsum(v for k, v in tilted.items() if cutoff is not None and k >= cutoff)
    return {"group": [i + 1 for i in group], "observed": observed,
            "expected": sum(k * v for k, v in mass.items()) / total,
            "tail_mass": tail, "total_mass": total, "p": tail / total,
            "fixed_margin_sensitivity": dict(alpha=.025, critical_count=cutoff,
                                             size=reject/total, log_odds_contrast=theta,
                                             power=alt_reject/fsum(tilted.values()))}


def _bootstrap(matrix):
    # Columns are W1:G,B,I then W2:G,B,I. Each resampled person carries all
    # six columns. Enumeration is exact for the empirical bootstrap. Population
    # coverage of the resulting simultaneous lower bounds is only approximate.
    n = len(matrix)
    columns = list(zip(*matrix))
    means = list(map(fmean, columns))
    weighted = []
    for sample in combinations_with_replacement(range(n), n):
        multiplicity = factorial(n) // prod(factorial(k) for k in Counter(sample).values())
        maximum = max(fmean(col[i] for i in sample) - mu for col, mu in zip(columns, means))
        weighted.append((maximum, multiplicity))
    cumulative = 0
    for c, count in sorted(weighted):
        cumulative += count
        if 20 * cumulative >= 19 * n**n:
            break
    return {"frequency_vectors": len(weighted), "ordered_samples": sum(k for _, k in weighted),
            "c": c,
            "lower": [mu - c for mu in means]}


def _finite_history():
    """Integrate over all count pairs and future outcomes, with n trials per lag."""
    types = [_curve(1.5), _curve(12)]
    q = list(map(fmean, zip(*types)))
    result = {"Q": q, "two_type": [], "homogeneous": []}
    for n in (1, 4, 16):
        def mass(row, probs):
            return prod(comb(n, k) * p**k * (1 - p)**(n - k) for k, p in zip(row, probs))

        histories = []
        for row in product(range(n + 1), repeat=2):
            # Equal prior odds cancel. S retains this prior even under homogeneity.
            a, b = (mass(row, p) for p in types)
            s = [(a * x + b * y) / (a + b) for x, y in zip(*types)]
            histories.append((row, _curve(_select(row, n)), s))
        for world, truths in (("two_type", types), ("homogeneous", [q])):
            weights = []
            terms = {x: [] for x in ("Q", "P", "S", "oracle")}
            for truth in truths:
                for row, personal, posterior in histories:
                    weight = mass(row, truth) / len(truths)
                    weights.append(weight)
                    for x, probs in zip(terms, (q, personal, posterior, truth)):
                        risk = fmean(_cell_loss(r, p, 1) for r, p in zip(truth, probs))
                        terms[x].append(weight * risk)
            risks = {x: fsum(values) for x, values in terms.items()}
            result[world].append({
                "n": n, "risks": risks, "mass_error": abs(fsum(weights) - 1),
                "gains": {x: risks["Q"] - risk for x, risk in risks.items()},
            })
    return result


# Separate four-person example. Each half-row is one indivisible recontact.
_RECORDED = ("10101010", "100TT0T0", "101TDDDD", "DDDDDDDD")
_PERSONAL = (.8, .3, .8, .3)


def _bounds(record):
    """Sharp planned-panel log gain. Both models see the same outcome."""
    low, high = [], []
    for i, answer in enumerate(record):
        p = _PERSONAL[i % 4]
        gains = (log((1 - p) / .4), log(p / .6))
        if answer in "TD":
            low.append(min(gains))
            high.append(max(gains))
        else:
            low.append(gains[int(answer)])
            high.append(gains[int(answer)])
    return fmean(low), fmean(high)


def _message_limits(segments, joints, oracle, den, full):
    """Only the visit planner is information-limited. Adjudication sees both visits."""
    from math import lcm

    # Scale all three scenarios to exact integer masses.
    common = lcm(*den)
    oracle = tuple(x*(common//d) for x, d in zip(oracle, den))
    scaled = {k: tuple(x*(common//d) for x, d in zip(v, den)) for k, v in joints.items()}

    def dot(a, b):
        return sum(x*y for x, y in zip(a, b))

    def values(first, prior):
        actions = [b for b in segments if b != first]
        return {a: [dot(scaled[first, a, b], prior) for b in actions]
                for a in product((0, 1), repeat=len(segments[first]))}

    def favorable(first, a):
        return sum(x == 1-i%2 for x, i in zip(a, segments[first]))

    def lower(kind, prior):
        """Optimize for one prior. No randomization can beat this Bayes value."""
        best = 0
        for first in segments:
            rows = values(first, prior)
            if kind == "binary":
                # Two messages can point to any two actions. Pick the better
                # of these separately at every possible first observation.
                for i, j in combinations(range(len(segments)-1), 2):
                    best = max(best, sum(max(v[i], v[j]) for v in rows.values()))
            else:
                by_key = {}
                for a, v in rows.items():
                    n = favorable(first, a)
                    h = {"none": 0, "first": a[0], "count": n, "parity": n % 2}[kind]
                    by_key.setdefault(h, []).append(v)
                best = max(best, sum(max(map(sum, zip(*group))) for group in by_key.values()))
        return Fraction(dot(oracle, prior) - best, common*sum(prior))

    def risk(first, decision):
        selected = [scaled[first, a, decision(a)] for a in product((0, 1), repeat=4)]
        return [Fraction(t-sum(v), common) for t, v in zip(oracle, zip(*selected))]

    def mix(a, b, p):
        return max((1-p)*x + p*y for x, y in zip(a, b))

    # D1 and D2 are both possible starting segments. The segment name is
    # retained, so it can identify which code runs, without a separate seed.
    first = risk("D1", lambda a: "D2" if a[0] else "C2")
    flip = risk("D1", lambda a: "D2" if a[0] else "B2")
    plain = risk("D2", lambda a: "D1" if a[0] else "C2")
    special = ((0, 0, 1, 0), (0, 1, 0, 1), (1, 0, 0, 0))
    custom = risk("D1", lambda a: "B2" if a in special else "D2")
    p, q = Fraction(7879, 165720), Fraction(15758, 296703)
    count_rule = ("B1", "C2", "C2", "D2", "D2")
    candidates = {
        "none": max(risk("D1", lambda a: "D2")),
        "first": mix(first, flip, p),
        "count": max(risk("D1", lambda a: count_rule[favorable("D1", a)])),
        "parity": max(risk("D1", lambda a: "D2" if favorable("D1", a) % 2 else "C2")),
        "binary": mix(plain, custom, q),
    }
    for name, candidate in candidates.items():
        prior = {"first": (113, 10935, 0), "binary": (0, 387, 20)}.get(name, (0, 0, 1))
        if lower(name, prior) != candidate:
            raise ArithmeticError("message policy and prior bound disagree")
    # The full policy uses only three second choices after D1, two after D2.
    if not full < candidates["binary"]:
        raise ArithmeticError("third message not shown necessary")
    checked = _fixed_encoder_check(values, segments, oracle, common, candidates["first"])
    return dict(regrets={k: str(v) for k, v in candidates.items()},
                three_messages=str(full), first_bit_coin=str(p), binary_start_D1=str(q),
                fixed_start_post_coin=str(candidates["first"]), partitions_checked=checked,
                scope="Fixed start plus post-coin assumes a deterministic encoder. "
                      "No claim about arbitrary stochastic encoders without shared randomness.")


def _fixed_encoder_check(values, segments, oracle, common, target):
    """Certify a fixed first segment, fixed binary encoder, randomized decoder.

    Each partition may have a different lower-bound prior. For that prior,
    a pure action maximizes the weighted success mass in each of the cells.
    Symmetry of the two messages lets us hold the first outcome in cell 0.
    """
    total = 0
    for first in segments:
        size = 2**(2**len(segments[first])-1)
        total += size
        remaining = range(size)
        for prior in ((0, 0, 1), (1, 0, 0), (0, 1, 0), (113, 10935, 0),
                      (0, 387, 20), (0, 79, 1)):
            if not remaining:
                break
            rows = list(values(first, prior).values())
            all_mass = tuple(map(sum, zip(*rows)))
            limit = sum(a*b for a, b in zip(oracle, prior))*target.denominator
            limit -= common*sum(prior)*target.numerator
            keep = []
            for mask in remaining:
                one = [0]*len(all_mass)
                # Ignore the first possible outcome, whose message is fixed.
                bits = mask
                while bits:
                    bit = bits & -bits
                    row = rows[bit.bit_length()]
                    one = [x+y for x, y in zip(one, row)]
                    bits -= bit
                best = max(one) + max(x-y for x, y in zip(all_mass, one))
                if best*target.denominator > limit:
                    keep.append(mask)
            remaining = keep
        if remaining:
            raise ArithmeticError("some binary partitions lack a certificate")
    return total


def _robust_recontact(scenarios, segments, reveals, joints, results):
    """Regret against a planner who knows the scenario before either visit.

    One action per observation, shared across all three scenarios. Randomness
    is private and the scenario is fixed before the plan is drawn.
    """
    denominators = tuple(results[s]["denominator"] for s in scenarios)
    oracle = tuple(max(results[s]["adaptive_mass_by_first"].values()) for s in scenarios)
    zeros = (0,) * len(scenarios)

    def add(u, v):
        return tuple(x + y for x, y in zip(u, v))

    def nondominated(rows):
        kept = []
        # A lexicographically later (smaller) row cannot dominate a kept row.
        for row in sorted(set(rows), reverse=True):
            if not any(all(a >= b for a, b in zip(other, row)) for other in kept):
                kept.append(row)
        return kept

    def regrets(row):
        return tuple(Fraction(a - v, d) for a, v, d in zip(oracle, row, denominators))

    all_rows = []
    policies = {}
    for first in segments:
        rows = [zeros]
        rule = zeros
        for a in reveals(first):
            bits = tuple(a.values())
            actions = {b: joints[first, bits, b] for b in segments if b != first}
            rows = nondominated(add(row, v) for row in rows for v in actions.values())
            # A candidate implementable rule. Only the raw first answers are known.
            if first in ("D1", "D2"):
                target = ("D1" if first == "D2" else "D2") if bits[0] else "C2"
                if first == "D1" and bits == (0, 0, 1, 0):
                    target = "B2"
                rule = add(rule, actions[target])
        all_rows.extend(rows)
        if first in ("D1", "D2"):
            policies[first] = rule
    frontier = nondominated(all_rows)
    losses = [regrets(row) for row in frontier]
    fixed = zip(*(results[s]["fixed_mass"].values() for s in scenarios))
    fixed_min = min(max(regrets(row)) for row in fixed)
    pure_min = min(map(max, losses))

    # Intersect the fair and T/D regret lines. An exact supporting plane
    # certifies optimality even over mixtures of all contingent plans.
    left, right = (regrets(policies[i]) for i in ("D1", "D2"))
    slope = tuple(a - b for a, b in zip(left, right))
    p = (right[1] - right[0]) / (slope[0] - slope[1])
    upper = max(b + p * d for b, d in zip(right, slope))
    lower = min((5 * a + 126 * b + 5 * c) / 136 for a, b, c in losses)
    if not 0 <= p <= 1 or lower != upper:
        raise ArithmeticError("recontact policy and dual bound disagree")
    return {
        "scenario_order": list(scenarios),
        "frontier": [[str(Fraction(v, d)) for v, d in zip(row, denominators)]
                     for row in frontier],
        "joint_actions": len(joints),
        "messages": _message_limits(segments, joints, oracle, denominators, upper),
        "fixed_regret": str(fixed_min), "deterministic_regret": str(pure_min),
        "randomized_regret": str(upper), "lower_bound": str(lower),
        "probability_D1": str(p),
        "rule": "D1 else D2 first. If D1=0010 visit B2. Otherwise visit "
                "the other D segment when the first bit is 1, else C2.",
    }


def _partition_limit(groups, value, *, private=False):
    """Max correlated-scenario mass for at most m messages.

    A refinement only expands the sets of safely decidable outcomes. Under
    the no-singleton condition, groups larger than three can always be split
    into pairs and triples when bounding the best attainable score.
    """
    n = len(groups)

    @lru_cache(None)
    def score(mask):
        subset = tuple(e for i, g in enumerate(groups) if mask & (1 << i) for e in g)
        return value(subset)

    @lru_cache(None)
    def solve(mask, budget):
        if mask == 0:
            return 0
        if not budget:
            return -1
        bit = mask & -mask
        rest = mask ^ bit
        best = -1
        if private:
            choices = [1 << j for j in range(n) if rest & (1 << j)]
            parts = choices + [u | v for u, v in combinations(choices, 2)]
        else:
            parts, part = [], rest
            while True:
                parts.append(part)
                if not part:
                    break
                part = (part-1) & rest
        for part in parts:
            tail = solve(rest ^ part, budget-1)
            if tail >= 0:
                best = max(best, score(bit | part) + tail)
        return best

    if private:
        return solve((1 << n)-1, n//2)
    return [solve((1 << n)-1, m) for m in range(1, 9)]


def _shared_summary(record, segments, scenarios, mass, reveals, result):
    """Both planner and judge lose the first raw answer, keeping one code.

    Any claim must hold for EVERY first answer represented by the observed
    message. The chosen second segment itself does not narrow this set.
    All probabilities below use a common denominator per scenario.
    """
    den = (256, 6**8, 512)
    factor = tuple(result[s]["denominator"]//d for s, d in zip(scenarios, den))
    oracle = tuple(max(result[s]["adaptive_mass_by_first"].values())//f
                   for s, f in zip(scenarios, factor))

    def add(rows):
        return tuple(map(sum, zip(*rows)))

    def regret(row):
        return max(Fraction(a-b, d) for a, b, d in zip(oracle, row, den))

    def weighted(row):
        return 14*row[1] + 3645*row[2]

    counts, maxima, pair_loss, supports = {}, {}, {}, {}
    private_limits = {}
    paths = 0
    for first in segments:
        actions = tuple(j for j in segments if j != first)
        wins, weight = {}, {}
        for a in reveals(first):
            s = "".join(map(str, a.values()))
            wins[s], weight[s] = {}, {}
            for j in actions:
                accepted, joint = set(), {}
                for t, b in enumerate(reveals(j)):
                    visible = {**a, **b}
                    row = list(record)
                    for i, y in visible.items():
                        row[i] = str(y)
                    lo, hi = _bounds(row)
                    if hi <= 0:
                        raise ArithmeticError("this example assumes no negative verdicts")
                    paths += 1
                    if lo > 0:
                        accepted.add(t)
                    joint[t] = tuple(mass(visible, h)//f for h, f in zip(scenarios, factor))
                wins[s][j] = frozenset(accepted)
                weight[s][j] = joint

        def value(group, j):
            agreed = frozenset.intersection(*(wins[s][j] for s in group))
            if not agreed:
                return (0, 0, 0)
            return add(weight[s][j][t] for s in group for t in agreed)

        signatures, equivalent = {}, {}
        for s in wins:
            signature = tuple(wins[s][j] for j in actions)
            c = tuple(tuple(v[2] for v in weight[s][j].values()) for j in actions)
            signatures.setdefault(signature, []).append(s)
            equivalent.setdefault((signature, c), []).append(s)
        counts[first] = len(signatures)
        # For a C-only upper bound, identical rows may be moved together
        # to their highest-scoring existing group without shrinking its wins.
        def best_c(group):
            return max(value(group, j)[2] for j in actions)

        maxima[first] = _partition_limit(list(equivalent.values()), best_c)

        def support(group):
            return max(weighted(value(group, j)) for j in actions)

        supports[first] = sum(support([s]) for s in wins)
        if first in ("D1", "D2"):
            private_limits[first] = _partition_limit([[s] for s in wins], best_c, private=True)
            reps = [v[0] for v in equivalent.values()]
            if len(reps) != 10:
                raise ArithmeticError("ten separate representatives required")
            pair_loss[first] = min(support([x])+support([y])-support([x, y])
                                   for x, y in combinations(reps, 2))
        else:
            private_limits[first] = sum(best_c([s]) for s in wins)
        if first != "D1":
            continue

        d = {s: len(wins[s]["D2"]) for s in wins}
        faithful = sum(best_c(g) for g in signatures.values())
        if (len(set(d.values())) != counts[first]
                or any(len({d[s] for s in g}) != 1 for g in signatures.values())):
            raise ArithmeticError("d is not sufficient to identify the decision rule")
        private_groups = {
            "C2": ("0000 0011 0110", "0001 0100", "0101 0111"),
            "D2": ("0010 1000 1010", "1001 1100", "1011 1110", "1101 1111"),
        }
        groups = [(g.split(), j) for j, gs in private_groups.items() for g in gs]
        if (sorted(s for g, _ in groups for s in g) != sorted(wins)
                or min(len(g) for g, _ in groups) < 2):
            raise ArithmeticError("invalid no-singleton code")
        private_row = add(value(g, j) for g, j in groups)

        def rule(s, m):
            level, bit = d[s], s[0]
            if m >= 5 and level == 15:
                return 15, "D2"
            if m >= 8 and level == 11:
                return 11, "C2"
            if m >= 2 and level >= 10:
                return 10, "D2"
            if m >= 3 and level == 5:
                return 5, "D2" if m >= 6 and bit == "1" else "C2"
            if m >= 7 and level == 3:
                return 3, "D2"
            return (1 if m >= 4 and level else 0), "C2"

        rows = []
        for m in range(1, 9):
            code = {}
            for s in wins:
                code.setdefault(rule(s, m), []).append(s)
            if len(code) != m:
                raise ArithmeticError("unexpected number of messages")
            rows.append(add(value(g, j) for (_, j), g in code.items()))

        mixed = []
        for m, p in ((9, Fraction(541, 5832)), (10, Fraction(7879, 49572))):
            code = {}
            for s in wins:
                bit = "0" if m == 9 and d[s] == 1 else s[0]
                code.setdefault((d[s], bit), []).append(s)
            if len(code) != m:
                raise ArithmeticError("invalid two-endpoint code")
            endpoints = []
            for switch in ("C2", "B2"):
                endpoints.append(add(
                    value(g, switch if token == (11, "0") else ("C2" if token[1] == "0" else "D2"))
                    for token, g in code.items()))
            avg = [(1-p)*a+p*b for a, b in zip(*endpoints)]
            mixed.append(dict(states=m, coin=str(p), endpoints=list(map(list, endpoints)),
                              singles=sum(len(g) == 1 for g in code.values()),
                              risk=str(regret(avg))))

    # Independent certificates: a single scenario suffices for m <= 8;
    # for m=9,10 take a supporting linear combination of two scenarios.
    upper = list(map(max, zip(*maxima.values())))
    risks = [Fraction(oracle[2]-v, den[2]) for v in upper]
    nine = max(v-pair_loss.get(k, 0) for k, v in supports.items())
    for plan, w in zip(mixed, (nine, max(supports.values()))):
        lower = Fraction(weighted(oracle)-w, weighted(den))
        if lower != Fraction(plan["risk"]):
            raise ArithmeticError("message support certificate failed")
    privacy = max(private_limits.values())
    if (risks != list(map(regret, rows))
            or regret(private_row) != Fraction(oracle[2]-privacy, den[2])):
        raise ArithmeticError("correlated-scenario bound not attained")
    return dict(paths=paths, verdict_states=counts, d=d, oracle=list(oracle), denominators=list(den),
                plans=list(map(list, rows)), c_bounds=maxima, risks=list(map(str, risks)), supports=supports,
                pair_loss=pair_loss, mixed=mixed, faithful_seven_c=faithful,
                no_singleton=dict(code={k: list(v) for k, v in private_groups.items()},
                                  row=list(private_row), bound=privacy,
                                  risk=str(regret(private_row))))


def _recontact():
    record = "".join(_RECORDED)
    unknown = {i for i, ch in enumerate(record) if ch in "TD"}
    segments = {
        f"{'ABCD'[j // 8]}{1 + (j // 4) % 2}": sorted(unknown.intersection(range(j, j+4)))
        for j in range(0, 32, 4) if unknown.intersection(range(j, j+4))
    }
    # Marginalize unseen answers analytically. Use integer mass with a
    # common denominator across all possible second choices and histories.
    def mass(visible, scenario):
        left = len(unknown) - len(visible)
        if scenario == "timeout_vs_dropout":
            return 6**left * prod(
                5 if (record[i] == "T") == (y == int(i % 2 == 0)) else 1
                for i, y in visible.items())
        if scenario == "correlated":
            # Person D's two first answers agree with probability 3/4.
            both = 24 in visible and 28 in visible
            factor = (3 if visible[24] == visible[28] else 1) if both else 2
            return factor * 2**left
        return 2**left

    def reveals(key):
        indices = segments[key]
        for bits in product((0, 1), repeat=len(indices)):
            yield dict(zip(indices, bits))

    scenarios = ("fair", "timeout_vs_dropout", "correlated")
    result, joints = {}, {}
    for scenario in scenarios:
        fixed, adaptive = {}, {}
        den = mass({}, scenario)
        for first in segments:
            adaptive[first] = 0
            totals = Counter()
            for a in reveals(first):
                # Only the first observed segment may inform the next choice.
                values = {}
                for second in segments.keys() - {first}:
                    v = 0
                    for b in reveals(second):
                        visible = {**a, **b}
                        row = list(record)
                        for i, bit in visible.items():
                            row[i] = str(bit)
                        lo, hi = _bounds(row)
                        if lo > 0 or hi < 0:
                            v += mass(visible, scenario)
                    joints.setdefault((first, tuple(a.values()), second), []).append(v)
                    values[second] = v
                    totals[second] += v
                adaptive[first] += max(values.values())
            for second, v in totals.items():
                if first < second:
                    fixed[first + "+" + second] = v
        result[scenario] = {
            "denominator": den,
            "fixed": max(fixed.values()) / den,
            "adaptive": max(adaptive.values()) / den,
            "fixed_mass": dict(sorted(fixed.items())),
            "adaptive_mass_by_first": adaptive,
        }
    return dict(
        recorded=list(_RECORDED), shared=.6, personal=list(_PERSONAL),
        bounds=list(_bounds(record)), scenarios=result,
        shared_summary=_shared_summary(record, segments, scenarios, mass, reveals, result),
        robust=_robust_recontact(scenarios, segments, reveals, joints, result),
        meaning="Two distinct segments recovered exactly. Strict sign on all 32 "
                "planned answers. T=timeout, D=dropout. Fair independent bits unless "
                "T/D give favorable probabilities 5/6 and 1/6 respectively, or D1/D2 "
                "first bits agree with probability 3/4. Scenario probabilities plan "
                "recontact only; unknown outcomes remain unrestricted in the bounds.",
    )


def study():
    """Return the fixed audit as JSON-compatible objects, with one-based person IDs."""
    fit = _fit_panel()
    probs = fit["probabilities"]
    windows = {"W1": W1, "W2": W2}
    losses, gains, person_losses = {}, {}, {}
    matrix = [[] for _ in H]
    for name, rows in windows.items():
        scores = {x: list(map(_loss, rows, ps)) for x, ps in probs.items()}
        person_losses[name] = scores
        losses[name] = {x: fmean(values) for x, values in scores.items()}
        for i, vector in enumerate(matrix):
            vector.extend(scores[x][i] - scores["P"][i] for x in BASELINES)
    losses["mean"] = {x: fmean(losses[w][x] for w in windows) for x in probs}
    for w, values in losses.items():
        gains[w] = {x: values[x] - values["P"] for x in BASELINES}
    return {
        "synthetic": True, "delta": DELTA, "fit": fit, "losses": losses, "gains": gains,
        "columns": [f"{w}_{x}" for w in windows for x in BASELINES],
        "person_losses": person_losses, "person_gains": matrix,
        "permutation": _permutation(windows.values(), probs),
        "deployment": {x: _deployment(W2, probs[x], probs["P"]) for x in BASELINES},
        "conditional": _conditional(windows.values(), probs["P"]),
        "bootstrap": _bootstrap(matrix),
        "finite_history": _finite_history(), "recontact": _recontact(),
    }
