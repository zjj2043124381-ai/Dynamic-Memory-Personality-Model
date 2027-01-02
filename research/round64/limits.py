"""Five exploratory, synthetic bounds. No learner rows, trained model or IO.

The fixtures have different denominators, objectives and prices. In particular
a retrieval can predict well while exceeding its authority. A mathematical
upper envelope using future outcomes does not define an online policy.
"""

from fractions import Fraction as F
from itertools import combinations
from math import ceil


# Positive losses and recovery in micro-units. Potential gains are assumed
# known, additive and simultaneously attainable. No repeat admissions.
LOSS = (160, 140, 120, 100, 80, 60, 40, 20)
IMMEDIATE = (60, 50, 70, 45, 35, 25, 15, 10)
LATER = (20, 20, 40, 25, 20, 15, 10, 5)
DEBT_CAP, SPENT_CAP, FEE = 620, 660, 10


def repair(seats, universal=False):
    """One-based synthetic positions. A universal delayed gain is paid once."""
    if len(set(seats)) != len(seats) or any(i not in range(1, 9) for i in seats):
        raise ValueError("expected distinct positions in 1..8")
    first = [loss - (IMMEDIATE[i] if i + 1 in seats else 0)
             for i, loss in enumerate(LOSS)]
    final = [x - (LATER[i] if universal or i + 1 in seats else 0)
             for i, x in enumerate(first)]
    debt = sum(final)
    charged = sum(first) + FEE * len(seats)
    return dict(seats=list(seats), debt=debt, charged=charged,
                recovery=(sum(LOSS) - debt) / sum(LOSS),
                worst_two=sum(sorted(final)[-2:]) / 2,
                feasible=debt <= DEBT_CAP and charged <= SPENT_CAP)


def frontier(k):
    """Maximize share of loss recovered while minimizing final worst-two loss."""
    rows = [repair(group) for group in combinations(range(1, len(LOSS) + 1), k)]
    valid = [row for row in rows if row["feasible"]]

    def dominates(a, b):
        x = (a["debt"], a["worst_two"])
        y = (b["debt"], b["worst_two"])
        return x != y and all(i <= j for i, j in zip(x, y))

    return dict(total=len(rows), feasible=len(valid),
                frontier=[b for b in valid if not any(dominates(a, b) for a in valid)])


# A-short, A-long, B-short, B-long. Each cell has the same composition.
# Per-person service gains in micro-units. Unserved factual gain is zero.
OBSERVED = (20, 10, -5, -10)
SERVED, UNSEEN, OFF = 8, 4, 8
SUPPORT = (-20, 20)


def service_bounds(means):
    """Sharp under separate bounded support, no MAR or cross-cell coupling.

    Only the 8 served outcomes per cell are observed. Changing service for
    the other 4 eligible or 8 ineligible people is counterfactual. Completely
    unserved strata lack positivity even with randomization within eligibility.
    """
    n = len(means)
    total = SERVED * sum(means)
    current = total / (n * (SERVED + UNSEEN + OFF))

    def bounds(missing):
        return [(total + n * missing * x) / (n * (SERVED + missing))
                for x in SUPPORT]

    return dict(served=total / (n * SERVED), current_all=current,
                eligible_if_served=bounds(UNSEEN), all_if_served=bounds(UNSEEN + OFF))


# Eight query slots at each layer. Event 1 returns its replacement version.
# Event 4 is the old version of 1. Event 8 replays event 3. The two neighbors
# are distinct, same-context but unauthorized under the exact-only policy.
TRUTH = (1, 0, 1, 0, 1, 0, 0, 1)
EVENTS = (("exact", 1), ("exact", 0), ("exact", 1), ("obsolete", 0),
          ("withdrawn", 1), ("neighbor", 0), ("neighbor", 0), ("replay", 1))


def retrieval(flip=False):
    """Predict before seeing truth. Flip only neighbor outcomes for sensitivity.

    p=.8/.2 for returned 1/0. Relative to p=.5, Brier gains including .01
    per use are +.20 or -.40. Abstention is free. Misuse denominator is
    accepted records. Per-query gain and coverage always divide by eight.
    """
    result = {}
    for layer, excluded in (
            ("exact", {"obsolete", "withdrawn", "neighbor", "replay"}),
            ("with_neighbors", {"obsolete", "withdrawn", "replay"}),
            ("all", set()), ("no_replay", {"replay"})):
        accepted = [(kind, value, truth ^ int(flip and kind == "neighbor"))
                    for (kind, value), truth in zip(EVENTS, TRUTH, strict=True)
                    if kind not in excluded]
        n = len(accepted)
        hits = sum(y == v for _, v, y in accepted)
        gain = (20 * hits - 40 * (n - hits)) / 100
        result[layer] = dict(accepted=n, coverage=n / len(EVENTS), hits=hits,
                             prediction_error=(n - hits) / n, gain=gain,
                             per_query=gain / len(EVENTS),
                             forbidden_exact=sum(k != "exact" for k, _, _ in accepted) / n,
                             forbidden_neighbors_allowed=sum(k not in ("exact", "neighbor")
                                                             for k, _, _ in accepted) / n)
    return result


# Abstract cost units. A single deletion reaches two summaries and a cache.
# Traversing the feedback edge must not charge the first summary twice.
EDGES = ((0, 1), (0, 2), (1, 3), (2, 3), (3, 1))


def closure_cost():
    seen, queue = set(), [0]
    cost = 0
    while queue:
        node = queue.pop()
        if node in seen:
            continue
        seen.add(node)
        cost += 20
        for src, dest in EDGES:
            if src == node:
                cost += 3
                queue.append(dest)
    return cost


def price(retrain=False, shared=False):
    """Both arms pay 100 updates of 100. Index build is 50000, lookup 1.

    Full scan reads 10000 items and removes the seed for 1. When shared it
    additionally maintains the same descendants. One misuse costs 200,
    at most one retrain costs 120000. These are bounded fixture assumptions,
    not upper bounds on production costs or proof of erasure.
    """
    extra = closure_cost() + 200 + 120000 * int(retrain)
    index = 50000 + 100 * 100 + extra
    scan = 100 * 100 + 1 + (extra if shared else 0)
    return dict(fixed_index=index, fixed_scan=scan,
                min_queries=max(1, ceil(F(index - scan, 10000 - 1))),
                index_minus_scan={str(n): index - scan - 9999 * n for n in (1, 6, 18)})


# Full-population contrast in micro-Brier per person. Gains are +8 on a
# previously shared bank, -4 on local new questions, identically at each
# school. Allocation is a separate 30-seat exercise with zero to non-users.
BANK = ((160, 40), (50, 50), (10, 40))


def allocation(seats):
    """Each seat costs one resource unit. Only composition counts are known.

    Expectations assume uniform sampling within schools. Endpoint assignments
    are attainable under unrestricted selection and the given supply.
    """
    if sum(seats) != 30 or len(seats) != len(BANK):
        raise ValueError("expected three school quotas totaling 30")
    low = high = fair = 0
    expected = F(0)
    need = []
    for quota, (shared, new) in zip(seats, BANK):
        if not 0 < quota <= shared + new:
            raise ValueError("invalid quota")
        min_shared = max(0, quota - new)
        max_shared = min(quota, shared)
        threshold = max(min_shared, ceil(F(quota, 3)))
        need.append(threshold)
        expected += quota * F(8 * shared - 4 * new, shared + new)
        low += 12 * min_shared - 4 * quota
        high += 12 * max_shared - 4 * quota
        fair += 12 * threshold - 4 * quota
        if threshold > max_shared:
            raise ValueError("fair selection infeasible")
    return dict(seats=list(seats), random_expected_total=float(expected),
                total_range=[low, high], shared_for_nonnegative=need,
                min_total_nonnegative_each_school=fair)


def schools():
    means = [F(8 * s - 4 * n, s + n) for s, n in BANK]
    ab = (2 * means[0] + means[1]) / 3
    total = sum(s + n for s, n in BANK)
    return dict(school_means=list(map(float, means)),
                pooled=sum(8 * s - 4 * n for s, n in BANK) / total,
                equal_school=float(sum(means) / 3), all_nonnegative=min(means) >= 0,
                common_shared_share_for_zero=str(F(4, 8 + 4)),
                c_share_for_zero_at_a_b_2_to_1=str(ab / (ab - means[2])),
                equal_seats=allocation((10, 10, 10)), proportional_seats=allocation((17, 9, 4)))


def report():
    """No real records, parameter selection or external performance claim."""
    return dict(status="PARTIAL", release="BLOCKED", synthetic=True, exploratory=True,
                repair={str(k): frontier(k) for k in (1, 2, 3)},
                universal_later=[repair(pair, True) for pair in ((1, 2), (1, 3))],
                partial_identification=dict(all=service_bounds(OBSERVED),
                                            school_a=service_bounds(OBSERVED[:2]),
                                            school_b=service_bounds(OBSERVED[2:])),
                retrieval=retrieval(), reversed_neighbors=retrieval(True),
                price=dict(one_misuse=price(), with_retraining=price(True),
                           shared_retraining=price(True, True)), schools=schools())
