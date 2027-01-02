"""R65. Can *any* current probability protect this observed prefix?

At decision t let b_j be the previous cumulative signed loss of the deployed
predictor minus expert j. The next prediction q must obey, for both labels,

    q^2 <= U = min_j(cap - b_j - fee + x_j^2)
    (1-q)^2 <= V = min_j(cap - b_j - fee + (1-x_j)^2).

The first residual increases and the second decreases on [0,1]. The minimax
choice is their clipped intersection (1+U-V)/2. Its positive worst residual
is the smallest common extra allowance for THIS decision with prior losses
held fixed. It cannot erase an earlier breach. A conflict on a fresh first
step rules out a uniform bound on both possible continuations of that prefix.
Later conflicts are conditional on the observed fast policy history.
No optimization over unobserved trajectories or causal claims.
"""
from collections import Counter
from math import fsum, isfinite, sqrt
from numbers import Real


CAP = .008
TOL = 1e-12
EXPERTS = ("base", "logit", "window")


def _number(x):
    if not isinstance(x, Real) or isinstance(x, bool) or not isfinite(x):
        raise ValueError("expected finite real input")
    return float(x)


def _prob(x):
    p = _number(x)
    if not 0 <= p <= 1:
        raise ValueError("probability outside [0,1]")
    return p


def interval(experts, balances=None, *, cap=CAP, fee=0.):
    """One-step intersection, signed prior excess, no current label input.

    Return the closed feasible interval (None if empty), a minimax witness
    and the minimum common relaxation. Indices refer to the expert attaining
    the tightest bound under outcome zero and one respectively. A compulsory
    new fee is borne by the candidate alone. Default is a free intervention,
    a favourable lower bound for a costly policy.
    """
    x = tuple(map(_prob, experts))
    b = (0.,)*len(x) if balances is None else tuple(map(_number, balances))
    cap, fee = _number(cap), _number(fee)
    if not x or len(x) != len(b) or cap < 0 or fee < 0:
        raise ValueError("need aligned experts and balances with nonnegative cap and fee")
    budget = [cap-v-fee for v in b]
    if not all(map(isfinite, budget)):
        raise ValueError("unrepresentable budget")
    u, j = min((r+p*p, i) for i, (r, p) in enumerate(zip(budget, x)))
    v, k = min((r+(1-p)**2, i) for i, (r, p) in enumerate(zip(budget, x)))
    q = min(1., max(0., .5+.5*u-.5*v))
    delta = max(0., q*q-u, (1-q)**2-v)
    if delta > TOL:
        feasible = None
    else:
        lo = max(0., 1-sqrt(max(0., v)))
        hi = min(1., sqrt(max(0., u)))
        # Use the minimax witness at a touching boundary within tolerance.
        feasible = [lo, hi] if lo <= hi else [q, q]
    return dict(interval=feasible, minimax=q, relaxation=delta,
                binding=[j, k], zero_budget=u, one_budget=v)


def _panel():
    return dict(events=0, conflicts=0, fresh_conflicts=0, unbroken=0,
                unbroken_conflicts=0, two_expert_conflicts=Counter(),
                fast_not_robust=0, avoidable_fast_risk=0, fast_realized_over=0,
                max_relaxation=0., sum_relaxation=0.)


def _record(panel, bounds, fresh, held, worst, realized, experts):
    panel["events"] += 1
    conflict = bounds["interval"] is None
    panel["conflicts"] += conflict
    panel["fresh_conflicts"] += fresh["interval"] is None
    panel["unbroken"] += held
    panel["unbroken_conflicts"] += held and conflict
    j, k = bounds["binding"]
    if held and conflict and j != k:
        # The two witnesses alone must rule out every q, irrespective of
        # which other experts the candidate is compared with.
        panel["two_expert_conflicts"][experts[j]+"_vs_"+experts[k]] += 1
    panel["fast_not_robust"] += worst > TOL
    panel["avoidable_fast_risk"] += worst > TOL and not conflict
    panel["fast_realized_over"] += realized > TOL
    panel["max_relaxation"] = max(panel["max_relaxation"], bounds["relaxation"])
    panel["sum_relaxation"] += bounds["relaxation"]


def _finish(panel):
    panel["two_expert_conflicts"] = dict(panel["two_expert_conflicts"])
    panel["mean_relaxation"] = panel.pop("sum_relaxation")/panel["events"]
    return panel


def audit(paths, *, cap=CAP, include_fast=False):
    """One nonempty stream per person, each row (fast, base, logit, window, y).

    Test the uncharged fast path against three anchors. With include_fast,
    require an alternative q also to respect fast itself as a fourth anchor.
    Every step is checked before revealing y. First and all are event counts,
    people are unique streams. A fresh check resets debts to zero at that
    step but leaves the supplied forecasts unchanged. No resampling or IO.
    """
    cap = _number(cap)
    if cap < 0 or type(include_fast) is not bool:
        raise ValueError("invalid audit options")
    names = EXPERTS+(("fast",) if include_fast else ())
    first, all_steps = _panel(), _panel()
    people = dict(n=0, any_conflict=0, first_conflict=0, before_prior_breach=0,
                  fast_not_robust=0, fast_realized_over=0)
    peaks = []
    for path in paths:
        debts = [0.]*len(names)
        clean = True
        any_conflict = early_conflict = risky = False
        peak = 0.
        steps = 0
        for row in path:
            fast, base, logit, window, y = row
            fast = _prob(fast)
            anchors = tuple(map(_prob, (base, logit, window)))+((fast,) if include_fast else ())
            bounds = interval(anchors, debts, cap=cap)
            fresh = interval(anchors, cap=cap) if steps else bounds
            zero = fast*fast-bounds["zero_budget"]
            one = (1-fast)**2-bounds["one_budget"]
            worst = max(zero, one)
            conflict = bounds["interval"] is None
            any_conflict |= conflict
            early_conflict |= clean and conflict
            risky |= worst > TOL
            peak = max(peak, bounds["relaxation"])
            # Commit the observed prediction and update only after the audit.
            y = _number(y)
            if y not in (0., 1.):
                raise ValueError("nonbinary outcome")
            realized = one if y else zero
            if steps == 0:
                people["first_conflict"] += conflict
                _record(first, bounds, fresh, clean, worst, realized, names)
            _record(all_steps, bounds, fresh, clean, worst, realized, names)
            debts = [fsum((d, (fast-y)**2, -(x-y)**2)) for d, x in zip(debts, anchors)]
            clean &= realized <= TOL
            steps += 1
        if not steps:
            raise ValueError("empty person path")
        people["n"] += 1
        people["any_conflict"] += any_conflict
        people["before_prior_breach"] += early_conflict
        people["fast_not_robust"] += risky
        people["fast_realized_over"] += not clean
        peaks.append(peak)
    if not peaks:
        raise ValueError("empty study")
    return dict(status="PARTIAL", release="BLOCKED", cap=cap, tolerance=TOL,
                experts=list(names), people=people, first=_finish(first),
                all=_finish(all_steps), mean_person_max_relaxation=fsum(peaks)/len(peaks))
