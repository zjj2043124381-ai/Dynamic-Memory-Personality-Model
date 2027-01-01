"""R49 label-free Brier bounds on fixed prediction paths.

Assume binary targets, common nonnegative scoring weights, and forecasts not
affected by the withheld target labels. These are worst-case excess losses,
not estimates of realized harm. No target or feedback stream enters here.
"""
from math import isfinite, nextafter, sqrt


def _unit(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 <= x <= 1:
        raise ValueError("finite number in [0, 1] required")


def _excess(p, b):
    # Label 0 is worst when moving up, label 1 when moving down.
    if p >= b:
        return (p-b)*(p+b)
    return (b-p)*((1-b)+(1-p))


def excess(p, b):
    """Maximum over y in {0,1} of (p-y)^2 - (b-y)^2."""
    _unit(p)
    _unit(b)
    return _excess(p, b)


def project(u, b, tau=.01):
    """Nearest forecast to u satisfying both label bounds relative to b.

    A finite nonnegative budget is valid. Budgets >= 1 never restrict u.
    The roots are sqrt(b^2+tau) and 1-sqrt((1-b)^2+tau). Rationalize
    the distance from b to avoid losing small changes by subtraction.
    """
    _unit(u)
    _unit(b)
    if (isinstance(tau, bool) or not isinstance(tau, (int, float)) or tau < 0 or
            isinstance(tau, float) and not isfinite(tau)):
        raise ValueError("finite nonnegative Brier budget required")
    if tau == 0:
        return b
    if _excess(u, b) <= tau:
        return u
    z = b if u > b else 1-b
    distance = tau/(z+sqrt(z*z+tau))
    p = min(u, b+distance) if u > b else max(u, b-distance)
    while _excess(p, b) > tau:
        # Round the step inward, including when the lower root is near zero.
        distance = nextafter(min(distance, abs(p-b)), 0.)
        p = nextafter(b+distance if u > b else b-distance, b)
    return p


def minimax(a, b):
    """Return the common p minimizing worst excess and that minimum.

    On [lo, hi] the two opposing excesses are p^2-lo^2 and
    (1-p)^2-(1-hi)^2. They meet at (lo^2+hi*(2-hi))/2.
    """
    _unit(a)
    _unit(b)
    if a == b:
        return a, 0.
    lo, hi = sorted((a, b))
    p = max(lo, min(hi, (lo*lo+hi*(2-hi))/2))
    return p, max(_excess(p, lo), _excess(p, hi))


def dual(a, b, alpha=.5):
    """Minimum of alpha*excess(p,a)+(1-alpha)*excess(p,b) over p.

    For a panel, use one common alpha across all accounts and targets.
    Average these bounds by item then day within account. Their upper-tail
    CVaR lower-bounds the larger of the two worst-label paired CVaRs by
    monotonicity and convexity. Each comparator can have its own worst
    labels. This need not lower-bound the risk on the observed labels.
    """
    _unit(a)
    _unit(b)
    _unit(alpha)
    # Outside the two forecasts, moving toward them improves both. Inside,
    # the quadratic has its vertex at the weight of the larger forecast.
    if a <= b:
        p = max(a, min(b, 1-alpha))
    else:
        p = max(b, min(a, alpha))
    return alpha*_excess(p, a)+(1-alpha)*_excess(p, b)
