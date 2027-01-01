"""Descriptive account-level comparisons for the exploratory tie-invariant policy."""
from math import fsum, isfinite
from statistics import fmean


EPS = 1e-14


def _tail(values):
    """Average the largest 5%, including only the required fraction of a tie."""
    whole, remainder = divmod(len(values), 20)
    order = sorted(values, reverse=True)
    return (20 * fsum(order[:whole]) + remainder * order[whole]) / len(values)


def summarize(scores, prior, split):
    """Row levels describe each arm. Contrasts are unordered minus the row arm.

    The two banks share one account ordering. joint_point checks observations
    only, without simultaneous bounds, cost checks or a release decision.
    """
    n = len(prior)
    if "unordered" not in scores or type(split) is not int or not 0 < split < n:
        raise ValueError("need unordered and two nonempty banks")
    for values in (prior, *scores.values()):
        if len(values) != n or not all(isfinite(x) and 0 <= x <= 1 for x in values):
            raise ValueError("expected matched account Brier losses")
    candidate = scores["unordered"]
    crossed = [x - i > EPS for x, i in zip(candidate, prior, strict=True)]
    a, b = fmean(candidate[:split]), fmean(candidate[split:])
    tail = _tail(candidate)
    out = {}
    for arm, values in scores.items():
        first, second = fmean(values[:split]), fmean(values[split:])
        baseline = [x - i > EPS for x, i in zip(values, prior, strict=True)]
        spared = sum(old and not new for old, new in zip(baseline, crossed, strict=True))
        new = sum(fresh and not old for old, fresh in zip(baseline, crossed, strict=True))
        diff = [x - y for x, y in zip(candidate, values, strict=True)]
        paired, marginal = _tail(diff), tail - _tail(values)
        out[arm] = dict(
            mean=fmean(values), A=first, B=second, above_prior=sum(baseline),
            spared=spared, new=new, better=sum(d < -EPS for d in diff),
            worse=sum(d > EPS for d in diff), paired_tail=paired,
            delta_mean=fmean(diff), crossing_delta=(new - spared) / n,
            marginal_tail_delta=marginal,
            joint_point=(a < first and b < second and new < spared
                         and paired <= .01 and marginal <= .001))
    return out
