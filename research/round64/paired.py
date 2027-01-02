"""R64. Matched one-step debt after a shared first action, in Brier units.

The observed outcome stays fixed when replacing this exact correction with
a stop. No future opportunity, reselection, policy refit or causal effect
is simulated. This is conditional on the performed corrections. People
who never got a chance must be counted separately in the admission panel.
"""
from fractions import Fraction as Q
from math import isfinite
from numbers import Real


FEE = Q(3, 100000)


def _number(x):
    # Decimal interpretation makes synthetic equality at the fee boundary
    # reproducible without a data-dependent threshold.
    if isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x):
        raise ValueError("expected a finite real number")
    return Q(str(x))


def _tail(values):
    """Average of the largest 1/20 mass, splitting the last person."""
    order = sorted(values, reverse=True)
    count, rest = divmod(len(order), 20)
    return float((20*sum(order[:count])+rest*order[count])/len(order))


def _balance(values):
    return dict(harmed=sum(x > 0 for x in values),
                mean=float(sum(values)/len(values)), tail5=_tail(values),
                worst=float(max(values)))


def _entry(event):
    debt, p, d, y = map(_number, event)
    if not 0 < debt <= 1+FEE or not 0 <= p <= 1:
        raise ValueError("invalid first-action debt or base probability")
    if (d == 0 or not 0 <= p+d <= 1 or y not in (0, 1)
            or float(p+d) == float(p)):
        raise ValueError("expected a feasible nonzero correction and binary label")
    # Gain before fees equals 2*d*(y-p)-d**2. For a fixed signed move,
    # best and worst are the end points y in {0,1}. Their gap is 2*abs(d).
    worst = min(-2*d*p, 2*d*(1-p))-d*d
    best = worst+2*abs(d)
    hit = (d > 0) == (y == 1)
    actual = best if hit else worst
    return debt, d, hit, worst, best, actual


def _group(entries):
    if not entries:
        return {"n": 0}
    n = len(entries)
    debt, move, hit, low, high, raw = zip(*entries, strict=True)
    possible = [a >= b+FEE for a, b in zip(high, debt)]
    crossing = [a >= b+FEE for a, b in zip(raw, debt)]
    mass = sum(map(abs, move))
    ratio = (n*FEE-sum(low))/(2*mass)
    try:
        threshold = float(ratio)
    except OverflowError as exc:
        raise ValueError("unrepresentable break-even ratio") from exc
    return dict(
        n=n, hits=sum(hit), feasible=sum(possible), crossed=sum(crossing),
        crossed_rate=sum(crossing)/n,
        reached_given_feasible=sum(crossing)/sum(possible) if any(possible) else None,
        raw_gain=float(sum(raw)/n), net_gain=float(sum(raw)/n-FEE),
        net_improved=sum(x > FEE for x in raw), net_worsened=sum(x < FEE for x in raw),
        # Ratio of totals, never a mean of per-case thresholds. Values above
        # one mean even uniformly favourable outcomes cannot break even.
        dose_weighted_hit_rate=float(sum(abs(d)*h for d, h in zip(move, hit))/mass),
        break_even_hit_rate=threshold,
    )


def summarize(events):
    """Summarize one actually executed repair per initially harmed person.

    Each tuple is (positive first-action debt including its fee, base p,
    signed probability change, observed 0/1). Positive gain is beneficial.
    Positive balance is harmful. Exact zero counts as repaid. Keep one
    event per person and deduplicate upstream since this interface has no
    identifiers. A repeated-event sample instead estimates event risk.

    Bounds hold for these fixed moves, debts and prices. Best and worst
    are algebraic envelopes over binary labels, not confidence intervals
    or realizable online rules. Repricing adds a fee per selected action
    only. It excludes the cost of screening other candidates.
    """
    rows = [_entry(row) for row in events]
    if not rows:
        raise ValueError("empty correction sample")
    debt, _, _, low, high, raw = zip(*rows, strict=True)
    n = len(rows)

    def end(gains, extra=0):
        return [b+FEE+extra-a for b, a in zip(debt, gains)]

    after = end(raw)
    bounds = dict(best=_balance(end(high)), worst=_balance(end(low)))
    changes = [b-a for a, b in zip(debt, after)]
    price = sum(raw)/n
    # min(raw-debt) is the largest common total charge allowing every
    # observed balance to cross. It may be negative (a subsidy is needed).
    return dict(
        status="PARTIAL", release="BLOCKED", fee=float(FEE),
        all=_group(rows), up=_group([r for r in rows if r[1] > 0]),
        down=_group([r for r in rows if r[1] < 0]),
        before=_balance(debt), after=_balance(after), bounds=bounds,
        paired_tail5=_tail(changes),
        tail_gap=_tail(after)-_tail(debt),
        break_even_fee=float(price), selection_headroom=float(price-FEE),
        repay_all_fee=float(min(a-b for a, b in zip(raw, debt))),
        selection=[dict(extra_fee=float(extra), net_gain=float(price-FEE-extra),
                        **_balance(end(raw, extra)))
                   for extra in (0, FEE/2, FEE, 2*FEE)],
    )
