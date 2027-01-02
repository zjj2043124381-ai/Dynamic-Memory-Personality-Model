"""R59 analytic envelopes, synthetic or supplied aggregate-only replay.

Two separate questions. A clairvoyant forecast knows y and ignores safety.
Instantaneous safety requires ONE forecast for BOTH possible y, resetting all
accounts to zero before each forecast. Neither calculation is an online arm.
"""
from math import fsum, isfinite
from statistics import fmean


LIMIT = .008
EPS = 1e-14


def _tail(values):
    """Upper empirical 5% mean. Split the boundary individual in twentieths."""
    values = sorted(values, reverse=True)
    n, rem = divmod(len(values), 20)
    return (20*fsum(values[:n])+rem*values[n])/len(values)


def required(anchors, low=0., high=1.):
    """Minimum common fee-free allowance, no past debt. All anchors in [0,1].

    The tight y=0 constraint uses the smallest anchor, y=1 the largest.
    Their maximum decreases then increases. Project the crossing on the
    permitted interval. Subtract LIMIT only after computing that maximum.
    """
    u = min(anchors)**2
    v = (1-max(anchors))**2
    q = min(high, max(low, (1+u-v)/2))
    return max(0., q*q-u, (1-q)**2-v)


def _event(row, first):
    base, logit, window, y = row
    p = (float(base), float(logit), float(window))
    if not all(isfinite(x) and 0 <= x <= 1 for x in p) or y not in (0, 1):
        raise ValueError("invalid forecast or binary outcome")
    y = int(y)
    radius = .002 if first else .004
    lo, hi = max(0., p[0]-radius), min(1., p[0]+radius)
    corners = ((lo-y)**2, (hi-y)**2)
    return dict(lower=min(corners), upper=max(corners),
                logit=(p[1]-y)**2, window=(p[2]-y)**2,
                unrestricted=required(p), bounded=required(p,lo,hi))


def _safety(paths, key):
    failed = [sum(x[key] > LIMIT+EPS for x in path) for path in paths]
    needed = [path[0][key] for path in paths]
    extra = [max(0., v-LIMIT) if v > LIMIT+EPS else 0. for v in needed]
    attempts = sum(len(path) for path in paths)
    return dict(empty_forecasts=sum(failed), empty_rate=sum(failed)/attempts,
                empty_rate_equal_people=fmean(k/len(path) for k,path in zip(failed,paths,strict=True)),
                people_ever_empty=sum(n > 0 for n in failed),
                first_empty=sum(x > 0 for x in extra),
                first_required_mean=fmean(needed), first_required_max=max(needed),
                first_extra_mean=fmean(extra), first_extra_max=max(extra),
                first_extra_mean_if_empty=fmean(x for x in extra if x > 0) if any(extra) else None)


def _panel(paths):
    if not paths:
        return None
    scores = {k:[fmean(x[k] for x in path) for path in paths]
              for k in ("lower","upper","logit","window")}
    paired = {}
    for key in ("logit","window"):
        low = [a-b for a,b in zip(scores["lower"], scores[key], strict=True)]
        high = [a-b for a,b in zip(scores["upper"], scores[key], strict=True)]
        paired[key] = dict(
            lower_mean=fmean(low), upper_mean=fmean(high),
            lower_cvar05=_tail(low), upper_cvar05=_tail(high),
            lower_max=max(low), upper_max=max(high),
            unreachable=sum(g > EPS for g in low),
            lower_tied=sum(abs(g) <= EPS for g in low),
            lower_marginal_tail=_tail(scores["lower"])-_tail(scores[key]),
            lower_max_loss_delta=max(scores["lower"])-max(scores[key]))
    return dict(people=len(paths), forecasts=sum(map(len,paths)),
                loss={key:fmean(v) for key,v in scores.items()},
                paired=paired, unrestricted=_safety(paths,"unrestricted"),
                bounded=_safety(paths,"bounded"))


def report(records):
    """Input one chronological sequence of (base, logit, window, y) per person."""
    paths = []
    for person in records:
        path = [_event(row, i == 0) for i,row in enumerate(person)]
        if not path:
            raise ValueError("empty participant")
        paths.append(path)
    if not paths:
        raise ValueError("empty panel")
    return dict(
        status="PARTIAL", release="BLOCKED", allowance=LIMIT, tolerance=EPS,
        scope="No fees. Known labels give loss envelopes without risk or action restrictions except the radius. No online, causal or cost claim.",
        panels="All people. Short = one or two forecasts. Long = at least three. First = one per person.",
        interval="Base +/- .002 first, +/- .004 later, clipped to [0,1]. Lower uses nearest label endpoint, upper uses farthest.",
        paired="Equal-person mean Brier minus reference. Positive lower gap cannot catch reference. CVaR averages worst 5% with fractional boundary.",
        safety="One probability must satisfy all three anchors for both outcomes. Zero prior debt at every event. Unrestricted [0,1] vs bounded radius.",
        denominator="Empty rate per forecast and equal-person rate separately. First extra is the positive part above .008 in Brier, per anchor.",
        all=_panel(paths), short=_panel([x for x in paths if len(x)<=2]),
        long=_panel([x for x in paths if len(x)>=3]), first=_panel([x[:1] for x in paths]))
