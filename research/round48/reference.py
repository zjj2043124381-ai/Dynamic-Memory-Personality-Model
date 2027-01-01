"""Independent R48 reference: rebuild from earlier context on every scored day."""
from collections import defaultdict
from math import fsum, hypot, sqrt


def _bound(i, a, w, toward_anchor):
    # The two allowable squared losses equal the squared losses of the
    # interpolation plus a common variance v. Solve for the distance from
    # that interpolation to the requested endpoint, avoiding cancellation.
    if i == a:
        return i
    center = (1-w)*i + w*a
    v = w*(1-w)*(a-i)**2
    sign = 1 if toward_anchor == (a > i) else -1
    distance = center if sign > 0 else 1-center
    step = v / (hypot(distance, sqrt(v)) + distance)
    return max(min(i, a), min(max(i, a), center + sign*step))


def _rebuild(past, targets, fit):
    first, skill, residuals = {}, defaultdict(list), []
    for source, k, y in past:
        first.setdefault(source, y)
        z = y - fit[k]
        residuals.append(z)
        skill[k].append(z)
    if len(first) < 3:
        raise ValueError("target before three distinct context sources")
    w = .72 if list(first.values())[:3] == [1, 1, 1] else .85
    n = len(residuals)
    pooled = fsum(residuals)/(n+6)
    local = {k: fsum(v)/(len(v)+6) for k, v in skill.items()}
    answers = []
    for k, _ in targets:
        offset = .75*pooled + .25*local.get(k, 0.)
        if n < 50 and abs(offset) <= .05+1e-14:
            offset = 0.
        prior = min(.99, max(.01, fit[k]))
        anchor = min(.99, max(.01, fit[k]+offset))
        answers.append(_bound(prior, anchor, w, n >= 50 or prior < .6))
    return answers


def reference(history, fit):
    """Return one list per nonempty target day. Context order is significant.

    The caller provides the same sorted daily packets as the online model.
    Target labels are ignored. No compact estimator or production helper is used.
    """
    past, forecasts = [], []
    for targets, context in history:
        if targets:
            forecasts.append(_rebuild(past, targets, fit))
        past.extend(context)
    return forecasts
