"""R47. Convex loss budgets for skill-specific changes in memory strength."""
from collections import deque
from math import sqrt

from .cross_memory import clip
from .evidence_memory import mix, q_update
from .quiz_trust import offer, Votes

GATE = ("hold", "person", "equal", "fixed90", "half", "clock", "global", "local", "raw",
        "q", "window", "uniform", "adaptive")
ARMS = ("guard", *GATE, "item")
JOINT = ARMS[:7]


def priors(counts):
    p = (1+sum(a for a, _ in counts))/(2+sum(n for _, n in counts))
    return [(a+20*p)/(n+20) for a, n in counts]


def endpoint(i, a, w, exit_now):
    """One square root suffices for the chosen end of the safe interval."""
    if i == a:
        return i
    if (a > i) == exit_now:
        return min(max(i, a), sqrt((1-w)*i*i+w*a*a))
    return max(min(i, a), 1-sqrt((1-w)*(1-i)**2+w*(1-a)**2))


def joint(arm, base, g, local, n, m, w):
    if arm == "clock":
        return offer(arm, base, g, local, n, m)
    a = clip(base+.5*(g+local))
    if arm == "equal":
        return a
    i = clip(base)
    if arm == "half":
        return .5*(i+a)
    if arm == "fixed90":
        return i+.9*(a-i)
    if arm == "person":
        return i+w*(a-i)
    return endpoint(i, a, w, arm == "guard" and m >= 2)


def score(history, arm, fit, *, trace=None):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    both = arm in JOINT
    ensemble = arm in ("uniform", "adaptive")
    use_g = both or ensemble or arm == "global"
    use_l = both or ensemble or arm == "local"
    use_q = ensemble or arm == "q"
    use_w = ensemble or arm == "window"
    personal = arm in ("guard", "hold", "person")
    cross = Votes()
    by_skill = {}
    recent = deque()
    risk = [.25]*4 if arm == "adaptive" else None
    q = rolling = raw = loss = 0.
    rows = minutes = positive = negative = 0
    w = None
    for targets, context in history:
        if targets:
            n, g = len(cross.rows), cross.offset()
            if personal and w is None:
                raise ValueError("unreleased prefix")
            if trace is not None:
                detail = []
            e = 0.
            for k, y in targets:
                part = by_skill.get(k)
                m, local = (len(part.rows), part.offset()) if part else (0, 0.)
                base = fit[k]
                if both:
                    p = joint(arm, base, g, local, n, m, w)
                elif ensemble:
                    p = clip(base+mix((g, local, q, rolling/(len(recent)+2)), arm, risk))
                elif arm == "item":
                    p = clip(base)
                elif arm == "q":
                    p = clip(base+q)
                elif arm == "window":
                    p = clip(base+rolling/(len(recent)+2))
                elif arm == "raw":
                    p = clip(base+raw/(rows+6))
                else:
                    p = clip(base+g+local)
                e += (p-y)**2
                if trace is not None:
                    detail.append((p, n, m, w))
            loss += e/len(targets)
            minutes += 1
            if trace is not None:
                trace.append(detail)
        if arm == "item":
            continue
        if risk is not None:
            pending = []
            for _, k, y in context:
                l = by_skill[k].offset() if k in by_skill else 0.
                values = cross.offset(), l, q, rolling/(len(recent)+2)
                pending.append([(clip(fit[k]+v)-y)**2 for v in values])
            for errors in pending:
                for j, error in enumerate(errors):
                    risk[j] += (error-risk[j])/8
        for b, k, y in context:
            z = y-fit[k]
            if use_g:
                if personal and w is None and b not in cross.rows:
                    positive += z > 0
                    negative += z < 0
                    if len(cross.rows) == 2:
                        w = .9 if max(positive, negative) == 3 else .5
                cross.add(b, z)
            if use_l:
                if k not in by_skill:
                    by_skill[k] = Votes()
                by_skill[k].add(b, z)
            if use_q:
                q = q_update(q, z)
            if use_w:
                if len(recent) == 8:
                    rolling -= recent.popleft()
                recent.append(z)
                rolling += z
            if arm == "raw":
                raw += z
                rows += 1
    if not minutes:
        raise ValueError("missing targets")
    return loss/minutes
