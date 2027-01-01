"""R48 exploratory agreement between a short window and a rapid Q update.

Use only released C feedback. Neither rapid estimate changes the original
personal coefficient or the protected anchor. Only the unprotected sensitivity
may leave the old interval. See research/round48/FOLLOWUP.md.
"""
from collections import deque

from .cross_memory import clip
from .evidence_memory import q_update
from .guarded_exit import endpoint
from .safe_strength import State

ARMS = ("consensus", "q_only", "window_only", "unprotected")


def offer(arm, i, a, w, q, window):
    m = i+w*(a-i)
    if arm == "q_only":
        target = q
    elif arm == "window_only":
        target = window
    elif arm in ("consensus", "unprotected"):
        target = min(max(q, window), max(m, min(q, window)))
        if arm == "unprotected" or target == m:
            return target
    else:
        raise ValueError("unknown proposal")
    if a == i:
        return i
    # Only one root is needed because the interpolation is always feasible.
    if target > m:
        return min(target, endpoint(i, a, w, a > i))
    if target < m:
        return max(target, endpoint(i, a, w, a < i))
    return m


def predict(history, arm, fit, *, trace=None):
    if arm not in ARMS:
        raise ValueError("unknown proposal")
    state = State()
    recent = deque()
    q = rolling = loss = 0.
    days = 0
    for targets, context in history:
        if targets:
            values = []
            roll = rolling/(len(recent)+2)
            for k, _ in targets:
                i, a, _, _ = state.components(k, fit)
                values.append(offer(arm, i, a, state.w, clip(fit[k]+q), clip(fit[k]+roll)))
            if trace is not None:
                trace.append(values)
            loss += sum((p-y)**2 for p, (_, y) in zip(values, targets, strict=True))/len(targets)
            days += 1
        state.update(context, fit)
        for _, k, y in context:
            z = y-fit[k]
            q = q_update(q, z)
            if len(recent) == 8:
                rolling -= recent.popleft()
            rolling += z
            recent.append(z)
    if not days:
        raise ValueError("no targets")
    return loss/days
