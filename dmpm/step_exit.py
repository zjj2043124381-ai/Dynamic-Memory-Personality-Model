"""Post-hoc R47 step-weighted anchor. Compare in a separate matched ledger."""
from .cross_memory import clip
from .guarded_exit import ARMS, endpoint, score

EXTRA = ("step_guard", "step90", "step_person")
CHALLENGE = (*EXTRA, *ARMS)


def predict(h, arm, fit, *, trace=None):
    if arm in ARMS:
        return score(h, arm, fit, trace=trace)
    if arm not in EXTRA:
        raise ValueError("unknown variant")
    # Only two distinct sources per skill are needed to decide exit.
    local = {}
    prefix = set()
    w = .9 if arm == "step90" else None
    guard = arm == "step_guard"
    total = loss = 0.
    n = minutes = positive = negative = 0
    for targets, context in h:
        if targets:
            if w is None:
                raise ValueError("missing warmup")
            offset = total/(n+6)
            error = 0.
            if trace is not None:
                details = []
            for skill, y in targets:
                i = clip(fit[skill])
                anchor = clip(fit[skill]+offset)
                if guard:
                    p = endpoint(i, anchor, w, local.get(skill) == -1)
                else:
                    p = i+w*(anchor-i)
                if trace is not None:
                    details.append(p)
                error += (p-y)**2
            minutes += 1
            loss += error/len(targets)
            if trace is not None:
                trace.append(details)
        for source, k, y in context:
            z = y-fit[k]
            if w is None and source not in prefix:
                prefix.add(source)
                positive += z > 0
                negative += z < 0
                if len(prefix) == 3:
                    w = .9 if max(positive, negative) == 3 else .5
            if guard:
                current = local.get(k)
                if current is None:
                    local[k] = source
                elif current != source and current != -1:
                    local[k] = -1
            total += z
            n += 1
    if not minutes:
        raise ValueError("missing target")
    return loss/minutes
