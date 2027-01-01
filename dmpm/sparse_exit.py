"""R46 guard on a frozen R45 forecast. One problem has exactly one topic."""
from .quiz_trust import GATE as OLD_GATE, JOINT, offer, score as reference

GATE = ("bounded", *OLD_GATE)
ARMS = ("sparse", *GATE, "item", "sparse_free", "sparse_one")
GUARDS = ("sparse", "sparse_free", "sparse_one")


def priors(rows, parts=27):
    correct, count = [0]*parts, [0]*parts
    for k, y in rows:
        correct[k] += y
        count[k] += 1
    global_p = (sum(correct)+1)/(sum(count)+2)
    return [(a+20*global_p)/(b+20) for a, b in zip(correct, count)]


def score(history, arm, fit, *, trace=None):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    if arm not in GUARDS and arm not in JOINT:
        return reference(history, arm, fit, trace=trace)
    # The same shared source update and memory layout for all joint arms.
    means, sizes, sums = {}, [0]*len(fit), [0.]*len(fit)
    total = loss = 0.
    scored = 0
    guard = arm in GUARDS
    cutoff = 1 if arm == "sparse_one" else 2
    active = "free" if arm == "sparse_free" else "bounded"
    for targets, contexts in history:
        if targets:
            n = len(means)
            g = total/(n+6)
            errors = 0.
            if trace is not None:
                details = []
            for k, y in targets:
                m = sizes[k]
                local = sums[k]/(m+6)
                rule = arm
                if guard:
                    rule = active if 5 <= n < 15 and m < cutoff else "clock"
                p = offer(rule, fit[k], g, local, n, m)
                errors += (p-y)**2
                if trace is not None:
                    details.append((p, n, m, g, local))
            loss += errors/len(targets)
            scored += 1
            if trace is not None:
                trace.append(details)
        for problem, k, y in contexts:
            count, old = means.get(problem, (0, 0.))
            if not count:
                sizes[k] += 1
            new = old+((y-fit[k])-old)/(count+1)
            change = new-old
            total += change
            sums[k] += change
            means[problem] = count+1, new
    if not scored:
        raise ValueError("no scored minute")
    return loss/scored
