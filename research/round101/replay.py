"""Independent 3 x 3 rule enumeration and closed-form score replay for R101."""
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product


def expected_action(counts, same=None, accuracy=0):
    correct, error = counts
    if same is not None:
        correct *= accuracy if same else 100-accuracy
        error *= 100-accuracy if same else accuracy
    # Independently derived posterior thresholds. Ties quarantine.
    return 1 if 7*error < 3*correct else -1 if 7*correct < 3*error else 0


@lru_cache(maxsize=64)
def enum_gain(counts, accuracy):
    def cost(action, wrong):
        return (5+4*action*(2*wrong-1))**2
    prior = min(sum(counts[w]*cost(a, w) for w in (0, 1)) for a in (-1, 0, 1))
    after = min(sum(counts[w]*(accuracy if w == answer else 100-accuracy)
                    *cost(actions[answer], w)
                    for w, answer in product((0, 1), repeat=2))
                for actions in product((-1, 0, 1), repeat=2))
    return Q(100*prior-after, 100*sum(counts))


def cell(o):
    return int(o.cue != o.echo) + 2*int(o.parent != o.echo)


def seats(offers):
    conflicts = [j for j, o in enumerate(offers) if o.available and cell(o)]
    order = sorted(conflicts, key=lambda j: (dict(enumerate((3, 1, 2, 0)))[cell(offers[j])],
                                              offers[j].tie))
    return tuple((order+[None, None])[:2])


def objective(o, ch, bins, delay, arm):
    if o is None or arm == "blind":
        return Q(0)
    stats = bins[cell(o)]
    active = [t for t in range(4) if (o.access >> t) & 1]
    if arm == "product":
        return Q(o.weight*len(active)*stats[1], sum(stats)) if ch == "F" else Q(0)
    usable = len(active) if ch == "F" else sum(t >= delay for t in active)
    return Q(9, 10)*o.weight*usable*enum_gain(stats, 80 if ch == "F" else 94)


def assignment(offers, bins, delay, arm):
    ids = seats(offers)
    if arm in ("fast_only", "late_only"):
        return ids, ("F", "F") if arm == "fast_only" else ("L", "L")
    def quality(option):
        score = sum(objective(offers[k], c, bins, delay, arm)
                    for c, k in zip(option, ids, strict=True) if k is not None)
        first = ids[option.index("F")]
        return score, -(12 if first is None else offers[first].tie)
    options = (("F", "L"), ("L", "F"))
    choice = max(options, key=quality)
    return ids, choice[::-1] if arm == "swap" else choice


def check(trial, bins, arm, result, bill, scored):
    ids, channels = assignment(trial.offers, bins, trial.delay, arm)
    if ids != result[0] or channels != result[1]:
        raise ValueError("nomination or channel mismatch")
    times = []
    wanted = [[1, 1] for _ in range(4)]
    for j, (ch, k) in enumerate(zip(channels, ids, strict=True)):
        at = 0 if ch == "F" else trial.delay
        if k is None:
            times.append((j, at, None))
            continue
        o = trial.offers[k]
        bit = trial.fast[k] if at == 0 else trial.late[k]
        if bit and (trial.copied or arm == "copy"):
            bit = o.cue
        times.append((j, at, bit))
        table = bins[cell(o)]
        prior = expected_action(table)
        for t in range(4):
            if arm in ("hold", "freeze", "cheap"):
                x = {"hold": 1, "freeze": 0, "cheap": -1 if cell(o) == 3 else 1}[arm]
            elif t < at or arm == "prior" or not bit or (arm == "locked" and at and not prior):
                x = prior
            else:
                x = expected_action(table, bit == o.echo, 94 if at else 80)
            wanted[t][j] = x
    if tuple(sorted(times, key=lambda v: v[1])) != result[3] or tuple(map(tuple, wanted)) != result[2]:
        raise ValueError("different timed commands")
    total, observed = 0, []
    by_id = {k: j for j, k in enumerate(ids) if k is not None}
    for t in range(4):
        for k, o in enumerate(trial.offers):
            value = o.echo
            if k in by_id and trial.actual[k] & (1 << t):
                value *= wanted[t][by_id[k]]
            total += o.weight*(5*trial.truth[k]-4*value)**2
            observed.append(value)
    if total != scored[0] or tuple(observed) != scored[1]:
        raise ValueError("different score or deployed response")
    if (bill["total"] != 20480+4000*channels.count("L") or bill["bytes"] != 146
            or bill["present"] != sum(v[2] is not None for v in times)
            or bill["empty"] != ids.count(None)):
        raise ValueError("charge mismatch")
    return len(observed)
