"""Independent R99 replay from visible immutable records and paid messages."""
from collections import defaultdict
from math import fsum, isfinite


def expected(trial, arm):
    t = trial.tape
    o = t.offer
    ranking = []
    for i in range(12):
        disagreement = 2*(o.echo[i] != o.cue[i]) + (o.echo[i] != o.initial[i])
        ranking.append((0 if arm == "random_trace" else -disagreement, o.rank[i], i))
    chosen = tuple(a[-1] for a in sorted(ranking)[:2])
    orders = {}
    for i in chosen:
        if arm == "veto":
            if o.cue[i] != o.echo[i] and o.initial[i] != o.echo[i]:
                orders[i] = ("veto", None)
            continue
        reply = trial.receipts[i]
        if reply is None or arm in ("freeze", "hold"):
            continue
        if arm == "append":
            orders[i] = ("append", reply)
        elif reply == -o.echo[i] and (arm != "guard" or o.cue[i] == -o.echo[i]):
            orders[i] = ("trace" if arm in ("random_trace", "trace", "guard") else arm, reply)
    pool = [(i, 0, "root", v) for i, v in enumerate(o.initial)]
    pool.extend((i, 0, "echo", v) for i, v in enumerate(o.echo))
    pool.extend((i, 1, "cue", v) for i, v in enumerate(o.cue))
    pool.extend(t.copies)
    pool.extend(t.clutter)
    result = {k: [] for k in ("sparse", "dual", "shared")}
    for visit in range(3):
        active = defaultdict(list)
        mix = defaultdict(list)
        present = orders if arm == "veto" or visit >= trial.after else {}
        kept = []
        for i, src, purpose, v in pool:
            action = present.get(i, ("",))[0]
            if (action == "reset" or (action == "trace" and src == 0)
                    or (action == "local" and purpose == "echo")
                    or (action == "veto" and src == 0 and purpose != "root")
                    or (arm == "freeze" and i in chosen and purpose == "copy")):
                continue
            kept.append((i, v))
        kept.extend((i, bit) for i, (_, bit) in present.items() if bit is not None)
        if visit >= 1:
            for i, src, _, v in t.retries:
                if arm == "freeze" and i in chosen:
                    continue
                if i in present and src == 0 and present[i][0] in ("veto", "trace"):
                    continue
                kept.append((i, v))
        if visit == 2:
            kept.extend((i, v) for i, _, _, v in t.future)
        for i, v in kept:
            active[i].append(v)
            mix[i%6].append(v)
        for i in range(12):
            hist = active[i]
            result["sparse"].append(.5+.45*sum(hist)/(1+len(hist)))
            result["dual"].append(_weighted(hist))
        for _ in range(2):
            result["shared"].extend(_weighted(mix[j]) for j in range(6))
    return chosen, result, tuple((k, a, v) for k, (a, v) in orders.items())


def _weighted(values):
    # Expand the full geometric sums. No recurrence or mutable state is shared.
    term = fsum(v*(.5**(j+1)+.875**j/8) for j, v in enumerate(reversed(values)))
    return .5+.225*term


def check(trial, arm, observed):
    seats, values, repaired, ops = observed
    wanted, reference, fixes = expected(trial, arm)
    if seats != wanted or repaired != fixes or set(values) != set(reference) or set(ops) != set(values):
        raise ValueError("seat, action or readout mismatch")
    for name, vector in reference.items():
        if len(values[name]) != 36 or ops[name]["reads"] != 36:
            raise ValueError("truncated forecast")
        if any(not isfinite(x) or abs(x-y) > 1e-12 for x, y in zip(values[name], vector, strict=True)):
            raise ValueError("independent replay disagrees")
        events = ops[name]
        if (events["steps"] != events["attempts"]-events["blocked"]+events["replayed"]
                or events["removed"]+events["replayed"] != events["scanned"]):
            raise ValueError("unpriced write or scan")
    return 108
