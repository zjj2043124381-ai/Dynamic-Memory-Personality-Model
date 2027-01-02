"""R76 cross-check. Rebuild offers using R68 and replay the integer ledger.

Does not use policy.prepare, execute, _run or R68's charge/admit. The
independent check is exact for the observed prices and balances. For
interior forecasts we check feasibility plus closeness to the endpoint,
not an independent proof of the particular binary64 root rounding.
"""
from math import isfinite, nextafter
from functools import lru_cache

from research.round68 import reserve as r
from research.round71 import lifecycle
from .policy import ARMS, B, K, Input, Path, Result, require


def offers(history, keys, epoch=0):
    model = r.compile_model(lifecycle.model("reserve"))
    row = [None, None, None, history, [(k,) for k in keys]]
    return tuple(Input(q, p, hit, epoch) for q, p, hit in r._offers(row, model.core))


def rebuild(case):
    common = case.history
    raw = (common, ((K, 0),)+common, ((K, 1),)+common)
    past = tuple(offers(h, case.prefix) for h in raw)
    n = len(case.future)
    streams = {0:common, n//2:((K, case.reauthorize),)+common, (3*n)//4:common}
    points = sorted(streams) + [n]
    future = ()
    for j, (low, high) in enumerate(zip(points, points[1:]), 1):
        future += offers(streams[low], case.future[low:high], j)
    return past, future


@lru_cache(maxsize=2048)
def price(p, q):
    # Independent numerator construction. Enumerate both outcomes rather
    # than using the sign of the move to choose the worst outcome.
    a, b = p.as_integer_ratio()
    c, d = q.as_integer_ratio()
    scale = b*b*d*d
    e = max(((a-b*y)*d)**2 - ((c-d*y)*b)**2 for y in (0, 1))
    return (e*10**15 + scale - 1)//scale


def _step(arm, row, x, public_n, before, left, total):
    require(type(x) is Result and isfinite(x.p))
    require(all(type(v) is int and v >= 0 for v in (x.cap, x.debit, x.balance, x.paid)))
    q, offer, known, epoch = row
    require(min(q, offer) <= x.p <= max(q, offer))
    spend = price(x.p, q)
    available = left
    reserve = None
    if arm == "fixed":
        reserve = min(left, 2*10**12)
    if arm == "appointment":
        reserve = min(left, 10**12) if known else 0
    if arm == "personal":
        reserve = -(-left//(8 if public_n >= 5 else 16)) if known else 0
    if reserve is not None:
        available = reserve
    elif arm == "escrow" and before:
        available -= 4*10**12
    elif arm == "renew":
        left = min(left, B-epoch*2*10**12)
        available = left-(3-epoch)*2*10**12
    require(x.cap == available and x.debit == spend <= available)
    if price(offer, q) <= available:
        require(x.p == offer)
    elif available:
        probe = x.p
        for _ in range(4):
            probe = nextafter(probe, offer)
        require(price(probe, q) > available)
    else:
        require(x.p == q)
    left -= spend if reserve is None else reserve
    total += spend
    require(x.balance == left and x.paid == total)
    require(arm == "refund" or left+total <= B)
    return left, total


def check(case, arm, paths, inputs=None):
    require(arm in ARMS and len(paths) == 3)
    prefix, future = rebuild(case) if inputs is None else inputs
    n = len(case.history)
    ends = []
    for past, path in zip(prefix, paths, strict=True):
        require(type(path) is Path and type(path.release) is int)
        left, total = 8*10**12, 0
        for row, x in zip(past, path.prefix, strict=True):
            left, total = _step(arm, row, x, n, True, left, total)
        ends.append((left, total))
    for (left, total), path in zip(ends, paths, strict=True):
        if arm == "common":
            left = B - max(t for _, t in ends)
        elif arm == "repair":
            left = B - max(total, ends[0][1])
        elif arm == "refund":
            left = B - ends[0][1]
        elif arm == "escrow":
            left = B//2
        elif arm == "renew":
            left = 6*10**12
        require(left == path.release)
        for row, x in zip(future, path.future, strict=True):
            left, total = _step(arm, row, x, n, False, left, total)
    return True
