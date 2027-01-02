"""R84. Timing prepaid memory verification before an unknown horizon.

Only Context is visible to the allocator. A matched paid order always
generates one 16-byte snapshot. Its forecast effects may be suppressed.
The scoring simulator, never the selector, sees expiry and future labels.
"""
from collections import Counter
from random import Random
from typing import NamedTuple


FIT = tuple(range(84001, 84009))
DEV = tuple(range(84009, 84013))
FORMAL = tuple(range(84071, 84101))
SCENES = ("usual", "short", "flip", "short_flip", "stale", "inverted_queue", "dropout", "null")
ARMS = ("conditional", "early", "late", "random_time", "withheld", "lottery",
        "hand", "expiry", "ignore_expiry", "pooled", "frozen_late", "decline", "free", "ceiling")
EQUAL = ARMS[:11]
PRICE, UNIT, LIMIT, PRIOR = 20, 625, 3, 627
N, QUOTA = 16, 8


class Context(NamedTuple):
    recovery: bool
    active: bool
    fast: bool
    volatile: bool
    reliable: bool


class World(NamedTuple):
    public: Context
    delay: int
    now: bytes
    later: bytes
    targets: tuple


class Effect(NamedTuple):
    expired: int
    after_end: int
    no_new: int
    corrected: int
    spoiled: int
    unchanged: int
    reached: int
    peak: int


class Estimate(NamedTuple):
    expired: float
    avoided: float
    added: float
    unchanged: float
    harm_probability: float
    resolves: float
    conditional_gain: float
    support: int


def _stamp(value):
    return int(value).to_bytes(16, "little")


def world(seed, person, recovery, scene):
    """Two separately conditioned decisions per person, no policy feedback.

    Clock 0 has new archival evidence for everyone. The archive continues
    to record events even when the target process stops. A scheduled audit
    at clock 3 therefore has a real snapshot even after the last decision.
    """
    if (type(seed) is not int or seed not in FIT+DEV+FORMAL or type(person) is not int
            or person < 0 or type(recovery) is not bool or scene not in SCENES
            or (seed in FIT and scene != "usual")):
        raise ValueError("invalid design cell")
    rng = Random(f"R84|{seed}|{person}")
    # Same baseline profile across the two strata.
    c = Context(recovery, *(bool(rng.getrandbits(1)) for _ in range(4)))
    rng = Random(f"R84|outcome|{seed}|{person}|{int(recovery)}")
    horizon = rng.randint(6, 18) if c.active else rng.randint(0, 10)
    fast = c.fast ^ (scene == "inverted_queue")
    pace = rng.random()
    d = (1 if pace < .5 else 3) if fast else (4 if pace < .5 else 8)
    if scene in ("short", "short_flip"):
        d = 1
    if scene == "stale":
        d += 7
    shorter = rng.random() < (.7 if not c.active else .25)
    if scene == "dropout" and shorter:
        horizon = min(2, horizon)
    chance = (.60 if c.volatile else .14)+(.12 if recovery else 0)
    flip = rng.random() < chance or scene in ("flip", "short_flip")
    state = rng.random() < (.37 if recovery else .65)
    quality = .92 if c.reliable else .58
    latest = state ^ flip
    now = _stamp(state ^ (rng.random() >= quality))
    later = _stamp(latest ^ (rng.random() >= quality))
    targets = []
    for t in range(1, 19):
        # An exact relevant query is needed. The last slot in observation
        # is not necessarily an opportunity to apply this memory.
        related = rng.random() < (.75 if c.active else .48)
        latent = latest if t >= (1 if scene in ("flip", "short_flip") else 3) else state
        y = rng.random() < (.5 if scene == "null" else .81 if latent else .19)
        if t <= horizon:
            targets.append(int(y) if related else None)
    return World(c, d, now, later, tuple(targets))


def effect(w, when, allowed=True, work=None):
    """Chronological payoff, diagnostics and actual decision-payload reads."""
    if when not in (0, 3, None) or type(allowed) is not bool or type(w.delay) is not int or w.delay < 1:
        raise ValueError("invalid order")
    active = when is not None
    if active:
        snapshot = w.now if when == 0 else w.later
        if type(snapshot) is not bytes or len(snapshot) != 16 or int.from_bytes(snapshot, "little") > 1:
            raise ValueError("malformed response")
        if work is not None:
            work.update(orders=1, payload_bytes=len(snapshot), now=int(when == 0),
                        late=int(when == 3), withheld=int(not allowed))
        apply = bool(snapshot[0]) and allowed
        due = when+w.delay
    else:
        due, apply = 10**6, False
    right = wrong = untouched = available = 0
    balance = peak = PRICE if active else 0
    for tick, y in enumerate(w.targets, 1):
        if y is None:
            continue
        if y not in (0, 1):
            raise ValueError("invalid event")
        if work is not None:
            work["target_forecasts"] += 1
        if tick >= due:
            available += 1
        if tick >= due and apply and right+wrong < LIMIT:
            right += y
            wrong += 1-y
            balance += UNIT*(1-2*y)
            peak = max(peak, balance)
        else:
            untouched += y
    if work is not None:
        work["changes"] += right+wrong
        work["accrued_fee"] += PRICE*int(active)
    expired = int(active and not available)
    end = int(active and due > len(w.targets))
    return Effect(expired, end, expired-end, right, wrong, untouched, available, peak)


def _index(c, when, pool):
    return (int(c.recovery) if not pool else 2, *map(int, c[1:]), when)


def fit():
    """Fit separate cell tables from one independently randomized order."""
    table = {}
    for seed in FIT:
        rng = Random(f"R84|experiment|{seed}")
        for person in range(192):
            for stage in (False, True):
                w = world(seed, person, stage, "usual")
                when = rng.choice((0, 3))
                r = effect(w, when)
                gain = UNIT*(r.corrected-r.spoiled)-PRICE
                for pooled in (False, True):
                    row = table.setdefault(_index(w.public, when, pooled), Counter())
                    row.update(n=1, expired=r.expired, corrected=r.corrected, spoiled=r.spoiled,
                               potential=r.corrected+r.unchanged, harm=int(gain < 0),
                               repaid=int(gain >= PRIOR))
    return table


def prediction(c, when, table, pooled=False):
    """Pre-purchase opportunity, gross effects and residual exposure."""
    v = table[_index(c, when, pooled)]
    n = v["n"]
    live = n-v["expired"]
    q = (live+1)/(n+2)
    fix = (v["corrected"]+.5)/(live+2)
    harm = (v["spoiled"]+.5)/(live+2)
    raw = (v["potential"]+1)/(n+1)
    return Estimate(1-q, q*fix, q*harm, max(0., raw-q*fix), (v["harm"]+1)/(n+2),
                    (v["repaid"]+1)/(n+2), fix-harm, n)


def score(est, mode):
    if mode == "expiry":
        return 1-est.expired
    if mode == "ignore_expiry":
        return UNIT*(est.avoided-1.25*est.added)/(1-est.expired)-PRICE
    return UNIT*(est.avoided-1.25*est.added)-PRICE


def allocate(contexts, table, tape, arm):
    """Fixed quota, no horizon or refreshed value visible to the selector."""
    if (arm not in ARMS[:-1] or len(contexts) != N or any(type(c) is not Context for c in contexts)
            or len(tape) != N):
        raise ValueError("bad public allocation")
    work = Counter()
    if arm == "free":
        return {}, work
    offers = []
    for i, c in enumerate(contexts):
        rank, coin = tape[i]
        if arm == "lottery":
            value, when = rank, coin
        elif arm == "hand":
            value = 3*c.active+2*c.reliable+c.fast
            when = 3 if c.volatile and c.active else 0
        else:
            scores = [round(score(prediction(c, t, table, arm == "pooled"), arm), 10) for t in (0, 3)]
            work["table_reads"] += 2
            when = 3 if scores[1] > scores[0] else 0
            value = max(scores)
        if arm in ("early", "late", "random_time", "frozen_late"):
            when = {"early": 0, "late": 3, "random_time": coin, "frozen_late": 3}[arm]
        offers.append((value, rank, i, when))
    # Charge the fixed purchase even if adoption of its result is disabled.
    # Only decline may avoid a purchase decision after pricing the offer.
    orders = {}
    work["ranks"] += len(offers)
    for value, _, i, when in sorted(offers, reverse=True)[:QUOTA]:
        if arm == "decline" and value <= 0:
            continue
        orders[i] = (when, arm != "withheld")
    return orders, work


def schedule(seed, stage):
    rng = Random(f"R84|alloc|{seed}|{stage}")
    return tuple((rng.random(), rng.choice((0, 3))) for _ in range(N))


def ceiling(worlds):
    """Offline best of early, late or withholding, eight paid orders."""
    top = []
    for i, w in enumerate(worlds):
        choices = [(0, 0, False)]
        for t in (0, 3):
            r = effect(w, t)
            choices.append((r.corrected-r.spoiled, t, True))
        win, when, enable = max(choices)
        top.append((win, i, when, enable))
    return {i: (when, enable) for _, i, when, enable in sorted(top, reverse=True)[:QUOTA]}
