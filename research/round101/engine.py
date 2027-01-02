"""Reversible admission under a fixed roster. No labels in offer, allocation or policy."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from random import Random

from research.round99 import engine as parent

DEV = tuple(range(101001, 101007))
FRESH = tuple(range(101071, 101101))
N, T = 12, 4
RATE = {"F": 80, "L": 94}
MASK = (1, 3, 12, 15, 10)
WORLDS = ("ordinary", "late3", "empty", "missing", "flipped", "disguised",
          "residual", "complete")
ARMS = ("hold", "cheap", "freeze", "prior", "copy", "blind", "product", "swap",
        "locked", "route", "fast_only", "late_only")
COMMON = ARMS[:-2]
ROUTED = ("route", "locked", "prior", "copy", "hold", "freeze", "cheap")
# Codes designate original, quarantine or invert, relative to the original echo.
KEEP, WAIT, FLIP = 1, 0, -1
# Tariff in millionths of one total weighted Brier unit. Analyst prices, not compute.
BASE = 48*10
RESERVE = 2000
PRICE = {"F": 8000, "L": 12000}


@dataclass(frozen=True)
class Offer:
    parent: int
    echo: int
    cue: int
    weight: int
    access: int
    available: bool
    tie: int

    @property
    def case(self):
        return 2*(self.parent != self.echo) + (self.cue != self.echo)


@dataclass(frozen=True)
class Trial:
    offers: tuple
    truth: tuple
    actual: tuple
    fast: tuple
    late: tuple
    delay: int
    copied: bool


def original(seed, person):
    return parent.fixture(seed, person, ("clean", "write", "loop", "loop")[person])


def fit():
    """Only the 24 R99 development people. All keys, not just the previously selected."""
    bins = [[1, 1] for _ in range(4)]
    for seed in parent.DEV:
        for i in range(4):
            t = original(seed, i)
            o = t.tape.offer
            for k, e in enumerate(o.echo):
                cell = 2*(o.initial[k] != e)+(o.cue[k] != e)
                bins[cell][int(e != t.answers[k])] += 1
    return tuple(tuple(row) for row in bins)


def scene(seed, person, world):
    """Simulation only. The offer and paid reply wire are the two visibility boundaries."""
    if world not in WORLDS or person not in range(4):
        raise ValueError("unsupported scenario")
    t = original(seed, person)
    o = t.tape.offer
    r = Random(101_000_000+4*seed+person)
    items, actual, fast, late = [], [], [], []
    for k, v in enumerate(t.answers):
        w, mask = r.choice((1, 3)), r.choice(MASK)
        ok = r.random() < (.05 if world == "empty" else .85)
        f, slow = r.random(), r.random()
        void_f, void_l = r.random(), r.random()
        if world == "complete":
            mask = 15
        items.append(Offer(o.initial[k], o.echo[k], o.cue[k], w, mask, ok, o.rank[k]))
        actual.append(mask & 3 if world == "residual" else mask)
        fast.append(None if void_f < .1 or world == "missing" else v if f < .8 else -v)
        z = .06 if world == "flipped" else .94
        late.append(None if void_l < .1 or world == "missing" else v if slow < z else -v)
    return Trial(tuple(items), t.answers, tuple(actual), tuple(fast), tuple(late),
                 3 if world == "late3" else 2, world == "disguised")


def nominate(offers):
    if len(offers) != N or any(not isinstance(o, Offer) for o in offers):
        raise ValueError("visible roster required")
    if {o.tie for o in offers} != set(range(N)):
        raise ValueError("invalid random tie order")
    eligible = [k for k, o in enumerate(offers) if o.available and o.case]
    eligible.sort(key=lambda k: (-(offers[k].case % 2), -(offers[k].case//2), offers[k].tie))
    return tuple((eligible+[None, None])[:2])


def costs(counts):
    """Centi-Brier numerator, counts ordered (correct echo, incorrect echo)."""
    right, wrong = counts
    return {WAIT: 25*(right+wrong), KEEP: right+81*wrong, FLIP: 81*right+wrong}


def decide(counts):
    loss = costs(counts)
    return min(loss, key=loss.get)  # quarantine breaks exact ties


def posterior(counts, accuracy, same):
    a, b = counts
    return (a*accuracy, b*(100-accuracy)) if same else (a*(100-accuracy), b*accuracy)


@lru_cache(maxsize=32)
def gain(counts, accuracy):
    """Centi-Brier expected reduction per useful opportunity, given receipt."""
    if not 0 <= accuracy <= 100 or min(counts) <= 0:
        raise ValueError("invalid observation model")
    post = sum(min(costs(posterior(counts, accuracy, same)).values()) for same in (False, True))
    return Q(100*min(costs(counts).values())-post, 100*sum(counts))


def benefit(o, counts, channel, delay):
    remaining = (o.access >> (delay if channel == "L" else 0)).bit_count()
    return Q(9, 10)*o.weight*remaining*gain(counts, RATE[channel])


def rank(o, bins, delay, arm):
    if o is None:
        return Q(0)
    counts = bins[o.case]
    if arm == "product":
        return Q(80*counts[1], sum(counts))*o.weight*o.access.bit_count()
    return benefit(o, counts, "F", delay)-benefit(o, counts, "L", delay)


def allocate(offers, bins, delay, arm):
    if arm not in ARMS or delay not in (2, 3):
        raise ValueError("bad rule or feedback time")
    seats = nominate(offers)
    if arm in ("fast_only", "late_only"):
        return seats, ("F", "F") if arm == "fast_only" else ("L", "L")
    def order(k):
        o = offers[k] if k is not None else None
        v = rank(o, bins, delay, arm) if arm != "blind" else Q(0)
        return -v, N if o is None else o.tie
    fast_first = order(seats[0]) <= order(seats[1])
    if arm == "swap":
        fast_first = not fast_first
    return seats, ("F", "L") if fast_first else ("L", "F")


def wire(t, k, channel, arm):
    if k is None:
        return None
    bit = (t.fast if channel == "F" else t.late)[k]
    if bit is not None and (t.copied or arm == "copy"):
        return t.offers[k].cue
    return bit


def initial(o, counts, arm):
    if arm == "hold":
        return KEEP
    if arm == "freeze":
        return WAIT
    if arm == "cheap":
        return FLIP if o.case == 3 else KEEP
    return decide(counts)


def policy(offers, bins, delay, arm, supplier):
    """A literal decision clock. No access to future replies or true residual masks."""
    seats, channels = allocate(offers, bins, delay, arm)
    acts = [KEEP if k is None else initial(offers[k], bins[offers[k].case], arm) for k in seats]
    trail = []
    sent = []
    for t in range(T):
        for j, (k, channel) in enumerate(zip(seats, channels, strict=True)):
            if t != (0 if channel == "F" else delay):
                continue
            bit = supplier(j, k, channel, t)
            if bit not in (None, -1, 1) or (k is None and bit is not None):
                raise ValueError("bad payload")
            sent.append((j, t, bit))
            if bit is None or arm in ("hold", "freeze", "cheap", "prior"):
                continue
            if arm == "locked" and t > 0 and acts[j] == WAIT:
                continue
            o = offers[k]
            acts[j] = decide(posterior(bins[o.case], RATE[channel], bit == o.echo))
        trail.append(tuple(acts))
    return seats, channels, tuple(trail), tuple(sent)


def run(trial, bins, arm):
    return policy(trial.offers, bins, trial.delay, arm,
                  lambda j, k, c, t: wire(trial, k, c, arm))


def account(trial, arm, result):
    """Count reserved traffic under one explicit serialization, independent of truth."""
    ids, channels, actions, sent = result
    if len(actions) != T or len(sent) != 2 or len(ids) != 2 or len(channels) != 2:
        raise ValueError("partial two-seat transaction")
    if arm in COMMON and sorted(channels) != ["F", "L"]:
        raise ValueError("two different channels required")
    if ids != nominate(trial.offers):
        raise ValueError("wrong recipients")
    bill = Counter(base=BASE, slots=2, reservations=2*RESERVE,
                   offers_bytes=N*7, address_bytes=4, receipt_bytes=2,
                   commands_bytes=T*2, decisions_bytes=T*N)
    if sorted(j for j, _, _ in sent) != [0, 1]:
        raise ValueError("duplicate slot")
    for j, phase, payload in sent:
        k, ch = ids[j], channels[j]
        if phase != (0 if ch == "F" else trial.delay) or payload != wire(trial, k, ch, arm):
            raise ValueError("invalid clock or receipt")
        bill["fast" if ch == "F" else "late"] += 1
        bill["reports"] += PRICE[ch]
        bill["empty"] += k is None
        bill["missing"] += k is not None and payload is None
        bill["present"] += payload is not None
        bill["fresh"] += payload is not None and not trial.copied and arm != "copy"
    bill["total"] = bill["base"]+bill["reservations"]+bill["reports"]
    bill["bytes"] = sum(n for k, n in bill.items() if k.endswith("_bytes"))
    if bill["empty"]+bill["missing"]+bill["present"] != 2:
        raise ValueError("unreconciled frame")
    return bill


def evaluate(trial, result):
    """Score after all decisions. No outcome leaks back into the command tape."""
    ids, _, actions, _ = result
    marked = {k: j for j, k in enumerate(ids) if k is not None}
    marks = Counter()
    released = set()
    loss = 0
    path = []
    for t, order in enumerate(actions):
        for k, o in enumerate(trial.offers):
            act = order[marked[k]] if k in marked else KEEP
            live = bool(trial.actual[k] & (1 << t))
            used = act if live else KEEP
            wrong = trial.truth[k] != o.echo
            if k in marked:
                prev = actions[t-1][marked[k]] if t else None
                if t and prev == WAIT and act != WAIT:
                    released.add(k)
                    marks["released"] += 1
                    marks["resume"] += act == KEEP
                    marks["false_release"] += act*o.echo != trial.truth[k]
                if k in released and not live and act != KEEP:
                    marks["post_release_residual"] += 1
                    marks["post_release_wrong"] += wrong
                if act != KEEP and not live:
                    marks["residual"] += 1
                    marks["residual_wrong"] += wrong
                if used == FLIP:
                    marks["corrected" if wrong else "false_repair"] += 1
                marks["quarantine"] += used == WAIT
                marks["protected"] += used != KEEP
            term = 25 if used == WAIT else 1 if used*o.echo == trial.truth[k] else 81
            loss += o.weight*term
            path.append(used*o.echo)
    return loss, tuple(path), marks
