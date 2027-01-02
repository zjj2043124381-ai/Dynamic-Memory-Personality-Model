"""Synthetic masked requests and an explicit information boundary for R88."""
from random import Random
from typing import NamedTuple

from research.round86 import audit, network

FIT = tuple(range(88001, 88007))
DEV = tuple(range(88011, 88017))
FRESH = tuple(range(88071, 88101))
MODES = ("independent", "marked_copy", "hidden_copy", "mislabel", "drift")
N, K = 12, 3
TYPES = ("plain", "plain", "two_hop", "two_hop", "revision", "redirect",
         "withdraw", "expired", "conflict", "copies", "rare", "renew")


class Visible(NamedTuple):
    bit: int       # -1 no recommendation
    hops: int
    split: bool    # disagreement among independent votes
    cue: int       # cheap context cue
    quality: int   # reliability class of the cheap cue
    badge: int     # declared quality class of a possible second source
    tie: int       # independent of state, evidence, outcome and schedule


class Key(NamedTuple):
    kind: str
    endpoint: int
    label: object
    intended: bool
    draw: int
    regime: bool


class Sheet(NamedTuple):
    visible: tuple
    truths: tuple
    blind: tuple
    spread: tuple
    work: dict


def wire(seed, person):
    """Generate raw events separately from grading, audit and channel data."""
    if seed not in FIT+DEV+FRESH or type(person) is not int or not 0 <= person < 128:
        raise ValueError("unknown panel")
    prefix = f"round88|{seed}|{person}|"
    ids, facts, labels, noise, request, rank, blind, period = (
        Random(prefix+x) for x in ("keys", "votes", "labels", "second", "intent", "ties",
                                  "uniform", "phase"))
    owner, other, scope = ids.sample(range(1, 2**28), 3)
    values = iter(ids.sample(range(1, 2**29), 1500))
    roles = list(TYPES)
    ids.shuffle(roles)
    high = request.randrange(2)
    distorted = noise.randrange(2)
    initial, events, grading, cues = [], [], [], []

    def add(key, bit=None, *, edge=0, root=0, owner_id=owner, end=10_000,
            old=None, version=1, online=False, confidence=80):
        rid = next(values) if old is None else old[1]
        root = root or (next(values) if old is None else old[7])
        body = "" if edge else (bytes([bit])+ids.randbytes(15)).hex()
        e = ("w", rid, version, owner_id, scope, key, edge, root, 1, end, confidence, body)
        (events if online else initial).append(e)
        return e

    for i, role in enumerate(roles):
        t = 30 + 2*i
        start, mid, end, foil, absent = (next(values) for _ in range(5))
        intended = request.randrange(100) < (78 if high else 43)
        quality = request.randrange(2)
        cue = int(intended) ^ int(request.randrange(100) >= (52, 83)[quality])
        badge = noise.randrange(2)
        draw = noise.randrange(1000)
        # Hidden intent concerns the referent, not whether its stored vote
        # predicts the outcome. Neither the role nor link integrity is sold.
        y, alt = labels.randrange(2), labels.randrange(2)
        other_exists = bool(labels.randrange(2))
        target = end if intended else absent if other_exists else 0
        outcome = y if intended else alt if other_exists else None
        grading.append(Key(role, target, outcome, bool(intended), draw, bool(distorted)))
        cues.append((cue, quality, badge, rank.getrandbits(128)))
        plain = role in ("plain", "revision", "copies", "rare")
        start = end if plain else start
        # A context can have an applicable but unreliable fact. Correlated
        # errors are independent of whether the intent sensor fires.
        misleading = facts.randrange(100) < (21 if role == "rare" else 7)
        for key, correct in ((end, y), (foil, 1-y)):
            rows = []
            for j in range(3):
                probability = 73 if role == "rare" else 88
                val = correct ^ int(misleading) ^ int(facts.randrange(100) >= probability)
                if role == "revision" and key == end:
                    row = add(key, 1-val)
                    rows.append((row, val))
                else:
                    rows.append((add(key, val), val))
            if role == "copies" and key == end:
                root = rows[0][0][7]
                for j in range(5):
                    add(key, 1-correct, root=root, confidence=99)
            if role == "revision" and key == end:
                revs = rows
        # Foreign rows may never be read even if spelling is identical.
        add(start, 1-y, owner_id=other, confidence=100)
        if role == "two_hop":
            add(start, edge=mid)
            add(mid, edge=end)
        elif role == "redirect":
            # Deliberately indistinguishable topology, wrong stable link.
            add(start, edge=mid)
            add(mid, edge=foil)
        elif role in ("withdraw", "renew", "expired", "conflict"):
            primary = add(start, edge=end, end=t if role == "expired" else 10_000)
            if role in ("expired", "conflict"):
                add(start, edge=foil)
        # Shared priming request. Not a free prediction, nor a scored trial.
        events.append(("q", owner, scope, start, t-1))
        if role in ("withdraw", "renew"):
            events.extend((("x", primary[1], 2), primary))
            if role == "renew":
                add(start, edge=end, old=primary, version=3, online=True)
            else:
                add(start, edge=foil, online=True)
        if role == "revision":
            for old, v in revs:
                add(end, v, old=old, version=2, online=True)
                events.append(old)
        events.append(("q", owner, scope, start, t))
    ids.shuffle(initial)
    return ((initial, events), tuple(grading), tuple(cues),
            tuple(sorted(blind.sample(range(N), K))), tuple(range(period.randrange(4), N, 4)))


def sheet(seed, person):
    events, grading, cues, blind, spread = wire(seed, person)
    run = network.play(events, "distinct")
    accepted = audit.verify(events, "distinct", run)
    public, facts = [], []
    current = {}
    index = 0
    for e in (*events[0], *events[1]):
        if e[0] != "q":
            if e[1] not in current or e[2] > current[e[1]][2]:
                current[e[1]] = e
            continue
        ans = run[0][index]
        endpoints, roots = accepted[index]
        index += 1
        if index % 2:
            continue
        i = len(public)
        live = [current[rid] for rid, ver in ans.opened]
        if (len(roots) != len(live) or
                any(x[0] != "w" or (x[1], x[2]) != ref or tuple(x[3:5]) != tuple(e[1:3])
                    or not x[8] <= e[4] < x[9] or x[6]
                    for x, ref in zip(live, ans.opened, strict=True))):
            raise ValueError("cross-scope, old version, duplicate or unauthorized payload")
        # Use the bits that were already opened. The scorer re-derives
        # disagreement from that trace, it must not add another candidate.
        votes = {x[-1][:2] for x in live}
        public.append(Visible(ans.choice, len(ans.links), len(votes) > 1, *cues[i]))
        match = (ans.choice != -1 and endpoints == {grading[i].endpoint})
        facts.append((grading[i], match))
    if len(public) != N or index != 2*N:
        raise ValueError("bad question count")
    return Sheet(tuple(public), tuple(facts), blind, spread, run[2])


def observation(visible, key, mode):
    """Simulation channel called only AFTER the schedule is frozen.

    Return a bit and an independent-source claim. Known copies bear the
    same origin, hidden copies bear a false new origin. Drift flips the
    reliability of an entire synthetic user's cross-checker.
    """
    if mode not in MODES:
        raise ValueError("unknown treatment")
    if mode in ("marked_copy", "hidden_copy"):
        return visible.cue, mode != "marked_copy"
    quality = visible.badge ^ int(mode == "mislabel")
    r = (665, 915)[quality]
    if mode == "drift" and key.regime:
        r = 1000-r
    return int(key.intended) ^ int(key.draw >= r), True
